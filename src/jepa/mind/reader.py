"""Latents to words: the projector, a small language model with LoRA, and the token loss.

This is the open-vocabulary readout the project did not have (`docs/plan/endgame.md`). The
memory hands over recalled entries, each ``K`` content vectors, **oldest first**. A projector
turns every vector into one soft token in the language model's input space, the question
follows as ordinary text, and the model answers in words or says ``I don't know``.

What the three decoder probes taught, built in rather than remembered
(`docs/log/decoder-probe-result.md`, `docs/plan/angles/08-readout-and-generation.md`):

* A *frozen* 135M reader with a 31k-parameter projection as the only trained part could not
  tell a sentence's own vector from noise. Here the reader trains too: LoRA on every attention
  and MLP projection, the compressor that writes the latents (`encoder.py`) and the projector
  that presents them, all under one loss.
* A readout number needs a **shuffled-latent control** and a **no-memory floor** beside it.
  Both are evaluation modes of this one code path (`scripts/eval_reader.py`), and the plumbing
  test in `tests/test_mind_reader.py` proves on a toy that the answer follows the latents.
* The **ceiling twin** is the same model, the same LoRA and the same prompts reading the raw
  sentences as text (``memory_form="text"``); the **closed-book floor** reads nothing
  (``"none"``). All three arms share `assemble`, so a difference between them is a difference
  in what the memory carried and not in how the sequence was built.

Sequence layout, always as ``inputs_embeds``::

    latents  [BOS] (entry: K soft tokens) [SEP] ... "\\nQuestion: {q}\\nAnswer:" -> " {answer}" EOS
    text     [BOS] "Memory:\\n- f1\\n- f2\\n"        "\\nQuestion: {q}\\nAnswer:" -> " {answer}" EOS
    none     [BOS]                                  "\\nQuestion: {q}\\nAnswer:" -> " {answer}" EOS
    autoenc  [BOS] (entry: K soft tokens) [SEP]     "\\nRepeat:"                -> " {sentence}" EOS

With ``question_form="latents"`` the question is itself compressed to K soft tokens, marked by
a learned type vector, and only ``"\\nAnswer:"`` remains as text: tokens at the readout only.

**Where the latents come from is a second axis, ``encoder_form``** (`encoder.py`), and it does
not change any of the above: the entries are ``[K, d_lat]`` either way. ``"compressor"`` is the
default and the trained compressor over a frozen sentence encoder. ``"lm"`` is the ICAE recipe —
this same language model, under a **second LoRA adapter**, reads ``[BOS] sentence <K memory
tokens>`` and a bottleneck maps its hidden state there to the same ``[K, d_lat]``. One base
model carries both adapters (`LoRALinear`, `set_adapter`); ``forward`` runs the encoding pass
under ``enc`` and the reading pass under ``read``, in one graph, under one loss.

**Where the memory enters the language model is a third axis, ``memory_injection``**
(`docs/research/06-iterative-refinement-and-beyond-gpu.md`, Part C). ``"embed"`` is everything
above and the default, so every checkpoint and every run written before this is unchanged.
``"kv"`` hands the same ``[K, d_lat]`` to `KVMemory` instead: per language-model layer a learned
``LayerNorm -> Linear(d_lat, 2 * n_kv_heads * head_dim)`` turns every recalled slot into one
prefix key/value position, the prefix occupies RoPE positions ``0 … mK-1`` and the tokens follow,
and **no soft token is in the input at all**. ``"both"`` does the two at once, so the ablation is
one flag. The reason is `500xcompressor` ("KV values retain far more than input embeddings"),
`prefix-tuning` and `deepseek-v41-flash`, whose decoder half runs entirely on KV projected per
layer from one hidden state: a memory at the input has to survive every layer against the
question's own tokens, and one at the KV level does not.

``"gist"`` is the fourth and the one with **no projection anywhere**, added 2026-09-19 because
both trained bridges — the compressor's 384-d latent through the projector, and the ``lm`` form's
960→384 bottleneck through the projector — plateaued at reconstruction within 0.03 of their
shuffled floor after 500–1,500 steps of pure autoencoding while the same language model reading
raw text is at 0.999 by step 100. The alignment gap *is* the problem, so this mode removes the
thing that has to align: the encoder pass's **own** key and value states at the K memory
positions are what is stored, and the reading pass puts them straight back into its prefix.
``d_lat`` is then ``n_layers x 2 x n_kv_heads x head_dim`` (20,480 at SmolLM2-360M, so ~320 KB
per entry in float16 against 6 KB for a 384-d latent — acceptable for a pilot, and the per-layer
sharing that would shrink it, `deepseek-v41-flash`'s CSA2 layer axis, is a later step). It is
`gist-tokens` and `icae` read as activations rather than as embeddings.

``"ced"`` is that later step (row A23, 2026-09-21). It stores **one** hidden state per slot —
the encoder pass's middle layer, ``d_lat = d_model`` — and rebuilds every layer's key and value
from it at read time through trained low-rank per-layer projections that live in the checkpoint
(`CEDMemory`). That is `deepseek-v41-flash`'s Causal Encoder-Decoder exactly: 24 KiB an entry at
Qwen2.5-1.5B against `gist`'s 224 KiB, and an entry whose size no longer depends on the
architecture's key-value width, which is what made a wide-KV base model unaffordable. `gist` is
its control and its ceiling, because it is a lossy compression of precisely what `gist` keeps.

Nothing else moves. The unit of memory is still ``[K, d_lat]`` — only ``d_lat`` changes, and the
memory core is dimension-agnostic; the memory, the gate and sleep never see this flag; and
because every injection reads ``Example.entries``, the shuffled floor
(`scripts/eval_reader.py`, ``entries_for``) swaps the prefix's source exactly as it swaps the
soft tokens'.

**Where it runs.** Training and the laptop's evaluation are untouched by everything above. The
one deployment concession is `load_reader`'s ``cpu_weights``, off by default: the ``gist`` readout
cannot merge its LoRA (`merge_lora`), so on the user's VPS a 360M base stays unmerged at 1.45 GB
in float32 and A9 allows 2 GB for the whole process. ``"float16"`` halves the frozen bases and,
measured, changes nothing the reader says; ``"int8"`` quarters them and changes a great deal
(`quantize_dynamic_bases`).

**The same weights as a plain instruct model** (``adapters_off``, decision 20, 2026-09-20). With
a 1.5B reader there is no room on a 6 GB card for the second model the text bridge was built on
(`bridge.py`), and there does not need to be: switching both adapters off and reading no memory
leaves the published instruct model, which is what a greeting or a task should be answered by.
It is a flag on every `LoRALinear` and a ``with`` block, not a merge and not a copy.

**A third adapter that learns at test time** (``SLOW``, `add_adapter`, ``adapter_only``, row
A18). The two adapters above are trained once and shipped; the slow one is attached to a loaded
reader and trained at every sleep on the memory's own reconstructions
(`jepa.mind.consolidate`), so that what the slow store holds becomes answerable with no recall
at all. It is added after construction on purpose -- it is therefore outside
`trainable_named`, so no checkpoint carries it -- and it is *exclusive*, like the other two:
a reading pass never sees it, which is why A1-A5 cannot move by training it.

**The clock.** Entries arrive oldest first and carry a learned order embedding indexed by
*recency rank*: the newest entry is 0, the one before it 1. Counting from the new end means
"this is the latest thing I was told" is the same vector whether two entries were recalled or
eight, which is the fact a changed value is resolved by.

**The hop** (``query_head``, acceptance row A12, added 2026-09-19). Everything above is one
latent step: the reader attends over what was recalled, once. A two-hop question needs a second
recall keyed by what the first one found, and A8 showed it cannot be had by widening the first
(`docs/log/mind-eval-full-hops2.md`: the bridge comes back more often and the reader drowns —
7.3 entries instead of 3.8, and every row worse). So the reader asks for the rest itself: the
assembled sequence ends with a learned ``<query>`` embedding, and the hidden state there —
which has read the entries *and* the question — goes through `QueryHead` into the frozen
backbone's key space as a unit vector. No token is decoded between the two recalls. `treehop`
is the published form of the same operation. It is off unless ``query_head=True``, it trains
only on ``twohop`` tasks (`ReaderModel.hop_loss`), and nothing else in this file moves when it
is off.

**The call** (``call_head``, row A31, 2026-09-24). Whether to hop during the answer is decided by
a learned decision token at the answer cue, read under a fourth LoRA pair that is live for that
one forward and nothing else (`CallHead`, `ReaderModel._call_logit`), trained on outcome labels
by `scripts/train_call.py` with everything else frozen. Its column is masked afterwards, so a
question that does not call is answered exactly as it would have been without it **when no row
of its batch calls** (or every row does). Under ``hop_place="rebuild"`` a batch in which some
rows call is re-prefilled whole, and a row that did not call is laid out again with the tokens it
had decoded: the same sequence, but in bf16 not the same numbers to the bit. That noise is
measured, not assumed away, by the reads-nothing control under the same rule.

Torch is imported here, so nothing in ``jepa.mind.__init__`` imports this module.
"""
from __future__ import annotations

import copy
import hashlib
import importlib
import math
import os
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .encoder import (CHECKPOINT_FORMAT, DEFAULT_BACKBONE, ENCODER_FORMS, Backbone, BatchedEncoder,
                      Compressor, LMCompressor, MindEncoder, encoder_form_of, from_pretrained,
                      read_checkpoint, state_hash)

IDK = "I don't know"
DEFAULT_LM = "HuggingFaceTB/SmolLM2-360M-Instruct"
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
MEMORY_FORMS = ("latents", "text", "none")
QUESTION_FORMS = ("tokens", "latents")
# Where a recalled latent enters the language model: as soft input tokens, as key/value entries
# at every layer projected from a 384-d latent, as both, as the encoder's **own** per-layer
# key/value states stored verbatim (the gist-token / ICAE-as-activations recipe, which has no
# projection to align at all), or as **one** hidden state per slot that every layer's key and
# value is rebuilt from at read time (`CEDMemory`, row A23). "embed" is what this file always did.
MEMORY_INJECTIONS = ("embed", "kv", "both", "gist", "ced")
# Checkpoints are committed (`.gitignore`: ``!checkpoints/*.pt``) and GitHub warns at 50 MiB.
MAX_CHECKPOINT_BYTES = 50 * 2 ** 20
# Row A18's third adapter, named here because three files switch to it by name and a typo in any
# of them would be a reading pass reported as a closed-book one (`LoRALinear`,
# `jepa.mind.consolidate`). It is *not* part of a checkpoint: see `LoRALinear`.
SLOW = "slow"
# Row A31's call route (2026-09-24): the pair that is live for the one decision forward at the
# answer cue and for nothing else (`CallHead`, `ReaderModel._call_logit`). Named here for the
# reason ``SLOW`` is.
CALL = "call"


# --------------------------------------------------------------------------------------
# LoRA, by hand: about sixty lines, and no dependency the laptop would have to install.
# --------------------------------------------------------------------------------------

class LoRALinear(nn.Module):
    """``base(x) + (alpha / r) * B(A(x))`` with the base frozen in whatever dtype it came in and
    ``A``, ``B`` in float32. ``B`` starts at zero, so a fresh adapter changes nothing.

    **Three adapters on one base.** The ``lm`` encoder form (`encoder.py`) reads a sentence
    through the same language model that reads the answer out, under a *different* adapter, so
    this layer holds up to three named pairs and ``active`` selects one. Exactly one applies at a
    time.

    * ``"read"`` is ``lora_A`` / ``lora_B`` — the same attribute names the single-adapter form
      always had, so every checkpoint written before this existed still loads and every state-dict
      key is unchanged.
    * ``"enc"`` is ``enc_lora_A`` / ``enc_lora_B``, and exists only where ``enc_r > 0``.
    * ``"slow"`` is ``slow_lora_A`` / ``slow_lora_B``, row A18's consolidation adapter
      (`jepa.mind.consolidate`), and is the one pair **not** built here: it is added to a reader
      that already exists, by `add_adapter`, at the moment a system is told to consolidate into
      weights. That is not an accident of ordering. ``ReaderModel._trainable_names`` is fixed at
      construction, so a pair added afterwards is invisible to `trainable_state` and
      `load_trainable_state`: what the slow adapter learns at test time never lands in a
      committed checkpoint and never has to fit under the 50 MiB bound.

    * ``"call"`` is ``call_lora_A`` / ``call_lora_B``, row A31's call route, built with the model
      where ``ReaderConfig.call_r > 0`` and live for exactly one forward: the decision token at
      the answer cue (`ReaderModel._call_logit`). It is the one pair that **stacks**: under
      ``"call"`` the layer is ``base + read + call``, so with ``B`` at zero the decision state is
      the reading pass's own state at that position -- the state R4's gate read -- and training
      starts from the level-0 control rather than from the bare base model. The prompt's keys
      and values are computed under ``"read"`` before it is switched on, so nothing the answer
      reads can move by training it.

    Three adapters and not three model copies: a second 1.5B base on a 6 GB card does not fit at
    all, and the three passes want the same frozen knowledge and different ways of using it.

    **Exactly one contributes**, which is why the slow adapter can learn at every sleep without
    anything measured through the ``read`` adapter being able to move: a reading pass never sees
    ``slow_lora_*`` at all. Interference between the two stores is ruled out by construction here
    rather than bounded by measurement there (row A18).

    **``disabled`` switches whichever is active off**, so the layer is its frozen base and nothing
    else: the published model, exactly as it was downloaded. That is decision 20's conversation
    path (`ReaderModel.adapters_off`) -- a chat turn is answered by the instruct model the reader
    was built on, because a second copy of Qwen2.5-1.5B does not fit the laptop's 6 GB beside it.
    It is a flag and not a merge or a weight copy: nothing is written, and the adapters are back
    the instant the block ends.
    """

    ADAPTERS = ("read", "enc", SLOW, CALL)

    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float = 0.0, *,
                 enc_r: int = 0, enc_alpha: float | None = None) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r, self.scaling = int(r), float(alpha) / float(r)
        self.lora_A, self.lora_B = self._pair(r)
        self.enc_r = int(enc_r)
        self.enc_scaling = 0.0
        if self.enc_r:
            self.enc_scaling = float(enc_alpha if enc_alpha is not None else 2.0 * enc_r) / float(enc_r)
            self.enc_lora_A, self.enc_lora_B = self._pair(self.enc_r)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.active = "read"
        # Row A18's pair, added later by `add_adapter` or never (see the class docstring). 0 here
        # so that ``has_adapter`` and ``forward`` answer for a reader that has not got one without
        # asking whether the attribute exists.
        self.slow_r = 0
        self.slow_scaling = 0.0
        # Row A31's decision pair, added by `ReaderModel` at construction or never.
        self.call_r = 0
        self.call_scaling = 0.0
        # Row A18, E1: a dense ``[out, in]`` float32 update written by a closed-form edit
        # (`jepa.mind.edit`), applied only while ``"slow"`` is active, or None. A buffer and not a
        # parameter, and not persistent, so no optimiser and no checkpoint ever sees it; None costs
        # nothing and leaves every forward exactly what it was.
        self.register_buffer("slow_delta", None, persistent=False)
        # The active adapter off: the base alone (`ReaderModel.adapters_off`). Never True outside
        # a ``with`` block, which is what puts it back.
        self.disabled = False
        # Row A20's dial (decision 30): the active adapter's delta, multiplied. 1.0 is the
        # trained setting and the only one a checkpoint is written at; 0.0 is ``disabled`` by
        # another route and is *not* the same thing, because ``disabled`` also takes the memory
        # with it (`ReaderModel.adapters_off`) and this does not. Never anything but 1.0 outside
        # a ``with`` block (`ReaderModel.adapter_gain`).
        self.gain = 1.0

    def _pair(self, r: int) -> tuple[nn.Parameter, nn.Parameter]:
        # Drawn on the CPU and moved, so one seed gives one adapter whichever device it lands on.
        base = self.base
        a = torch.empty(r, base.in_features, dtype=torch.float32)
        nn.init.kaiming_uniform_(a, a=math.sqrt(5))
        return (nn.Parameter(a.to(base.weight.device)),
                nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32, device=base.weight.device)))

    def has_adapter(self, name: str) -> bool:
        return (name == "read" or (name == "enc" and self.enc_r > 0)
                or (name == SLOW and self.slow_r > 0) or (name == CALL and self.call_r > 0))

    def add_adapter(self, name: str, r: int, alpha: float | None = None) -> None:
        """Give this layer the ``"slow"`` pair (row A18) or the ``"call"`` pair (row A31). ``B`` is
        zero, so the layer's forward pass is unchanged at every setting until something trains it.

        Only those two may be added: ``"read"`` and ``"enc"`` are built with the layer, and any
        other name would be a pair nothing switches to. ``"call"`` is added by `ReaderModel` at
        construction, so it *is* part of the checkpoint; ``"slow"`` is added later and is not.
        """
        if name not in (SLOW, CALL):
            raise ValueError(f"only the {SLOW!r} and {CALL!r} adapters are added to a built layer, got {name!r}: "
                             "'read' and 'enc' are built with it")
        if self.has_adapter(name):
            raise ValueError(f"this layer already carries a {name!r} adapter")
        rank = int(r)
        if rank < 1:
            raise ValueError(f"the {name!r} adapter's rank must be at least 1, got {r}")
        scaling = float(alpha if alpha is not None else 2.0 * rank) / float(rank)
        if name == SLOW:
            self.slow_r, self.slow_scaling = rank, scaling
            self.slow_lora_A, self.slow_lora_B = self._pair(rank)
        else:
            self.call_r, self.call_scaling = rank, scaling
            self.call_lora_A, self.call_lora_B = self._pair(rank)

    def set_active(self, name: str) -> str:
        if name not in self.ADAPTERS:
            raise ValueError(f"adapter must be one of {self.ADAPTERS}, got {name!r}")
        if not self.has_adapter(name):
            raise ValueError(f"this layer carries no {name!r} adapter (enc_r={self.enc_r}, slow_r={self.slow_r}, "
                             f"call_r={self.call_r})")
        previous, self.active = self.active, name
        return previous

    def _live(self) -> tuple[nn.Parameter, nn.Parameter, float]:
        """The ``A``, ``B`` and scaling of the adapter that is switched on. One triple and one
        branch, so a fourth caller cannot read the pair differently from ``forward``. Under
        ``"call"`` this is the read pair, which the call pair stacks on (`forward`)."""
        if self.active == "enc":
            return self.enc_lora_A, self.enc_lora_B, self.enc_scaling
        if self.active == SLOW:
            return self.slow_lora_A, self.slow_lora_B, self.slow_scaling
        return self.lora_A, self.lora_B, self.scaling

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.disabled:
            return out
        A, B, scaling = self._live()
        h = self.dropout(x)
        # Under autocast the matmul casts A and B itself and saves ``x``, the very tensor the
        # base layer already saved. Casting here instead would keep a second copy of every
        # layer input alive for the backward pass, seven times a block, on a 6 GB card.
        # Without autocast (a bf16 model at inference) the cast is needed and costs nothing.
        if h.dtype != A.dtype and not torch.is_autocast_enabled(h.device.type):
            h = h.to(A.dtype)
        delta = F.linear(F.linear(h, A), B)
        if self.active == CALL:
            # base + read + call: the only pair that stacks (see the class docstring).
            call = F.linear(F.linear(h, self.call_lora_A), self.call_lora_B)
            return out + ((delta * scaling + call * self.call_scaling) * self.gain).to(out.dtype)
        if self.active == SLOW and self.slow_delta is not None:
            # Row A18, E1: the closed-form edit, part of the slow adapter and nothing else's.
            edit = F.linear(x.to(self.slow_delta.dtype), self.slow_delta)
            return out + (delta * (scaling * self.gain)).to(out.dtype) + (edit * self.gain).to(out.dtype)
        return out + (delta * (scaling * self.gain)).to(out.dtype)

    @torch.no_grad()
    def merged_base(self) -> nn.Linear:
        """The base with the **read** adapter folded in. The encoder adapter is never merged;
        see `merge_lora`."""
        w = self.base.weight
        w.add_(((self.lora_B @ self.lora_A) * self.scaling).to(w.dtype))
        return self.base


def apply_lora(lm: nn.Module, r: int, alpha: float, dropout: float = 0.0,
               targets: tuple[str, ...] = LORA_TARGETS, *, enc_r: int = 0,
               enc_alpha: float | None = None) -> list[str]:
    """Freeze ``lm`` and wrap every ``nn.Linear`` whose own name is in ``targets``. Returns the
    wrapped paths, sorted; an empty list is an error, because a model whose layers are named
    differently would otherwise train nothing and say nothing. ``enc_r > 0`` adds the second,
    encoder-side adapter to every wrapped layer."""
    for p in lm.parameters():
        p.requires_grad_(False)
    wrapped = []
    for path, module in list(lm.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and child_name in targets:
                setattr(module, child_name, LoRALinear(child, r, alpha, dropout, enc_r=enc_r, enc_alpha=enc_alpha))
                wrapped.append(f"{path}.{child_name}" if path else child_name)
    if not wrapped:
        raise ValueError(f"no nn.Linear named any of {targets} in {type(lm).__name__}; LoRA would train nothing")
    return sorted(wrapped)


def add_adapter(lm: nn.Module, name: str, r: int, alpha: float | None = None, *, seed: int = 0) -> list[str]:
    """Give every adapted layer of ``lm`` a third named LoRA pair and return the paths, sorted.

    Row A18: the consolidation adapter is attached to a reader that has already been trained and
    loaded, so it is added here rather than in `apply_lora`. Two consequences are the point of
    doing it this way. The pair is invisible to `ReaderModel.trainable_named`, which reads the
    names it had at construction -- so a checkpoint written afterwards is byte-for-byte the one
    written before, and the 50 MiB bound is about the shipped adapters alone. And ``B`` is zero,
    so attaching changes no forward pass of any adapter: until something trains it, the slow
    adapter *is* the published base.

    The draws come from a generator forked from the global RNG and seeded here, as
    `ReaderModel.__init__` does, so attaching one cannot move a decode that happens afterwards --
    which is what makes an evaluation run with the mechanism on comparable, question by question,
    with the same run without it.

    A model with no `LoRALinear` left is refused: that is a **merged** reader, whose base weights
    are already base+read, and a slow adapter over them would be learning on top of the reading
    adapter rather than beside it.
    """
    layers = [(path, module) for path, module in lm.named_modules() if isinstance(module, LoRALinear)]
    if not layers:
        raise RuntimeError(
            f"this model has no LoRA layers to add a {name!r} adapter to: either it was built without an adapter or "
            "it has been merged (merge_lora folds the read adapter into the base weights and puts a plain nn.Linear "
            "back), in which case the base is no longer the published model. Load with merge=False.")
    cuda = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=cuda):
        torch.manual_seed(int(seed))
        for _, module in layers:
            module.add_adapter(name, r, alpha)
    return sorted(path for path, _ in layers)


def set_adapter(lm: nn.Module, name: str) -> str:
    """Switch every adapted layer of ``lm`` to one named adapter and return the one that was
    active, so a caller can restore it in a ``finally``. The whole model switches together: half
    a model reading under one adapter and half under another is not a configuration anything here
    trains."""
    previous = None
    for module in lm.modules():
        if isinstance(module, LoRALinear):
            was = module.set_active(name)
            if previous is not None and was != previous:
                raise RuntimeError(f"the model's adapters disagreed on what was active: {previous!r} and {was!r}")
            previous = was
    if previous is None:
        raise ValueError("this model has no LoRA layers; there is no adapter to switch")
    return previous


def set_adapters_disabled(lm: nn.Module, disabled: bool) -> list[bool]:
    """Switch every adapted layer of ``lm`` on or off and return what each of them *was*, in
    module order, so a caller can put them back exactly (`ReaderModel.adapters_off`).

    Off means the base alone: no LoRA delta of either adapter contributes anything and the
    forward pass is the published model's. A model with no adapted layer left is refused rather
    than silently "switched off", because that is what a **merged** reader looks like
    (`merge_lora` puts a plain ``nn.Linear`` back) and there the base weights already *are*
    base+read -- switching off would be a lie about which model answered.
    """
    was: list[bool] = []
    for module in lm.modules():
        if isinstance(module, LoRALinear):
            was.append(module.disabled)
            module.disabled = bool(disabled)
    if not was:
        raise RuntimeError(
            "this model has no LoRA layers to switch off: either it was built without an adapter or it has been "
            "merged (merge_lora folds the read adapter into the base weights and puts a plain nn.Linear back), in "
            "which case the base is no longer the published model and there is nothing to switch off. Load with "
            "merge=False.")
    return was


def _qk_normed(k: torch.Tensor, norm: nn.Module | None, attn: nn.Module) -> torch.Tensor:
    """``k`` as the attention would have it: per-head RMS-normed where the family does that
    (`ReaderModel._gist_kv`), and untouched where it does not.

    ``k`` arrives flat, ``[..., n_kv_heads * head_dim]``, because that is the shape the gist is
    stored in. The norm is over one head, so it is applied on the split view and the result is
    flattened back — the same two reshapes the attention does, in the same order, which is why
    the head width is read off the attention module rather than guessed from the tensor.
    """
    if norm is None:
        return k
    head_dim = getattr(attn, "head_dim", None) or getattr(norm, "weight", k).shape[-1]
    if k.shape[-1] % head_dim:
        raise RuntimeError(
            f"this layer's key width {k.shape[-1]} is not a whole number of {head_dim}-wide heads, so the "
            "per-head QK norm cannot be applied the way the attention applies it. The gist readout stores what "
            "the attention would compute; it cannot store something else and call it a key.")
    return norm(k.unflatten(-1, (-1, head_dim))).flatten(-2)


def set_adapter_gain(lm: nn.Module, gain: float) -> list[float]:
    """Multiply every adapted layer's delta by ``gain`` and return what each of them *was*, in
    module order, so a caller can put them back exactly (`ReaderModel.adapter_gain`).

    Row A20, decision 30. A LoRA contributes ``(alpha / r) · B(A(x))``, so the whole adapter is
    one scalar away from contributing nothing, and the question phase 5 asks is what lies between
    the two ends: at 1.0 the reader reads its memory and (A15) writes no chain of thought, at 0.0
    it is the published model and reads no memory at all. Nothing is merged and no weight is
    copied, exactly as with `set_adapters_disabled`.

    A negative gain is refused because it is not a point on that line -- it is the adapter
    applied backwards, which no measurement here is about. A merged reader is refused for the
    same reason it is refused there: its base weights already carry the read adapter, so scaling
    what is left is a lie about which model answered.
    """
    gain = float(gain)
    if gain < 0.0:
        raise ValueError(f"adapter gain must be at least 0, got {gain}: a negative gain applies the adapter "
                         "backwards, which is not a point between the published model and the trained one")
    was: list[float] = []
    for module in lm.modules():
        if isinstance(module, LoRALinear):
            was.append(module.gain)
            module.gain = gain
    if not was:
        raise RuntimeError(
            "this model has no LoRA layers to scale: either it was built without an adapter or it has been merged "
            "(merge_lora folds the read adapter into the base weights), in which case the delta is already in the "
            "base weights and scaling nothing would report a gain that did not happen. Load with merge=False.")
    return was


def has_encoder_adapter(lm: nn.Module) -> bool:
    return any(isinstance(m, LoRALinear) and m.has_adapter("enc") for m in lm.modules())


def merge_lora(lm: nn.Module, *, force: bool = False) -> int:
    """Fold the **read** adapter into its base weight and put the plain ``nn.Linear`` back: the
    same function with one matmul per layer instead of three. Exact in float32; in bf16 the sum is
    rounded to the base's precision, so merge for CPU inference and think before merging on a
    bf16 GPU model. Returns how many layers were merged. Not reversible.

    **The rule for the ``lm`` encoder form: a model that carries an encoder adapter is not
    merged.** Merging rewrites the base weights as base+read, and the encoding pass
    (`ReaderModel._encode_lm`) needs base+enc on the same weights; after a merge it would read
    every sentence through the wrong model and nothing downstream could tell. Refusing keeps
    `MindEncoder.encode` correct by construction, which is what a stored memory depends on.
    Merging is an inference optimisation and it is simply unavailable in that form; ``force``
    exists for a caller that has already thrown the encoder away.

    **A shared-base twin is never merged, ``force`` or not** (`shared_base_twin`, row A54): its
    base weights are another reader's tensors, and the merge adds this reader's adapter into them
    in place.
    """
    if getattr(lm, SHARED_BASE, False):
        raise RuntimeError(
            "this model is a shared-base twin (row A54): its base weights are the latent reader's own tensors, and "
            "merging would write this reader's adapter into them in place and change the latent reader. A twin is "
            "never merged; load it with merge=False (load_text_twin does)")
    if not force and has_encoder_adapter(lm):
        raise RuntimeError(
            "this model carries an encoder adapter (encoder_form='lm'): merging the read adapter into the base "
            "weights would break the encoding pass, which runs on the same weights under the 'enc' adapter. "
            "Load with merge=False, or pass force=True if the encoder is not going to be used again.")
    if not force and any(isinstance(m, LoRALinear) and m.has_adapter(CALL) for m in lm.modules()):
        # Merging puts a plain nn.Linear back, and the call pair (row A31) would go with it: the
        # decision forward would then read base + read and report the untrained head's score.
        raise RuntimeError(
            "this model carries row A31's call adapter: merging would replace every adapted layer with a plain "
            "nn.Linear and drop the call pair with it. Load with merge=False.")
    n = 0
    for _, module in list(lm.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                setattr(module, child_name, child.merged_base())
                n += 1
    return n


# --------------------------------------------------------------------------------------
# Row A54: a second reader on the first one's base weights
# --------------------------------------------------------------------------------------

# The attribute that marks a module tree as a shared-base twin (`shared_base_twin`); `merge_lora` and
# `quantize_dynamic_bases` refuse a tree that carries it.
SHARED_BASE = "_jepa_shared_base"


def shared_base_twin(lm: nn.Module) -> nn.Module:
    """A second module tree over ``lm``'s own weight tensors, with every `LoRALinear` taken out: the base
    model a latent reader was built on, as a model a second reader can be built on (row A54, decision 46).

    **Why.** The text-trained reader (T17, `checkpoints/mind-reader-qwen3-text.pt`) is the same
    Qwen3-1.7B with its own LoRA, and two copies of a 1.7B base do not fit beside each other on the
    laptop's 6 GB (`docs/plan/a54-text-reader-design.md` §0.1). `apply_lora` wraps only a plain
    ``nn.Linear``, so no reader can be built on the latent reader's own tree, whose projections are
    `LoRALinear` already. This is that tree again: every module a new object, every parameter and buffer
    the **same tensor** (tied embeddings stay tied), and in each `LoRALinear`'s place a new ``nn.Linear``
    over that layer's own base weight and bias. A reader built on it (`ReaderModel` wraps it in its own
    adapters) reads through the published base and its own LoRA, and nothing of the latent reader's: the
    latent reader's tree, adapters and flags (``disabled``, ``active``, ``gain``) are other objects. No
    tensor is copied; the cost is the second reader's own adapters.

    **It refuses merge** (`merge_lora` reads the mark set here, ``force`` or not): a merge adds the read
    adapter into the base weight in place, and here the base weight is the latent reader's. `load_reader`
    merges a text reader on the CPU by default, so that default is refused too, and `load_text_twin`
    passes ``merge=False``. `quantize_dynamic_bases` is refused for the same reason. A merged ``lm`` or
    one with no adapter (its bases are not the published model), or one whose bases were quantised
    (``cpu_weights`` other than ``"float32"``, not an ``nn.Linear`` a second adapter can wrap), is refused
    here.
    """
    layers = [m for m in lm.modules() if isinstance(m, LoRALinear)]
    if not layers:
        raise RuntimeError(
            "this model has no LoRA layers: either it was built without an adapter or it has been merged (merge_lora "
            "folds the read adapter into the base weights), and then its base is not the published model a second "
            "reader was trained on. Load the latent reader with merge=False")
    if any(not isinstance(m.base, nn.Linear) for m in layers):
        raise RuntimeError(
            "this model's base layers are quantised (cpu_weights float16 or int8): a second reader's adapters wrap a "
            "plain nn.Linear over the base weight, and there is none here. Load the latent reader at cpu_weights "
            "'float32'")

    def clone(module: nn.Module) -> nn.Module:
        if isinstance(module, LoRALinear):
            module = module.base
        twin = object.__new__(type(module))
        # The instance's own containers (parameters, buffers, hooks) are copied so that wrapping or
        # registering on the twin cannot reach the original; what they hold is shared.
        state = {k: (copy.copy(v) if k.startswith("_") and isinstance(v, (dict, set)) else v)
                 for k, v in module.__dict__.items()}
        state["_modules"] = type(module._modules)(
            (name, None if child is None else clone(child)) for name, child in module._modules.items())
        twin.__dict__.update(state)
        return twin

    twin = clone(lm)
    setattr(twin, SHARED_BASE, True)
    return twin


def load_text_twin(path: str | Path, latent: "MindReader", *, batch_size: int | None = None) -> "MindReader":
    """A text-trained reader (``memory_form="text"``) built on ``latent``'s base weights through a
    `shared_base_twin`, so both readers share one card (row A54, decision 46).

    Refused when the two cannot share a base: the checkpoint is not a text reader, names another base
    model than the latent reader's (its LoRA was trained on that one), or has a query head keyed into
    another backbone's space than the latent reader's (the hop's keys are the memory's). The latent
    reader must be unmerged and at ``cpu_weights="float32"`` (`shared_base_twin`). The text reader's
    tokenizer and, where it needs one, its frozen backbone are the latent reader's objects.

    Loading changes nothing of the latent reader: no tensor of it is written (the twin shares its
    tensors read-only, and ``merge=False``), its adapters and flags are other objects, and every draw is
    seeded inside `ReaderModel` (`tests/test_a54_text_reader.py`)."""
    model = latent.model
    if model.lora_merged:
        raise RuntimeError("the latent reader has been merged: its base weights are base+read, not the published "
                           "model a text reader was trained on. Load it with merge=False")
    if model.cpu_weights != "float32":
        raise ValueError(f"the latent reader's bases are held at cpu_weights {model.cpu_weights!r}; a shared-base twin "
                         "wraps float base layers, so load it at 'float32'")
    cfg = ReaderConfig.from_json(read_checkpoint(path)["config"])
    if cfg.memory_form != "text":
        raise ValueError(f"{path} has memory_form {cfg.memory_form!r}, not 'text': it is not a text reader")
    if cfg.lm != model.cfg.lm:
        raise ValueError(f"{path} was trained on {cfg.lm!r} and the latent reader is {model.cfg.lm!r}: a shared-base "
                         "twin reads through the latent reader's base, so the two must be the same model")
    backbone = None
    if cfg.needs_backbone:
        if model.backbone is None or cfg.backbone != model.cfg.backbone:
            raise ValueError(f"{path} emits queries into {cfg.backbone!r}'s key space and the latent reader's memory is "
                             f"keyed by {model.cfg.backbone!r}")
        backbone = model.backbone
    reader = load_reader(path, model.device, lm=shared_base_twin(model.lm), tokenizer=model.tok, backbone=backbone,
                         merge=False, batch_size=latent.batch_size if batch_size is None else batch_size)
    reader.info["shared_base"] = {"lm": model.cfg.lm, "path": str(path)}
    return reader


# --------------------------------------------------------------------------------------
# Smaller base weights on the CPU, at load time
# --------------------------------------------------------------------------------------

_SMALL_FLOATS = (torch.bfloat16, torch.float16)
# What a CPU reader may hold its frozen base weights in. "float32" is what this file always did.
CPU_WEIGHTS = ("float32", "float16", "int8")


def release_freed_arenas() -> None:
    """Give the operating system back what was freed. Quantising a 360M base allocates and frees
    about 1.2 GB of float32; glibc keeps those arenas unless it is asked for them, and on a box
    with 2.3 GB free the difference between asking and not is 400 MB of resident set for the rest
    of the session. Best effort: not glibc, and the memory is still free, just not returned."""
    import gc

    gc.collect()
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


def float32_in_place(module: nn.Module) -> int:
    """Put every half-precision parameter and buffer back to float32, tensor by tensor.

    Used after `quantize_dynamic_bases`, which reads the base weights at float16 so that the
    float32 copy of a 360M model never exists. What is left in half precision afterwards is the
    embedding table and the norms, a tenth of the model, and they go back to float32 because a
    half-precision embedding would make the whole forward pass half precision on a CPU with AVX2
    and no half-precision arithmetic — where it is emulated, and where the ``gist`` prefix, which
    is float32 by construction, would not even meet it (`ReaderModel._prefix`).

    Tensor by tensor, and not ``lm.to(torch.float32)``, because the converted layers hold their
    weight in a packed object that a dtype cast has no business walking into. Returns how many
    tensors were cast.
    """
    n = 0
    for sub in module.modules():
        for name, p in list(sub._parameters.items()):
            if p is not None and p.dtype in _SMALL_FLOATS:
                p.data = p.data.float()
                n += 1
        for name, b in list(sub._buffers.items()):
            if b is not None and b.dtype in _SMALL_FLOATS:
                sub._buffers[name] = b.float()
                n += 1
    return n


def quantize_dynamic_bases(lm: nn.Module, mode: str = "float16") -> int:
    """Shrink the frozen base of every adapted layer, and nothing else.

    A9 (`docs/plan/endgame.md`) asks the chat to run under 2 GB on this four-core VPS, where about
    2.3 GB is actually free, and the ``gist`` readout **cannot merge its LoRA**: the encoder
    adapter has to stay live for every ``tell`` (`merge_lora`). So the base stays unmerged, and in
    float32 SmolLM2-360M is 1.45 GB of weights before the sentence encoder, the adapters and any
    activation — over the bound before a single token is read. ``torch.ao.quantization``'s
    dynamic quantisation over the base ``nn.Linear`` inside every `LoRALinear` is 315 of that
    model's 362 million parameters at half or a quarter of that.

    Two modes, and the measurement that chose between them (`docs/log/2026-09-19.md`, the A9
    table), on SmolLM2-135M against the same model in float32, teacher-forced over 66 positions
    of ordinary English:

    * ``"float16"`` — **weight-only**. The weights are stored as float16 and every activation and
      every accumulation stays float32 (``fbgemm_linear_fp16_weight_fp32_activation``). Top-1
      next-token agreement **1.000**, KL 0.0000 nats, the gist key/value states the memory is made
      of at cosine 1.00000. That is not luck: these weights were published in bfloat16, and
      float16 has three more mantissa bits than bfloat16, so storing them this way rounds nothing
      that was there. It is also *faster* than float32 on this CPU, because a decode step is bound
      by how many bytes of weight it reads.
    * ``"int8"`` — the weights **and the activations** are quantised, per tensor, per call. Four
      times smaller and measurably a different model: top-1 agreement **0.409**, KL 1.40 nats,
      logit cosine 0.589, gist states at cosine 0.898. Per-channel *weights* do not rescue it
      (0.394), which says the damage is on the activation side and not in the weight grid — the
      outlier-feature problem that 8-bit inference for transformers is known for. Kept because it
      is the only thing that fits if a larger reader ever has to, and never a default.

    What stays float32 in both: the LoRA ``A`` and ``B`` of both adapters, the gist memory tokens
    and recency bias, the embedding table, the norms and the frozen sentence encoder. Two things
    follow that the whole deployment rests on — `LMMindEncoder.encoder_id` hashes the memory
    tokens and the encoder adapter and **nothing that moves here**, so a memory written by the
    float32 reader is read by this one and the other way round; and the encoding pass still runs,
    because it runs on these same bases under the ``enc`` adapter and shrinking a base does not
    care which adapter is selected.
    """
    if mode not in ("float16", "int8"):
        raise ValueError(f"mode must be 'float16' or 'int8', got {mode!r}")
    if getattr(lm, SHARED_BASE, False):
        # A converted base would be this reader's own copy, beside the original the twin was built to share.
        raise RuntimeError("this model is a shared-base twin (row A54): its bases are the latent reader's tensors, "
                           "and quantising them here would copy them out from under the share")
    import warnings

    adapted = [m for m in lm.modules() if isinstance(m, LoRALinear)]
    if not adapted:
        raise RuntimeError(
            "this model has no LoRA layers to quantise: either it was built without an adapter or it has been "
            "merged (merge_lora replaces every LoRALinear with a plain nn.Linear). Shrinking the base weights and "
            "merging are alternatives, not a pair; load with merge=False.")
    dtype = torch.float16 if mode == "float16" else torch.qint8
    with warnings.catch_warnings():
        # torch 2.14 deprecates eager-mode quantisation in favour of torchao (not installed here)
        # and says so once per quantised tensor: 224 lines at 360M, in the middle of a chat's
        # loading message.
        warnings.simplefilter("ignore", category=DeprecationWarning)
        warnings.simplefilter("ignore", category=UserWarning)
        from torch.ao.quantization import quantize_dynamic

        for module in adapted:
            # The base is handed over in whatever dtype it was read at — ``Linear.from_float``
            # casts it for the observer itself. Casting the module first as well costs a *second*
            # float32 buffer of every weight, freed at a different moment than the first, and
            # measured on this VPS that fragmentation alone put 1.3 GB on the peak.
            quantize_dynamic(module, {nn.Linear}, dtype=dtype, inplace=True)
    release_freed_arenas()
    return len(adapted)


# --------------------------------------------------------------------------------------
# The projector
# --------------------------------------------------------------------------------------

class Projector(nn.Module):
    """``LayerNorm -> Linear(d_lat, d_lm) -> GELU -> Linear(d_lm, d_lm)``, plus everything else
    that is learned on the reader's side of the memory: a slot-position embedding (which of the
    K vectors this is), an entry-order embedding (recency rank, newest 0), the separator that
    closes an entry, and the type vector that marks a question given as latents.

    ``emb_rms`` is the root-mean-square of the language model's own token embeddings. The
    output layer is rescaled once at construction so a soft token starts at the scale of a real
    one; the architecture is unchanged, only where training starts from.

    ``memory_soft=False`` is the one case where a projector exists and no *memory* passes through
    it: ``memory_injection="kv"`` with the question given as latents. The recency rank then has
    nothing to index, and a parameter nothing uses never gets a gradient.
    """

    def __init__(self, d_lat: int, d_lm: int, K: int, max_entries: int, emb_rms: float = 1.0,
                 question_latents: bool = False, memory_soft: bool = True) -> None:
        super().__init__()
        self.d_lat, self.d_lm, self.K, self.max_entries = d_lat, d_lm, K, max_entries
        self.norm = nn.LayerNorm(d_lat)
        self.fc1 = nn.Linear(d_lat, d_lm)
        self.fc2 = nn.Linear(d_lm, d_lm)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.bias)
        with torch.no_grad():
            probe = self.fc2(F.gelu(self.fc1(self.norm(torch.randn(256, d_lat)))))
            self.fc2.weight.mul_(emb_rms / probe.pow(2).mean().sqrt().clamp(min=1e-8))
        self.slot_pos = nn.Parameter(torch.randn(K, d_lm) * 0.3 * emb_rms)
        self.order_emb = nn.Parameter(torch.randn(max_entries, d_lm) * 0.3 * emb_rms) if memory_soft else None
        # Only where a question is read as latents: a parameter nothing uses never gets a gradient,
        # and a checkpoint should not carry a vector that was never trained.
        self.type_q = nn.Parameter(torch.randn(d_lm) * 0.3 * emb_rms) if question_latents else None
        self.sep = nn.Parameter(torch.randn(d_lm) * emb_rms)

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        """``[N, K, d_lat] -> [N, K, d_lm]``, slot positions added; order and type are added
        where the sequence is assembled, because they belong to a use and not to an entry."""
        return self.fc2(F.gelu(self.fc1(self.norm(latents)))) + self.slot_pos


# --------------------------------------------------------------------------------------
# The memory as key/value entries at every layer
# --------------------------------------------------------------------------------------

class KVMemory(nn.Module):
    """The `Projector`'s twin on the other side of the attention: one recalled latent slot
    becomes one key/value position in **every** layer of the language model.

    Per layer ``l``: ``LayerNorm_l -> Linear_l(d_lat, 2 * n_kv_heads * head_dim)``, split into
    ``K_l`` and ``V_l``. That is `deepseek-v41-flash`'s Causal Encoder-Decoder operation
    (``C_l = H W^{KV}_l``, one representation projected per layer into the KV of every layer
    above it) applied to our stored ``[K, d_lat]``, and it is what `prefix-tuning` and
    `500xcompressor` say carries more than the same vector at the input.

    What is learned beside the projections, and why it is not the `Projector`'s copy: the slot
    position (which of the K vectors this is) and the entry-order rank (newest 0) are the same
    two signals, but they are added to the latent in ``d_lat`` and not in ``d_lm``, so they are
    different tensors. As in the projector, ``slot_pos`` is added here, in ``forward``, and
    ``order_emb`` where the sequence is assembled: the slot belongs to the entry, the recency
    rank belongs to the use.

    **Scale.** The output layer is rescaled once so a prefix key or value starts at root-mean-
    square 1, the scale a LayerNorm-ed activation has, the same one-time rescale `Projector`
    does with ``emb_rms``. Measured on SmolLM2-135M, the model's own ``k_proj`` outputs sit at
    RMS 1.4-2.7 and ``v_proj`` at 0.05-2.0 across layers, so a prefix at 1 competes with real
    keys from the first step instead of being ignored.

    **``rank``** factorises ``Linear_l`` into ``Linear(d_lat, rank, bias=False) -> Linear(rank,
    2 * d_kv)``. It exists for one reason: a committed checkpoint is under 50 MiB
    (`MAX_CHECKPOINT_BYTES`) and the full-rank form costs 7.9M parameters at SmolLM2-360M
    (32 layers x 2 x 384 x 320), which does not fit beside a rank-32 LoRA. ``0`` is full rank.
    """

    def __init__(self, d_lat: int, n_layers: int, n_kv_heads: int, head_dim: int, K: int,
                 max_entries: int, rank: int = 0, kv_rms: float = 1.0) -> None:
        super().__init__()
        self.d_lat, self.n_layers, self.K, self.max_entries = int(d_lat), int(n_layers), int(K), int(max_entries)
        self.n_kv_heads, self.head_dim, self.rank = int(n_kv_heads), int(head_dim), int(rank)
        self.kv_rms = float(kv_rms)
        self.d_kv = self.n_kv_heads * self.head_dim
        self.slot_pos = nn.Parameter(torch.randn(self.K, self.d_lat) * 0.3)
        self.order_emb = nn.Parameter(torch.randn(self.max_entries, self.d_lat) * 0.3)
        self.norms = nn.ModuleList(nn.LayerNorm(self.d_lat) for _ in range(self.n_layers))
        self.projs = nn.ModuleList(self._projection() for _ in range(self.n_layers))
        with torch.no_grad():
            probe = torch.randn(256, self.d_lat)
            for proj in self.projs:
                out = proj[-1] if isinstance(proj, nn.Sequential) else proj
                nn.init.zeros_(out.bias)
                rms = proj(probe).pow(2).mean().sqrt().clamp(min=1e-8)
                out.weight.mul_(self.kv_rms / rms)

    def _projection(self) -> nn.Module:
        if self.rank > 0:
            return nn.Sequential(nn.Linear(self.d_lat, self.rank, bias=False), nn.Linear(self.rank, 2 * self.d_kv))
        return nn.Linear(self.d_lat, 2 * self.d_kv)

    def config(self) -> dict:
        return {"d_lat": self.d_lat, "n_layers": self.n_layers, "n_kv_heads": self.n_kv_heads,
                "head_dim": self.head_dim, "K": self.K, "max_entries": self.max_entries,
                "rank": self.rank, "kv_rms": self.kv_rms}

    def forward(self, latents: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """``[B, P, d_lat]`` prefix latents, order embedding already added, to two lists of
        ``[B, n_kv_heads, P, head_dim]``, one entry per language-model layer. ``P`` is a whole
        number of entries, so tiling ``slot_pos`` over it gives every entry the same K slot
        identities whichever offset its entry starts at."""
        B, P, _ = latents.shape
        if P % self.K:
            raise ValueError(f"a KV prefix is a whole number of {self.K}-slot entries, got {P} positions")
        x = latents + self.slot_pos.repeat(P // self.K, 1)
        keys, values = [], []
        for norm, proj in zip(self.norms, self.projs):
            k, v = proj(norm(x)).split(self.d_kv, dim=-1)
            keys.append(k.view(B, P, self.n_kv_heads, self.head_dim).transpose(1, 2))
            values.append(v.view(B, P, self.n_kv_heads, self.head_dim).transpose(1, 2))
        return keys, values


class GistMemory(nn.Module):
    """Everything the ``gist`` injection learns, which is almost nothing: the K memory-token
    embeddings the encoder pass appends after a sentence, and a recency bias.

    There is no projection here and none anywhere else in this mode. What is stored is the
    encoder pass's own ``k_proj`` and ``v_proj`` outputs at the K memory positions, **before**
    the rotary embedding, flattened per slot as ``[k_0, v_0, k_1, v_1, …]`` over the language
    model's layers, so ``d_lat = n_layers * 2 * n_kv_heads * head_dim``. The reading pass
    reshapes that back and rotates the keys at *its* prefix positions, so a stored entry carries
    no position and is read at the clock position it is recalled into — which is what
    `ReaderModel._prefix` does for the projected ``kv`` mode too.

    **The clock** is ``order_bias``, a learned vector per recency rank (newest 0) and per layer,
    added to the **values** only and initialised at zero. Values, not keys, because a bias on the
    keys moves attention logits and a bias on the values moves what is read out, and "how recent
    is this" is a property of the content; zero, because the mode starts as the stored states
    exactly and learns the clock from there. The key half of ``order_vector`` is therefore always
    zero (`order_vector`), which is what keeps this the *stored* K/V and not a transform of it.
    """

    def __init__(self, d_lm: int, K: int, n_layers: int, n_kv_heads: int, head_dim: int,
                 max_entries: int, emb_rms: float = 1.0) -> None:
        super().__init__()
        self.d_lm, self.K, self.n_layers = int(d_lm), int(K), int(n_layers)
        self.n_kv_heads, self.head_dim, self.max_entries = int(n_kv_heads), int(head_dim), int(max_entries)
        self.emb_rms = float(emb_rms)
        self.d_kv = self.n_kv_heads * self.head_dim
        self.d_lat = self.n_layers * 2 * self.d_kv
        self.tokens = nn.Parameter(torch.randn(self.K, self.d_lm) * self.emb_rms)
        self.order_bias = nn.Parameter(torch.zeros(self.max_entries, self.n_layers, self.d_kv))

    def config(self) -> dict:
        return {"d_lm": self.d_lm, "K": self.K, "n_layers": self.n_layers, "n_kv_heads": self.n_kv_heads,
                "head_dim": self.head_dim, "max_entries": self.max_entries, "emb_rms": self.emb_rms,
                "d_lat": self.d_lat}

    def order_vector(self) -> torch.Tensor:
        """``[max_entries, d_lat]``: the recency bias laid out like a stored entry, zero on every
        layer's key half."""
        b = self.order_bias
        return torch.cat([torch.zeros_like(b), b], -1).reshape(self.max_entries, self.d_lat)


class CEDMemory(nn.Module):
    """`GistMemory`'s compression: store **one** hidden state per slot and rebuild every layer's
    key and value from it at read time (row A23, `docs/plan/endgame.md`).

    `deepseek-v41-flash`'s Causal Encoder-Decoder, which `docs/research/06-iterative-refinement-
    and-beyond-gpu.md` Part C records in full: for the upper half of a 40-layer model no layer
    computes its own global KV, and every layer's entries are a layer-dependent linear projection
    of one hidden state, ``C_l = H_{L/2} W^{KV}_l``, at quality "comparable to the baseline".
    `gist` is the opposite extreme — every layer's K and V kept verbatim, so ``d_lat`` is
    ``n_layers * 2 * n_kv_heads * head_dim`` and an entry costs 224 KiB at Qwen2.5-1.5B. Here the
    stored unit is ``[K, d_model]``: 24 KiB at that reader, and, the part that matters more,
    **an entry's size stops depending on the architecture's key-value width**, which is what made
    a wide-KV base model unaffordable (Qwen3-1.7B's eight KV heads cost 896 KiB an entry).

    What is stored is the encoder pass's hidden state at the **middle layer** (`mid`), the
    boundary DeepSeek's encoder half ends at, at the K memory positions. What is learned is here:
    the K memory-token embeddings the encoder pass appends (as in `GistMemory`), a recency
    embedding, and per layer ``LayerNorm -> Linear(d_model, rank, bias=False) -> Linear(rank,
    2 * d_kv)``. The projections live in the **checkpoint**, never in a stored entry, so the cost
    is paid once and not per memory: 3.79M parameters (7.2 MiB at float16) at Qwen2.5-1.5B with
    ``rank=64``, inside the 50 MiB a committed checkpoint may be (`MAX_CHECKPOINT_BYTES`).

    **This is not the projector that failed three times.** Those bridged a frozen sentence
    encoder's space into the language model's input embeddings, trained from scratch. Both ends
    of this one are inside one model and the source is a hidden state that model itself produced,
    which is the change that made `gist` work (`docs/log/2026-09-21.md`).

    **No slot-position parameter**, unlike `KVMemory` and for `GistMemory`'s reason: the stored
    vector at slot k descends from memory token k, so slot identity is already in it, and a
    parameter that re-adds what is there would be trained to cancel itself.

    **The norm is not applied here.** These projections emit a *pre*-QK-norm key, exactly what
    ``k_proj`` emits, and `ReaderModel._ced_kv` applies the family's ``k_norm`` to it afterwards;
    the reasoning is in that method. ``forward`` therefore returns flat ``[B, P, d_kv]`` tensors,
    the layout `_qk_normed` takes, and the reshape into heads happens after the norm — the same
    order the attention itself uses.

    **Scale.** As in `KVMemory`, each layer's output is rescaled once at construction so a prefix
    key or value starts at root-mean-square ``kv_rms``, which is where a real key sits, so the
    prefix competes from the first step instead of being ignored. On a QK-norm family the key
    half of that rescale is washed out by ``k_norm`` a moment later; the value half is not, and no
    family in this readout norms values.
    """

    def __init__(self, d_lm: int, K: int, n_layers: int, n_kv_heads: int, head_dim: int,
                 max_entries: int, rank: int = 64, emb_rms: float = 1.0, kv_rms: float = 1.0) -> None:
        super().__init__()
        self.d_lm, self.K, self.n_layers = int(d_lm), int(K), int(n_layers)
        self.n_kv_heads, self.head_dim, self.max_entries = int(n_kv_heads), int(head_dim), int(max_entries)
        self.rank, self.emb_rms, self.kv_rms = int(rank), float(emb_rms), float(kv_rms)
        self.d_kv = self.n_kv_heads * self.head_dim
        # One hidden state per slot: the whole point of the mode, and why the entry no longer
        # knows how wide the model's keys are.
        self.d_lat = self.d_lm
        self.tokens = nn.Parameter(torch.randn(self.K, self.d_lm) * self.emb_rms)
        # The clock, in the space the entry is stored in, and zero to start: the mode begins as
        # the projection of the stored state exactly and learns recency from there, which is
        # `GistMemory.order_bias`'s reason. It cannot be a bias on the values alone here, because
        # one stored vector feeds both halves of every layer.
        self.order_emb = nn.Parameter(torch.zeros(self.max_entries, self.d_lm))
        self.norms = nn.ModuleList(nn.LayerNorm(self.d_lm) for _ in range(self.n_layers))
        self.projs = nn.ModuleList(self._projection() for _ in range(self.n_layers))
        with torch.no_grad():
            probe = torch.randn(256, self.d_lm)
            for proj in self.projs:
                nn.init.zeros_(proj[-1].bias)
                rms = proj(probe).pow(2).mean().sqrt().clamp(min=1e-8)
                proj[-1].weight.mul_(self.kv_rms / rms)

    @property
    def mid(self) -> int:
        """Which of ``output_hidden_states``' boundaries is stored: the output of the bottom half,
        ``H_{L/2}`` in `deepseek-v41-flash`'s notation, which is ``hidden_states[n_layers // 2]``
        because element ``i`` of that tuple is the *input* to layer ``i``. Floored at 1 so a
        one-layer model stores a state a layer has actually written."""
        return max(1, self.n_layers // 2)

    def _projection(self) -> nn.Module:
        if self.rank < 1:
            raise ValueError(f"a CED projection is low-rank by construction, got rank {self.rank}; full rank at "
                             "Qwen2.5-1.5B is 22M parameters and does not fit the checkpoint bound")
        return nn.Sequential(nn.Linear(self.d_lm, self.rank, bias=False), nn.Linear(self.rank, 2 * self.d_kv))

    def config(self) -> dict:
        return {"d_lm": self.d_lm, "K": self.K, "n_layers": self.n_layers, "n_kv_heads": self.n_kv_heads,
                "head_dim": self.head_dim, "max_entries": self.max_entries, "rank": self.rank,
                "emb_rms": self.emb_rms, "kv_rms": self.kv_rms, "d_lat": self.d_lat, "mid_layer": self.mid}

    def forward(self, latents: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """``[B, P, d_model]`` prefix states, recency already added, to two lists of flat
        ``[B, P, d_kv]``, one per language-model layer: the keys **before** ``k_norm`` and before
        the rotation, and the values as they are read."""
        keys, values = [], []
        for norm, proj in zip(self.norms, self.projs):
            k, v = proj(norm(latents)).split(self.d_kv, dim=-1)
            keys.append(k)
            values.append(v)
        return keys, values


class QueryHead(nn.Module):
    """The reader's way of asking for what it has not got: a vector in the memory's key space,
    read off its own hidden state, with no token decoded (A12, `docs/plan/endgame.md`).

    ``token`` is one learned embedding at the scale of a real one, appended after the question.
    The hidden state at that position has read the recalled entries and the question, so what is
    *missing* from them is as available there as what is present — "the fact about Ottoline's
    city" is a function of both. ``LayerNorm -> Linear(d_lm, d_key)`` and an L2 normalisation
    make it a unit vector, which is what `memory.LatentMemory.recall` compares by cosine.

    `treehop` (`docs/research/papers.md`) is the published form: the next query embedding
    computed from the current one and what it retrieved, InfoNCE against the store's negatives,
    no rewriting and no text at inference. The difference here is that the state it is read from
    is the reader's own, so the question and the first recall are already mixed in it and there
    is nothing to combine by hand.

    ``d_key`` is the frozen backbone's width and not a chosen size: the keys this is trained
    toward are that backbone's pooled vectors, and nothing else addresses this memory
    (`encoder.py`).
    """

    def __init__(self, d_lm: int, d_key: int, emb_rms: float = 1.0, *, fire_gate: bool = False) -> None:
        super().__init__()
        self.d_lm, self.d_key = int(d_lm), int(d_key)
        self.token = nn.Parameter(torch.randn(self.d_lm) * emb_rms)
        self.norm = nn.LayerNorm(self.d_lm)
        self.proj = nn.Linear(self.d_lm, self.d_key)
        nn.init.zeros_(self.proj.bias)
        # Row A31's R4, built last so that a head without it draws exactly what it always drew.
        self.gate = FireGate(self.d_lm) if fire_gate else None

    def config(self) -> dict:
        # The key only where there is a gate, so every checkpoint written before R4 records the
        # config it always recorded.
        return {"d_lm": self.d_lm, "d_key": self.d_key, **({"fire_gate": True} if self.gate is not None else {})}

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """``[..., d_lm]`` hidden states to ``[..., d_key]`` unit vectors. Float32 throughout,
        as the bottleneck of the ``lm`` form is: a key is compared by cosine against float32
        vectors out of the backbone, and bf16 costs three digits of that comparison."""
        return F.normalize(self.proj(self.norm(hidden.float())), dim=-1)


class FireGate(nn.Module):
    """Row A31's R4: whether the think step at the answer cue should fetch, read off the same
    hidden state the query head reads (`QueryHead`), as a probability.

    ``LayerNorm`` **without** an affine part, then ``Linear(d_lm, 1)`` and a sigmoid: a logistic
    regression on the normalised state, which is exactly what `scripts/fit_fire_gate.py` fits on
    CPU from states dumped by `scripts/eval_mind.py --dump-think` and folds into a checkpoint as
    ``query_head.gate.proj.*``. The norm has no parameters so the offline fit and this module
    agree by construction (the fit applies the same normalisation, same ``EPS``, in numpy), and
    the gate never trains inside `train_reader.py`: it has no loss there.

    The decode runs under bf16 autocast on CUDA, and autocast would run the ``Linear`` in bf16
    (three significant digits) whatever dtype its input has. `logit` therefore switches autocast
    **off** and computes in float32, weights included, so the score the decode compares with tau
    is the score the offline fit computes, to float32 tolerance
    (`tests/test_mind_reader.py`, the forced-bf16 test).

    Neither the untrained signals (``p_abstain``, the recall's cosine) separated "needs a second
    fact" from "was never told" (`docs/log/2026-09-23.md`, 20:50 and 23:30); this one is learned
    from labels the data already has.
    """

    EPS = 1e-5

    def __init__(self, d_lm: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(int(d_lm), eps=self.EPS, elementwise_affine=False)
        self.proj = nn.Linear(int(d_lm), 1)

    def logit(self, hidden: torch.Tensor) -> torch.Tensor:
        """``[..., d_lm]`` states to ``[...]`` logits, float32 throughout: autocast disabled
        here, so an enclosing bf16 autocast (the decode's) cannot lower the ``Linear``."""
        with torch.autocast(hidden.device.type, enabled=False):
            x = self.norm(hidden.float())
            return F.linear(x, self.proj.weight.float(), self.proj.bias.float()).squeeze(-1)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.logit(hidden))


class CallHead(nn.Module):
    """Row A31's call route (pre-registered 2026-09-24): whether this question should call the
    memory at the answer cue, as a probability the reader was **trained** to give.

    Every signal before it read a state trained with no reason to encode "a lookup would help"
    (R1-R4, `docs/log/2026-09-23.md`); this one is fine-tuned on outcome labels -- call iff the
    hop at step 0 strictly improved the answer -- by `scripts/train_call.py`. It has three parts:

    * ``token``, a learned decision embedding fed at the answer cue in place of the first answer
      token, initialised as a **copy of** `QueryHead.token` (`ReaderModel.init_call_from_query`),
      so an untrained head reads the very state R4's gate read;
    * the ``"call"`` LoRA pair (`LoRALinear`), live for that one forward and stacked on the read
      adapter, so the state can learn to carry what the frozen one did not;
    * a non-affine ``LayerNorm`` and ``Linear(d_lm, 1)``, scored in float32 with autocast off,
      exactly as `FireGate` is, so the score the decode compares with tau is the one training fit.

    The decision column is masked out of the decode afterwards, so a row that does not call
    answers exactly as hop-off does (`ReaderModel.generate_scored`) -- exactly only when no row of
    its batch calls, or all do. Under the rebuild, a batch where some rows call is re-prefilled
    whole and a non-calling row is laid out again with its decoded tokens, which in bf16 carries
    numeric noise; the reads-nothing control under the same rule measures it.
    """

    EPS = 1e-5

    def __init__(self, d_lm: int, emb_rms: float = 1.0) -> None:
        super().__init__()
        self.d_lm = int(d_lm)
        self.token = nn.Parameter(torch.randn(self.d_lm) * emb_rms)
        self.norm = nn.LayerNorm(self.d_lm, eps=self.EPS, elementwise_affine=False)
        self.proj = nn.Linear(self.d_lm, 1)

    def logit(self, hidden: torch.Tensor) -> torch.Tensor:
        """``[..., d_lm]`` states to ``[...]`` logits, float32 throughout (see `FireGate.logit`)."""
        with torch.autocast(hidden.device.type, enabled=False):
            x = self.norm(hidden.float())
            return F.linear(x, self.proj.weight.float(), self.proj.bias.float()).squeeze(-1)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.logit(hidden))


class PrefixKV:
    """A read-only ``past_key_values`` that prepends fixed key/value entries at every layer.

    **Stateless on purpose.** ``update`` returns ``cat(prefix, new)`` and stores nothing, so the
    forward that gradient checkpointing replays during the backward returns exactly what the
    first forward returned; a growing cache would append the replayed states a second time. That
    is why `transformers`' ``GradientCheckpointingLayer`` nulls a cache under checkpointing
    unless the layer says ``_can_checkpoint_with_cache`` — which `ReaderModel` sets on its own
    layers, and only because this object is read-only.

    It duck-types the handful of methods `transformers` asks of a cache during a forward pass
    (`masking_utils.create_causal_mask` reads the two sizes; the attention calls ``update``) and
    deliberately not the rest: it is not a cache, it is a prefix. Decoding uses a real
    ``DynamicCache`` pre-filled with the same tensors (`ReaderModel.generate`).
    """

    is_compileable = False

    def __init__(self, keys: list[torch.Tensor], values: list[torch.Tensor]) -> None:
        self.keys, self.values = keys, values
        self.length = int(keys[0].shape[-2])

    def __len__(self) -> int:
        return len(self.keys)

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self.length

    def get_query_offset(self, layer_idx: int = 0) -> int:
        return self.length

    def get_mask_sizes(self, query_length: int, layer_idx: int = 0) -> tuple[int, int]:
        return self.length + query_length, 0

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int,
               *args, **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
        return (torch.cat([self.keys[layer_idx].to(key_states.dtype), key_states], -2),
                torch.cat([self.values[layer_idx].to(value_states.dtype), value_states], -2))


# --------------------------------------------------------------------------------------
# Configuration and the unit of work
# --------------------------------------------------------------------------------------

@dataclass
class ReaderConfig:
    lm: str = DEFAULT_LM
    backbone: str = DEFAULT_BACKBONE
    pooling: str = "auto"
    memory_form: str = "latents"
    question_form: str = "tokens"
    # Where the latents come from; the key is the frozen backbone's pooled vector either way.
    # Absent from every checkpoint written before 2026-09-18, which `from_json` reads as the
    # default, because that is what those files hold.
    encoder_form: str = "compressor"
    # Where a recalled latent enters the language model. "embed" is the soft-token path this
    # file always had and is the default, so a checkpoint written before this field existed
    # reads back as exactly the model it was.
    memory_injection: str = "embed"
    # 0 is a full-rank Linear(d_lat, 2 * n_kv_heads * head_dim) per layer; a positive rank
    # factorises it, which is how the KV memory fits beside a rank-32 LoRA under the 50 MiB a
    # committed checkpoint may be (`KVMemory`).
    kv_rank: int = 0
    # The rank of the `ced` injection's per-layer projections, which are low-rank by construction
    # and have no full-rank setting (`CEDMemory`). Absent from every checkpoint written before
    # 2026-09-21; nothing outside that mode reads it, so those files are unchanged by its default.
    ced_rank: int = 64
    K: int = 8
    n_layers: int = 3
    d_lat: int = 384
    n_heads: int = 6
    ffn_mult: int = 4
    token_pos: bool = True
    # The compressor's per-slot positional prior (`encoder.Compressor`). New by default; read
    # back as False for any checkpoint written before it existed, in `from_json` below.
    slot_prior: bool = True
    lora_r: int = 32
    lora_alpha: float = 64.0
    lora_dropout: float = 0.0
    lora_targets: tuple = LORA_TARGETS
    # The encoder-side adapter of the `lm` form. 16 and 16 keep the two adapters of a 360M reader
    # inside the 50 MiB a committed checkpoint may be; `scripts/train_reader.py` asserts it before
    # the run. ``None`` alpha is 2r, the ratio the single-adapter default (32 / 64) already used.
    enc_lora_r: int = 16
    enc_lora_alpha: float | None = None
    max_entries: int = 8
    enc_max_len: int = 128
    max_question_tokens: int = 64
    max_fact_tokens: int = 128
    max_target_tokens: int = 32
    max_ae_tokens: int = 64
    ae_weight: float = 1.0
    query_prefix: str = ""
    # A12's latent hop. False in every checkpoint written before 2026-09-19, which `from_json`
    # reads as the default, so none of them builds a head and none of them changes.
    query_head: bool = False
    # The width of the space the head emits into: the frozen backbone's, overridden from the
    # built backbone in `ReaderModel.__init__` the way `gist` overrides ``d_lat``, so the
    # checkpoint records the value that was really used.
    d_key: int = 384
    # InfoNCE temperature for `ReaderModel.hop_loss`. bge-small puts unrelated sentence pairs
    # around cosine 0.6-0.75 and related ones around 0.85, so 0.05 turns that 0.1-0.25 gap into
    # 2-5 logits; a larger temperature leaves the positive and the hardest negative inside one.
    hop_temperature: float = 0.05
    # Row A31's R4, `FireGate` on the query head. False in every checkpoint written before
    # 2026-09-23, which `from_json` reads as the default, so none of them builds one; True only
    # in a file `scripts/fit_fire_gate.py` wrote, whose gate tensors `load_trainable_state` then
    # requires -- a gate asked for and not found is refused, not left at its initialisation.
    fire_gate: bool = False
    # Row A31's call route (`CallHead`): the decision head and the rank of its own LoRA pair.
    # False and 0 in every checkpoint written before 2026-09-24, which `from_json` reads as the
    # defaults, so none of them builds either. ``call_alpha`` None is 2r, as for the other pairs.
    call_head: bool = False
    call_r: int = 0
    call_alpha: float | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        if self.memory_form not in MEMORY_FORMS:
            raise ValueError(f"memory_form must be one of {MEMORY_FORMS}, got {self.memory_form!r}")
        if self.question_form not in QUESTION_FORMS:
            raise ValueError(f"question_form must be one of {QUESTION_FORMS}, got {self.question_form!r}")
        if self.encoder_form not in ENCODER_FORMS:
            raise ValueError(f"encoder_form must be one of {ENCODER_FORMS}, got {self.encoder_form!r}")
        if self.memory_injection not in MEMORY_INJECTIONS:
            raise ValueError(f"memory_injection must be one of {MEMORY_INJECTIONS}, got {self.memory_injection!r}")
        if self.kv_rank < 0:
            raise ValueError(f"kv_rank must be 0 (full rank) or positive, got {self.kv_rank}")
        if self.ced_rank < 1:
            raise ValueError(f"ced_rank must be at least 1: the `ced` projections are low-rank by construction "
                             f"(`CEDMemory`), got {self.ced_rank}")
        if self.memory_injection in ("gist", "ced"):
            # The stored unit is a state of the encoder pass itself — every layer's key and value
            # in `gist`, the middle layer's hidden state in `ced` — so the encoder has to be the
            # reader's own language model. A frozen sentence encoder has no such state to give,
            # and neither mode builds anything that could bridge one: `gist` has no projection at
            # all, and `ced`'s projections start from a hidden state of *this* model, which is the
            # whole reason they are not the bridge that failed three times.
            what = ("the reader's own language model's key/value states" if self.memory_injection == "gist"
                    else "a hidden state of the reader's own language model")
            if self.encoder_form != "lm":
                raise ValueError(f"memory_injection {self.memory_injection!r} stores {what} and needs "
                                 "encoder_form='lm'; there is nothing in this mode to bridge a sentence encoder's "
                                 "latents from another space")
            if self.question_form == "latents":
                raise ValueError(f"memory_injection {self.memory_injection!r} has no projector into the input "
                                 "embeddings, so a question cannot be read as soft tokens; use "
                                 "question_form='tokens'")
        if self.encoder_form == "lm" and self.enc_lora_r < 1:
            raise ValueError("encoder_form 'lm' needs an encoder adapter: enc_lora_r must be at least 1")
        if self.enc_lora_alpha is None:
            self.enc_lora_alpha = 2.0 * self.enc_lora_r
        if self.hop_temperature <= 0:
            raise ValueError(f"hop_temperature divides a cosine and must be positive, got {self.hop_temperature}")
        if self.fire_gate and not self.query_head:
            raise ValueError("fire_gate reads the state the query head reads, at the think step; it needs query_head=True")
        if self.call_head and not self.query_head:
            raise ValueError("call_head starts from the query head's token and a firing row asks with the query head; "
                             "it needs query_head=True")
        if self.call_r < 0 or (self.call_r and not self.call_head):
            raise ValueError(f"call_r is the rank of the call head's own LoRA pair: 0, or positive with "
                             f"call_head=True, got {self.call_r} (call_head={self.call_head})")
        if self.call_r and self.call_alpha is None:
            self.call_alpha = 2.0 * self.call_r
        self.lora_targets = tuple(self.lora_targets)

    @property
    def needs_latents(self) -> bool:
        return self.memory_form == "latents" or self.question_form == "latents"

    @property
    def needs_backbone(self) -> bool:
        """Whether the frozen sentence encoder has to be there. It writes the key in every form
        that stores anything, and it also fixes the space `QueryHead` emits into, so a reader
        with a hop head needs one even in an arm that reads no latents at all."""
        return self.needs_latents or self.query_head

    @property
    def embed_injection(self) -> bool:
        """Whether recalled entries become soft input tokens. An arm that reads no latents
        injects nothing whatever ``memory_injection`` says, the rule ``enc_r`` already uses."""
        return self.memory_form == "latents" and self.memory_injection in ("embed", "both")

    @property
    def prefix_injection(self) -> bool:
        """Whether recalled entries become a key/value prefix at every layer, however written."""
        return self.memory_form == "latents" and self.memory_injection in ("kv", "both", "gist", "ced")

    @property
    def kv_injection(self) -> bool:
        """Whether a learned per-layer projection (`KVMemory`) writes that prefix."""
        return self.memory_form == "latents" and self.memory_injection in ("kv", "both")

    @property
    def gist_injection(self) -> bool:
        """Whether the stored latent *is* the prefix: the encoder pass's own key/value states,
        with no projection between writing and reading."""
        return self.memory_form == "latents" and self.memory_injection == "gist"

    @property
    def ced_injection(self) -> bool:
        """Whether the stored latent is one hidden state per slot that every layer's key and
        value is rebuilt from at read time (`CEDMemory`)."""
        return self.memory_form == "latents" and self.memory_injection == "ced"

    @property
    def enc_r(self) -> int:
        """The encoder adapter's rank where one is built, 0 where it is not: an arm that reads no
        latents trains no encoder, whatever ``encoder_form`` says."""
        return self.enc_lora_r if (self.needs_latents and self.encoder_form == "lm") else 0

    def to_json(self) -> dict:
        d = asdict(self)
        d["lora_targets"] = list(self.lora_targets)
        return d

    @classmethod
    def from_json(cls, d: dict) -> "ReaderConfig":
        known = {f.name for f in fields(cls)}
        kw = {k: v for k, v in d.items() if k in known}
        # ``slot_prior`` is a property of the compressor and is written twice: as a field here and
        # inside ``config["compressor"]``. A checkpoint from before it existed has neither, and it
        # was trained without one, so it is False and its latents come back exactly as they were.
        kw.setdefault("slot_prior", bool((d.get("compressor") or {}).get("slot_prior", False)))
        return cls(**kw)


@dataclass
class Example:
    """One sequence. ``entries`` are the recalled memories, oldest first: sentences when the
    reader does its own encoding (training, reader-only evaluation, the text arm) or
    ``[K, d_lat]`` arrays when they come out of a memory. ``target`` is None at inference.

    ``"hop"`` is the third task and the only one with no token target at all: it ends at the
    ``<query>`` position and its output is a vector, not words (`ReaderModel.query_vectors`).
    Its supervision is a key, so ``target`` stays None and the answer fact travels beside the
    example (`ReaderModel.hop_loss`).

    ``hop_after`` moves a hop's ``<query>`` position to where a think step fired *during* the
    answer would read the same head (row A31's pre-pilot): None is the trained layout, the query
    right after the question; 0 puts it after the answer cue ``"\\nAnswer:"``; k > 0 after the
    cue and the first k tokens of ``target``, teacher-forced and never labelled. Nothing about
    the head changes, only the state it is read from."""

    task: str = "qa"                          # "qa" | "ae" | "hop"
    entries: list = field(default_factory=list)
    question: str = ""
    target: str | None = None
    idk: bool = False                         # the target is the abstention string
    hop_after: int | None = None              # a hop's <query> after "\nAnswer:" and this many target tokens


@dataclass
class Generation:
    """What one greedy decode produced, and the one number the abstention decision reads.

    ``p_abstain`` is, per row, the probability the model gave the abstention's **first** token at
    the **first** generated position: its confidence that this is a question to refuse, read
    before anything has been committed to. It is computed whatever ``abstain_threshold`` is, so
    an evaluator can report it without changing a word of what was said. It is read before any
    hop as well: it is the number the ``p_abstain`` fire rule reads, and a row that hopped at
    step 0 answered from a context this number was not read in.

    The hop fields (row A31, `ReaderModel.generate_scored`) are per row: the decode steps at
    which a hop fired; ``hop_added``, how many fetched entries are **in the row's context** after
    its last insertion (not how many the closure returned: the context holds ``max_entries`` and
    no more); ``hop_dropped``, how many entries the hops cost — older entries pushed out of the
    context, or fetched ones never admitted to it; and the query the head emitted at each firing
    (float32 CPU arrays, one per firing, the row's **own** query even when ``shuffle_query``
    handed the fetch another row's). Empty from a decode with the hop off, and empty lists here
    so that every caller that built one of these before the hop existed still can.

    ``gate_score`` is R4's (``fire=("gate", tau)``): per row, the probability `FireGate` gave at
    the think step at step 0, the number the rule compared with ``tau``, and None on a row it was
    not computed for (every row of a decode under any other rule). ``think_hidden`` and
    ``think_query`` are the dump path (``record_think=True``): ``[B, d_lm]`` and ``[B, d_key]``
    float32 arrays, the state at the think step at step 0 and the query the head read off it,
    for a decode in which nothing fired. None otherwise.

    ``call_prob`` is row A31's call route (``fire=("call", tau)`` or ``record_call=True``): per
    row, the probability `CallHead` gave at the decision token at step 0, and None on a row it was
    not computed for (every row of a decode under any other rule, and every row of the second
    look's inherited ``("rows", mask)``, which decides nothing). A decode that records per-step
    features scores the call at step 0 too, and fills it the same way.

    ``step_features`` is row A31's E2 instrument (``record_steps``): per row, one dict per decode
    step ``t <= record_steps`` at which the row was still live, read **before** that step's fire
    decision -- the call head at step ``t``, next-token entropy, top-1 probability and top-1 minus
    top-2 margin, the first look's ``p_abstain``, the fires so far, what the context holds and the
    novelty of what a think-step fetch would add. Empty from a decode that records nothing.
    """

    texts: list[str]
    p_abstain: list[float]
    hop_steps: list[list[int]] = field(default_factory=list)
    hop_added: list[int] = field(default_factory=list)
    query_keys: list[list[np.ndarray]] = field(default_factory=list)
    hop_dropped: list[int] = field(default_factory=list)
    gate_score: list[float | None] = field(default_factory=list)
    think_hidden: np.ndarray | None = None
    think_query: np.ndarray | None = None
    call_prob: list[float | None] = field(default_factory=list)
    step_features: list[list[dict]] = field(default_factory=list)


@dataclass
class Assembled:
    embeds: torch.Tensor      # [B, T, d_lm]
    mask: torch.Tensor        # [B, T] bool, False on padding
    labels: torch.Tensor      # [B, T] long, -100 everywhere but the target tokens
    n_prompt: list[int]       # prompt length per example, before padding
    n_target: list[int]       # target tokens per example, EOS included
    # The KV memory's side of the sequence, None unless `ReaderConfig.prefix_injection`. The prefix
    # is **left**-padded, so a row's real entries are contiguous and end where the tokens begin
    # and no padding ever lands between two of its slots.
    kv_latents: torch.Tensor | None = None   # [B, P, d_lat], order embedding added, P = max_entries_in_batch * K
    kv_mask: torch.Tensor | None = None      # [B, P] bool, False on the padded entries
    n_kv: list[int] | None = None            # real prefix positions per example


def _as_array(z) -> np.ndarray:
    """An entry's latents as a float32 array, whether it came as a tensor or an array: the one
    form in which a stored entry and the same entry fetched again compare equal."""
    return (z.detach().float().cpu().numpy() if torch.is_tensor(z) else np.asarray(z, dtype=np.float32))


class FireRule:
    """When a hop fires *during* the answer (row A31), parsed once from the caller's tuple.

    ``("step", t)`` is R0: every row fires at decode step ``t``, the cost ceiling. ``("p_abstain",
    tau)`` is R1: a row fires at step 0 when its `Generation.p_abstain` is at or above ``tau`` —
    the reader about to refuse asks first. ``("entropy", tau, t_max)`` is R2: a row fires at the
    first step ``t <= t_max`` whose next-token entropy (nats, over the whole vocabulary) is at or
    above ``tau``. ``("p_abstain_band", lo, hi)`` is R1 with a ceiling: a row fires at step 0
    when ``lo <= p_abstain < hi`` -- the pilot's R1 fired on 86.5 % of never-told questions,
    whose first look sits near a refusal, and a band below that is what
    `scripts/a31_fire_calibrate.py` chooses. ``("gate", tau)`` is R4: a row fires at step 0 when
    `FireGate`'s probability, read at the think step, is at or above ``tau`` -- the think step
    runs for every row and only the firing rows fetch. ``("random", p)`` is R4's fire-rate-matched
    control: a row fires at step 0 when a uniform draw seeded by its **question text**
    (`FireRule.draw`) is below ``p``, so the rate is the gate's and the choice is not.
    ``("call", tau)`` is the call route: a row fires at step 0 when `CallHead`'s probability at
    the decision token is at or above ``tau``. ``("rows", mask)`` decides nothing: it fires at
    step 0 exactly the rows ``mask`` names, which is how a second look inherits the first look's
    call instead of calling again (`system.Mind._look_again`). ``("at", steps)`` is ``rows``
    generalised to any step, the forced schedule of row A31's E2 outcome table
    (`scripts/e2_table.py`): ``steps`` holds one set of decode steps per row, and a row fires at
    exactly the steps its set names -- so every fire schedule can be decoded once per question and
    a rule searched against the outcomes offline, not in live runs. A rule is asked once per step,
    before that step's token is committed, and it says nothing about rows that are done or have
    used their ``hop_max``; `ReaderModel` applies those.
    """

    KINDS = ("step", "p_abstain", "entropy", "p_abstain_band", "gate", "random", "call", "rows", "at")

    @staticmethod
    def draw(question: str) -> float:
        """The random rule's uniform number in [0, 1) for one question: seeded by the text alone,
        so it does not depend on the batch, the order or the process (``hash`` is salted), and a
        question asked on its first look and again on its second draws the same number."""
        return int(hashlib.sha256(f"random-fire|{question}".encode()).hexdigest()[:8], 16) / float(16 ** 8)

    def __init__(self, spec) -> None:
        if not isinstance(spec, (tuple, list)) or not spec or spec[0] not in self.KINDS:
            raise ValueError(f"a fire rule is ('step', t), ('p_abstain', tau), ('entropy', tau, t_max), "
                             f"('p_abstain_band', lo, hi), ('gate', tau), ('random', p), ('call', tau), "
                             f"('rows', mask) or ('at', steps), got {spec!r}")
        self.kind = str(spec[0])
        self.hi = None
        self.rows = None
        self.steps = None

        def step(x) -> int | None:
            try:
                ok = math.isfinite(float(x)) and int(x) == x and int(x) >= 0
            except (TypeError, ValueError, OverflowError):
                return None
            return int(x) if ok else None

        def number(x) -> float | None:
            # A nan threshold compares False with everything, so a rule over it never fires and
            # reads as "the hop did nothing"; an infinite one is the same rule said less plainly.
            try:
                x = float(x)
            except (TypeError, ValueError):
                return None
            return x if math.isfinite(x) else None

        if self.kind == "step":
            if len(spec) != 2 or step(spec[1]) is None:
                raise ValueError(f"('step', t) takes one non-negative decode step, got {spec!r}")
            self.t, self.tau, self.t_max = step(spec[1]), None, None
        elif self.kind == "p_abstain":
            tau = number(spec[1]) if len(spec) == 2 else None
            if tau is None or not 0.0 <= tau <= 1.0:
                raise ValueError(f"('p_abstain', tau) takes one finite probability in [0, 1], got {spec!r}")
            self.t, self.tau, self.t_max = 0, tau, 0
        elif self.kind == "p_abstain_band":
            lo, hi = (number(spec[1]), number(spec[2])) if len(spec) == 3 else (None, None)
            # lo == hi would be a rule that never fires, which reads as "the hop did nothing".
            if lo is None or hi is None or not 0.0 <= lo < hi <= 1.0:
                raise ValueError(f"('p_abstain_band', lo, hi) takes two finite probabilities, 0 <= lo < hi <= 1, "
                                 f"got {spec!r}")
            self.t, self.tau, self.t_max, self.hi = 0, lo, 0, hi
        elif self.kind in ("gate", "call"):
            tau = number(spec[1]) if len(spec) == 2 else None
            if tau is None or not 0.0 <= tau <= 1.0:
                raise ValueError(f"('{self.kind}', tau) takes one finite probability in [0, 1], got {spec!r}")
            self.t, self.tau, self.t_max = 0, tau, 0
        elif self.kind == "rows":
            mask = spec[1] if len(spec) == 2 else None
            if torch.is_tensor(mask):
                mask = mask.tolist()
            if (not isinstance(mask, (list, tuple, np.ndarray))
                    or not all(isinstance(x, (bool, np.bool_)) for x in list(mask))):
                raise ValueError(f"('rows', mask) takes one bool per row of the batch, got {spec!r}")
            self.rows = tuple(bool(x) for x in mask)
            self.t, self.tau, self.t_max = 0, None, 0
        elif self.kind == "at":
            sets = spec[1] if len(spec) == 2 else None
            # A bool is an int to Python, and ``True`` read as step 1 would be a schedule nobody wrote.
            ok = isinstance(sets, (list, tuple)) and all(
                isinstance(s, (list, tuple, set, frozenset))
                and all(not isinstance(x, (bool, np.bool_)) and step(x) is not None for x in s) for s in sets)
            if not ok:
                raise ValueError(f"('at', steps) takes one collection of non-negative decode steps per row, got {spec!r}")
            self.steps = tuple(tuple(sorted({step(x) for x in s})) for s in sets)
            self.t, self.tau = None, None
            self.t_max = max((s[-1] for s in self.steps if s), default=0)
        elif self.kind == "random":
            p = number(spec[1]) if len(spec) == 2 else None
            # p == 0 would be a control that never fires, which reads as "the hop did nothing".
            if p is None or not 0.0 < p <= 1.0:
                raise ValueError(f"('random', p) takes one firing probability, 0 < p <= 1, got {spec!r}")
            self.t, self.tau, self.t_max = 0, p, 0
        else:
            tau = number(spec[1]) if len(spec) == 3 else None
            if tau is None or tau < 0.0 or step(spec[2]) is None:
                raise ValueError(f"('entropy', tau, t_max) takes a finite entropy in nats and a last step, got {spec!r}")
            self.t, self.tau, self.t_max = None, tau, step(spec[2])

    def spec(self) -> tuple:
        if self.kind == "p_abstain_band":
            return (self.kind, self.tau, self.hi)
        if self.kind == "rows":
            return (self.kind, self.rows)
        if self.kind == "at":
            return (self.kind, self.steps)
        return ((self.kind, self.t) if self.kind == "step"
                else (self.kind, self.tau) if self.kind in ("p_abstain", "gate", "random", "call")
                else (self.kind, self.tau, self.t_max))

    def wants(self, t: int, logits: torch.Tensor, p_abstain: torch.Tensor, *,
              gate_score: torch.Tensor | None = None, draw: torch.Tensor | None = None,
              call_prob: torch.Tensor | None = None) -> torch.Tensor:
        """``[B]`` bool: which rows the rule fires at step ``t``, from that step's ``[B, V]``
        float32 logits and the batch's first-look ``p_abstain``; at step 0 the gate rule also
        reads ``gate_score`` (`FireGate` at the think step), the random rule ``draw`` (`draw`
        per row) and the call rule ``call_prob`` (`CallHead` at the decision token), and each
        refuses to decide without its number rather than fire on nothing."""
        B = logits.shape[0]
        if self.kind == "step":
            return torch.full((B,), t == self.t, dtype=torch.bool, device=logits.device)
        if self.kind == "rows":
            if len(self.rows) != B:
                raise ValueError(f"('rows', mask) names {len(self.rows)} rows and this batch has {B}")
            return torch.tensor(self.rows if t == 0 else [False] * B, dtype=torch.bool, device=logits.device)
        if self.kind == "at":
            if len(self.steps) != B:
                raise ValueError(f"('at', steps) names {len(self.steps)} rows and this batch has {B}")
            return torch.tensor([t in s for s in self.steps], dtype=torch.bool, device=logits.device)
        if self.kind == "call":
            if t != 0:
                return torch.zeros(B, dtype=torch.bool, device=logits.device)
            if call_prob is None:
                raise ValueError("the call rule decides at step 0 from the call head's probability, and none was given")
            return call_prob.to(logits.device) >= self.tau
        if self.kind in ("gate", "random"):
            if t != 0:
                return torch.zeros(B, dtype=torch.bool, device=logits.device)
            got = gate_score if self.kind == "gate" else draw
            if got is None:
                raise ValueError(f"the {self.kind} rule decides at step 0 from "
                                 f"{'the gate score' if self.kind == 'gate' else 'a per-question draw'}, "
                                 f"and none was given")
            got = got.to(logits.device)
            return got >= self.tau if self.kind == "gate" else got < self.tau
        if self.kind == "p_abstain":
            if t != 0:
                return torch.zeros(B, dtype=torch.bool, device=logits.device)
            return p_abstain >= self.tau
        if self.kind == "p_abstain_band":
            if t != 0:
                return torch.zeros(B, dtype=torch.bool, device=logits.device)
            return (p_abstain >= self.tau) & (p_abstain < self.hi)
        if t > self.t_max:
            return torch.zeros(B, dtype=torch.bool, device=logits.device)
        lp = logits.log_softmax(-1)
        return -(lp.exp() * lp).sum(-1) >= self.tau


# --------------------------------------------------------------------------------------
# The trainable assembly
# --------------------------------------------------------------------------------------

class ReaderModel(nn.Module):
    """Compressor, projector and a LoRA language model under one loss.

    In the ``lm`` encoder form the compressor *is* that language model under a second adapter, so
    one ``forward`` is two passes over it — the encoding pass over every fact in the batch, then
    the reading pass — and both are in the same graph and the same backward.

    ``forward(examples)`` returns the loss dict; ``generate(examples)`` decodes greedily over
    ``inputs_embeds`` with a manual KV-cache loop. The backbone is held but not registered
    (see `encoder.Backbone`). Construct with ``build`` from model ids, or pass modules already
    in hand, which is how the tests run without a network.
    """

    def __init__(self, cfg: ReaderConfig, lm: nn.Module, tokenizer, backbone: Backbone | None = None,
                 *, device: str | torch.device = "cpu") -> None:
        super().__init__()
        if cfg.needs_backbone and backbone is None:
            # Both forms need it, for different halves of `types.Encoded`: the `compressor` form
            # reads its token states for the latents, the `lm` form only its pooled vector for the
            # key. A reader whose encoder has no key cannot address a memory, so it is required
            # either way and the checkpoint records which backbone wrote the addresses. A hop head
            # needs it for a third reason: the space it emits into is the backbone's.
            raise ValueError("this configuration reads latents or emits queries and needs a backbone")
        self.cfg = cfg
        self.device = torch.device(device)
        self.tok = tokenizer
        self.backbone = backbone if cfg.needs_backbone else None
        if self.backbone is not None:
            cfg.pooling = self.backbone.pooling
        self.lm = lm.to(self.device)
        self.lora_merged = False
        # True only inside ``adapters_off``: the published base model, and no memory with it.
        self._base_only = False
        # The adapter ``adapter_only`` holds for the length of its block, else None. While one is
        # held, `_use_adapter` selects nothing: the reading pass's "read" would override it.
        self._held_adapter: str | None = None
        self.cpu_weights = "float32"
        d_lm = int(self._embed().weight.shape[1])
        self.d_lm = d_lm
        with torch.no_grad():
            emb_rms = float(self._embed().weight[::16].float().pow(2).mean().sqrt())
        # Every trainable tensor is drawn from a generator seeded here and only here, so two
        # builds with one seed agree whatever the global RNG was doing before them (the
        # `linear_probe` lesson, `docs/log/2026-09-12.md`).
        cuda = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        with torch.random.fork_rng(devices=cuda):
            torch.manual_seed(cfg.seed)
            self.compressor = None
            self.lm_compressor = None
            self.projector = None
            self.kv = None
            self.gist = None
            self.ced = None
            if cfg.needs_latents:
                if cfg.gist_injection:
                    # The stored unit is the language model's own key/value width, not a chosen
                    # d_lat. Overriding the field here rather than in __post_init__ because only a
                    # built model knows it; the checkpoint then records the value it really used.
                    self.gist = GistMemory(d_lm, cfg.K, *self._kv_shape(), max_entries=cfg.max_entries, emb_rms=emb_rms)
                    cfg.d_lat = self.gist.d_lat
                elif cfg.ced_injection:
                    # The same override for the same reason, and to the other extreme: one hidden
                    # state per slot, so d_lat is the model's width and knows nothing about how
                    # wide its keys are (`CEDMemory`).
                    self.ced = CEDMemory(d_lm, cfg.K, *self._kv_shape(), max_entries=cfg.max_entries,
                                         rank=cfg.ced_rank, emb_rms=emb_rms)
                    cfg.d_lat = self.ced.d_lat
                elif cfg.encoder_form == "compressor":
                    self.compressor = Compressor(d_in=self.backbone.dim, d_model=cfg.d_lat, K=cfg.K, n_layers=cfg.n_layers,
                                                 n_heads=cfg.n_heads, ffn_mult=cfg.ffn_mult, token_pos=cfg.token_pos,
                                                 slot_prior=cfg.slot_prior)
                else:
                    self.lm_compressor = LMCompressor(d_lm=d_lm, d_lat=cfg.d_lat, K=cfg.K, emb_rms=emb_rms)
                # A projector is built where something still passes through it: the memory as soft
                # tokens, the question as latents, or both. Pure `kv` or `gist` with a question in
                # tokens trains none of it, and an untrained tensor has no business in a checkpoint.
                if cfg.embed_injection or cfg.question_form == "latents":
                    self.projector = Projector(cfg.d_lat, d_lm, cfg.K, cfg.max_entries, emb_rms=emb_rms,
                                               question_latents=cfg.question_form == "latents",
                                               memory_soft=cfg.embed_injection)
                if cfg.kv_injection:
                    self.kv = KVMemory(cfg.d_lat, *self._kv_shape(), K=cfg.K, max_entries=cfg.max_entries,
                                       rank=cfg.kv_rank)
            self.lora_paths = apply_lora(self.lm, cfg.lora_r, cfg.lora_alpha, cfg.lora_dropout, cfg.lora_targets,
                                         enc_r=cfg.enc_r, enc_alpha=cfg.enc_lora_alpha)
            # Last, so that asking for a head does not shift the random draws of anything built
            # before it: one seed gives one LoRA and one compressor whether A12 is on or off, and
            # a `--hop-weight 0` run is the run it was.
            self.query_head = None
            if cfg.query_head:
                # As with `gist`'s d_lat: only a built model knows the width of the space the
                # keys live in, and the checkpoint then records the value it really used.
                cfg.d_key = int(self.backbone.dim)
                self.query_head = QueryHead(d_lm, cfg.d_key, emb_rms=emb_rms, fire_gate=cfg.fire_gate)
            # Row A31's call route, after everything else for the same reason: a reader without
            # it draws exactly what it always drew. The pair goes on every adapted layer.
            self.call_head = None
            if cfg.call_head:
                self.call_head = CallHead(d_lm, emb_rms=emb_rms)
                if cfg.call_r:
                    for module in self.lm.modules():
                        if isinstance(module, LoRALinear):
                            module.add_adapter(CALL, cfg.call_r, cfg.call_alpha)
        if self.query_head is not None:
            self.query_head.to(self.device)
        if self.call_head is not None:
            self.call_head.to(self.device)
            self.init_call_from_query()
        if self.projector is not None:
            self.projector.to(self.device)
        if self.gist is not None:
            self.gist.to(self.device)
        if self.ced is not None:
            self.ced.to(self.device)
        if cfg.prefix_injection:
            self._allow_prefix_through_recompute()
        if self.kv is not None:
            self.kv.to(self.device)
        if self.compressor is not None:
            self.compressor.to(self.device)
        if self.lm_compressor is not None:
            self.lm_compressor.to(self.device)
        self.bos_id = self._bos_id()
        self.eos_id = int(self.tok.eos_token_id)
        self._const: dict[str, list[int]] = {}
        # What this architecture trains, read once, here, while nothing has been frozen yet.
        # `trainable_named` answers from this and not from ``requires_grad``, because ``--hop-only``
        # freezes all but the query head for a run and the checkpoint that run writes still has to
        # fit the model it was built from (`load_trainable_state`).
        self._trainable_names = tuple(n for n, p in self.named_parameters() if p.requires_grad)

    # ---- construction -------------------------------------------------------------------

    @classmethod
    def build(cls, cfg: ReaderConfig, device: str | torch.device = "cpu", *, lm: nn.Module | None = None,
              tokenizer=None, backbone: Backbone | None = None, dtype: torch.dtype | None = None) -> "ReaderModel":
        device = torch.device(device)
        if lm is None:
            from transformers import AutoModelForCausalLM

            if dtype is None:
                dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
            lm = from_pretrained(AutoModelForCausalLM, cfg.lm, dtype)
        if tokenizer is None:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(cfg.lm)
        if cfg.needs_backbone and backbone is None:
            backbone = Backbone.from_pretrained(cfg.backbone, device=device, pooling=cfg.pooling, max_len=cfg.enc_max_len)
        return cls(cfg, lm, tokenizer, backbone, device=device)

    def _bos_id(self) -> int:
        """A model with no BOS (Qwen2.5) still needs something at position 0 to attend to; its
        documents were separated by ``<|endoftext|>`` in pretraining, so that is what it saw
        there."""
        if self.tok.bos_token_id is not None:
            return int(self.tok.bos_token_id)
        alt = self.tok.convert_tokens_to_ids("<|endoftext|>")
        if isinstance(alt, int) and alt >= 0 and alt != getattr(self.tok, "unk_token_id", None):
            return alt
        return int(self.tok.eos_token_id)

    def _body(self) -> nn.Module:
        return getattr(self.lm, self.lm.base_model_prefix)

    def _head(self) -> nn.Module:
        return self.lm.get_output_embeddings()

    def _embed(self) -> nn.Module:
        return self.lm.get_input_embeddings()

    def _autocast(self):
        if self.device.type == "cuda":
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return torch.autocast("cpu", enabled=False)

    def enable_grad_checkpointing(self) -> None:
        self.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.lm.config.use_cache = False

    # ---- the KV memory's three facts about the language model --------------------------------

    def _layers(self) -> nn.ModuleList:
        return self._body().layers

    def _kv_shape(self) -> tuple[int, int, int]:
        """``(n_layers, n_kv_heads, head_dim)``: how many key/value entries the prefix has to
        produce and how wide each is. Grouped-query attention makes ``n_kv_heads`` smaller than
        the model's attention heads, which is most of why this module is cheap."""
        c = self.lm.config
        n_heads = int(c.num_attention_heads)
        return (int(c.num_hidden_layers),
                int(getattr(c, "num_key_value_heads", None) or n_heads),
                int(getattr(c, "head_dim", None) or c.hidden_size // n_heads))

    def _allow_prefix_through_recompute(self) -> None:
        """Let the prefix survive gradient checkpointing, and refuse to run if it cannot.

        `transformers`' ``GradientCheckpointingLayer`` drops ``past_key_values`` for a
        checkpointed layer, because a *growing* cache would be written a second time when the
        backward replays the forward. `PrefixKV` is read-only, which is the case the library's
        own ``_can_checkpoint_with_cache`` opt-out exists for. Set on the instances, not the
        class, so no other model in the process is touched — and asserted, because a rename in
        a future `transformers` would otherwise silently drop the memory from every checkpointed
        layer and leave a run that trains on nothing but its question.
        """
        layers = list(self._layers())
        if not all(hasattr(layer, "_can_checkpoint_with_cache") for layer in layers):
            raise RuntimeError(
                f"{type(layers[0]).__name__} has no `_can_checkpoint_with_cache` flag; this `transformers` "
                f"({importlib.import_module('transformers').__version__}) would drop the KV memory's prefix "
                "from every gradient-checkpointed layer without saying so. Use --memory-injection embed, or "
                "port `PrefixKV` to whatever replaced that flag.")
        for layer in layers:
            layer._can_checkpoint_with_cache = True

    def _rope(self, position_ids: torch.Tensor, like: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``(cos, sin)`` from the language model's **own** rotary embedding at these positions,
        so the prefix keys are rotated exactly as the attention rotates the tokens'."""
        return self._body().rotary_emb(like, position_ids)

    def _apply_rope(self, keys: list[torch.Tensor], cos: torch.Tensor, sin: torch.Tensor) -> list[torch.Tensor]:
        """Every layer's prefix keys, rotated by the model's own ``apply_rotary_pos_emb``, taken
        from the module the language model is defined in rather than hard-coded, so an
        architecture with another convention (interleaved halves, partial rotation) is rotated
        its way and not Llama's. The function rotates a query and a key; only the key is wanted."""
        fn = getattr(importlib.import_module(type(self._body()).__module__), "apply_rotary_pos_emb", None)
        if fn is None:
            raise RuntimeError(f"{type(self._body()).__module__} has no apply_rotary_pos_emb; the KV prefix cannot "
                               "be placed at RoPE positions for this architecture")
        return [fn(k, k, cos, sin)[1] for k in keys]

    # ---- what trains, and what a checkpoint holds ------------------------------------------

    def trainable_named(self) -> list[tuple[str, nn.Parameter]]:
        """Every parameter this architecture trains, which is exactly what a checkpoint carries.

        Fixed at construction (``_trainable_names``) rather than re-read from ``requires_grad``:
        `freeze_except` takes most of them out of one run's optimiser, and a checkpoint that
        dropped them would no longer fit the model it was built from. Names that no longer
        exist are skipped, which is the merged model — `merge_lora` puts a plain ``nn.Linear``
        back and there is no adapter left to name (`trainable_state` refuses one anyway)."""
        own = dict(self.named_parameters())
        return [(n, own[n]) for n in self._trainable_names if n in own]

    def freeze_except(self, prefixes: tuple[str, ...], *, contains: tuple[str, ...] = ()) -> list[str]:
        """Stop the gradient on every trainable parameter whose name starts with none of
        ``prefixes`` (and contains none of ``contains``), and return the names still training.

        This is ``--hop-only``: the query head learns on top of a checkpoint whose reading is
        already measured, and the cheapest guarantee that nothing already measured moved is that
        its parameters had no gradient to move by. The frozen tensors stay in the checkpoint at
        the values they came in with. ``contains`` is for a pair that lives on every adapted layer
        (``".call_lora_"``, `scripts/train_call.py`), whose names share no prefix."""
        keep = []
        for name, p in self.trainable_named():
            train = name.startswith(tuple(prefixes)) or any(s in name for s in contains)
            p.requires_grad_(train)
            if train:
                keep.append(name)
        if not keep:
            raise ValueError(f"freezing everything but {prefixes} leaves nothing to train")
        return keep

    @staticmethod
    def _is_encoder_side(name: str) -> bool:
        """Everything on the writing side of the memory: the compressor of whichever form, the
        projector, and — in the ``lm`` form — the encoder adapter, which lives under ``lm.`` but
        is trained at the encoder's learning rate because it is the encoder.

        The query head is **not** on it: it reads the reading pass's own hidden state and writes
        an address, so it is neither the encoder nor the LoRA and gets its own group below. Nor
        is row A31's call head or its pair, which read the reading pass too."""
        if name.startswith(("query_head.", "call_head.")):
            return False
        return not name.startswith("lm.") or ".enc_lora_" in name

    @staticmethod
    def is_call_name(name: str) -> bool:
        """Whether a trainable tensor is row A31's call route: the head or its LoRA pair."""
        return name.startswith("call_head.") or ".call_lora_" in name

    @torch.no_grad()
    def init_call_from_query(self) -> None:
        """Start the decision token as a copy of the query head's ``<query>`` token, the only
        position the reader has ever been trained to *ask* from. Called at construction and again
        by `scripts/train_call.py` after the checkpoint's query token is loaded."""
        if self.call_head is None or self.query_head is None:
            raise ValueError("init_call_from_query needs both a call head and a query head")
        self.call_head.token.copy_(self.query_head.token.detach().to(self.call_head.token.dtype))

    def _encoder_trains(self) -> bool:
        """Whether anything on the writing side still has a gradient. When nothing does, the
        encoding pass is a constant and `encode_texts` runs it under ``no_grad``, which is most
        of what makes a ``--hop-only`` step cheaper than a training step."""
        return any(p.requires_grad for n, p in self.trainable_named() if self._is_encoder_side(n))

    def param_groups(self, lr_lora: float, lr_enc: float, weight_decay: float = 0.01,
                     lr_query: float | None = None) -> list[dict]:
        """Three groups at most, and only the ones with parameters in them. ``lr_query`` defaults
        to ``lr_enc``, the rate the other freshly initialised modules train at; the head is one."""
        named = [(n, p) for n, p in self.trainable_named() if p.requires_grad]
        lora = [p for n, p in named if not self._is_encoder_side(n) and not n.startswith(("query_head.", "call_head."))]
        enc = [p for n, p in named if self._is_encoder_side(n)]
        # The call head is a freshly initialised module like the query head, and trains with it.
        query = [p for n, p in named if n.startswith(("query_head.", "call_head."))]
        groups = []
        if lora:
            groups.append({"params": lora, "lr": lr_lora, "weight_decay": 0.0, "name": "lora"})
        if enc:
            groups.append({"params": enc, "lr": lr_enc, "weight_decay": weight_decay, "name": "enc"})
        if query:
            groups.append({"params": query, "lr": lr_enc if lr_query is None else lr_query,
                           "weight_decay": weight_decay, "name": "query"})
        if not groups:
            raise ValueError("no parameter of this model requires a gradient; there is nothing to optimise")
        return groups

    def trainable_counts(self) -> dict:
        named = self.trainable_named()
        out = {"lora": sum(p.numel() for n, p in named
                           if n.startswith("lm.") and ".enc_lora_" not in n and ".call_lora_" not in n),
               "enc_lora": sum(p.numel() for n, p in named if ".enc_lora_" in n),
               "compressor": sum(p.numel() for n, p in named if n.startswith("compressor.")),
               "lm_compressor": sum(p.numel() for n, p in named if n.startswith("lm_compressor.")),
               "projector": sum(p.numel() for n, p in named if n.startswith("projector.")),
               "kv_memory": sum(p.numel() for n, p in named if n.startswith("kv.")),
               "gist": sum(p.numel() for n, p in named if n.startswith("gist.")),
               "ced": sum(p.numel() for n, p in named if n.startswith("ced.")),
               "query_head": sum(p.numel() for n, p in named if n.startswith("query_head."))}
        if self.call_head is not None:
            # Only where there is one, so every checkpoint written before records what it did.
            out["call"] = sum(p.numel() for n, p in named if self.is_call_name(n))
        out["total"] = sum(out.values())
        out["checkpoint_bytes_estimate"] = 2 * out["total"]
        return out

    def trainable_state(self) -> dict[str, torch.Tensor]:
        if self.lora_merged:
            raise RuntimeError("LoRA has been merged into the base weights; there is no adapter left to save")
        return {n: p.detach() for n, p in self.trainable_named()}

    def load_trainable_state(self, state: dict[str, torch.Tensor], *,
                             allow_missing: tuple[str, ...] = ()) -> list[str]:
        """Copy a checkpoint's trainable tensors in, and return the names it did not carry.

        ``allow_missing`` names prefixes a checkpoint may legitimately lack: ``--hop-only`` starts
        a query head from a reader trained before one existed (``allow_missing=("query_head.",)``),
        and that head keeps its initialisation. ``"call"`` names row A31's whole call route --
        the head *and* its pair on every adapted layer, whose names share no prefix
        (`is_call_name`) -- which `scripts/train_call.py` starts from a checkpoint without one.
        Everything else is refused both ways — a missing tensor would be silently untrained and
        an unexpected one means the file is a different architecture."""
        own = dict(self.trainable_named())
        missing, extra = sorted(set(own) - set(state)), sorted(set(state) - set(own))
        fresh = [n for n in missing if allow_missing and (n.startswith(tuple(allow_missing))
                                                           or (CALL in allow_missing and self.is_call_name(n)))]
        missing = [n for n in missing if n not in set(fresh)]
        if missing or extra:
            raise ValueError(f"checkpoint does not fit this model: missing {missing[:4]} ({len(missing)}), "
                             f"unexpected {extra[:4]} ({len(extra)})")
        with torch.no_grad():
            for name, p in own.items():
                if name not in state:
                    continue
                if tuple(state[name].shape) != tuple(p.shape):
                    raise ValueError(f"{name}: checkpoint {tuple(state[name].shape)} against model {tuple(p.shape)}")
                p.copy_(state[name].to(p.device, p.dtype))
        return fresh

    def merge_lora(self, *, force: bool = False) -> int:
        n = merge_lora(self.lm, force=force)
        self.lora_merged = True
        return n

    @contextmanager
    def adapters_off(self):
        """The published base model, for the length of a ``with`` block, and no memory with it.

        Decision 20 (`docs/plan/endgame.md`, 2026-09-20): the 1.5B reader's conversation path
        cannot be a second copy of Qwen2.5-1.5B-Instruct, which does not fit the laptop's 6 GB
        beside it, so a chat turn is answered by *these* weights with the adapters switched off --
        one set of weights for all three routes. Two things are switched, and both matter:

        * every `LoRALinear` of both adapters contributes nothing, so the forward pass is the
          instruct model's as published (`set_adapters_disabled`). Nothing is merged and no weight
          is copied: the flag goes back in a ``finally``, so an exception inside the block leaves
          the reader exactly as it found it;
        * the **memory is inert**. `assemble` reads no entry while this is set, so no gist prefix
          and no soft token reaches the model and a turn's prompt is plain text through the base
          model's own chat template. A memory injected into a model that was never taught to read
          it is noise in its attention, and an instruct model asked to converse should be asked in
          the form it was tuned for.

        Yields the language model, which is what a caller that wants to ``generate`` needs
        (`bridge.TextBridge.from_reader`). A **merged** reader is refused, loudly: its base
        weights are base+read and switching the adapters off would not give the published model
        back (`set_adapters_disabled`).
        """
        was = set_adapters_disabled(self.lm, True)
        base_only, self._base_only = self._base_only, True
        try:
            yield self.lm
        finally:
            self._base_only = base_only
            for module, flag in zip((m for m in self.lm.modules() if isinstance(m, LoRALinear)), was):
                module.disabled = flag

    @contextmanager
    def adapter_gain(self, gain: float):
        """The active adapter turned **down** rather than off, for the length of a ``with`` block,
        with the memory left exactly where it is.

        Row A20, decision 30. `adapters_off` above switches two things, the adapter and the
        memory, because its question is "what would the published model say". This switches
        **one**, because its question is the different one: how much of the adapter does a reader
        need to read its memory, and how much of what the adapter costs in free generation
        (A15's GSM8K collapse) is paid before that point. So `_base_only` is untouched here and
        every entry is still assembled and still read; only the size of the delta changes.

        A gain of 0.0 is therefore *not* `adapters_off`: it is the published model **with the
        memory still in front of it**, which is a real arm and a useful one -- it is the floor
        that says how much of the reading is the adapter's rather than the base model's.
        """
        was = set_adapter_gain(self.lm, gain)
        try:
            yield self.lm
        finally:
            for module, previous in zip((m for m in self.lm.modules() if isinstance(m, LoRALinear)), was):
                module.gain = previous

    @contextmanager
    def adapter_only(self, name: str):
        """The published base under **one** named adapter, for the length of a ``with`` block,
        and no memory with it.

        Row A18's closed-book path, and the twin of `adapters_off` above: the same two switches,
        except that instead of every adapter contributing nothing, exactly one does.

        * every `LoRALinear` switches to ``name`` (`set_adapter`) and none of them is disabled,
          so the forward pass is base + that adapter and nothing else. The ``read`` and ``enc``
          pairs do not contribute: one adapter applies at a time, which is what makes "answered
          from the consolidated weights" a statement about this adapter alone;
        * the **memory is inert** (``_base_only``), exactly as it is under `adapters_off`:
          `assemble` reads no entry, so no gist prefix and no soft token can reach the model and
          the sequence is the question and nothing else. Closed book is therefore closed by
          construction -- there is no argument a caller could pass that would put an entry in
          front of the model -- and not by a caller remembering to hand over an empty list.

        * the adapter is **held** (``_held_adapter``): the decode's prefill selects ``read`` on
          every reader with more than one adapter (`_use_adapter`), and before 2026-09-23 that
          silently overrode this block, so on every lm-encoder reader row A18's "with the
          adapter" arm decoded under the read adapter. A held adapter makes that selection a
          no-op; outside this block nothing is held and the read adapter is used as before.

        Both switches are put back in a ``finally``, so an exception inside the block leaves the
        reader exactly as it found it.
        """
        was_disabled = set_adapters_disabled(self.lm, False)
        previous = set_adapter(self.lm, name)
        base_only, self._base_only = self._base_only, True
        held, self._held_adapter = self._held_adapter, name
        try:
            yield self.lm
        finally:
            self._held_adapter = held
            self._base_only = base_only
            set_adapter(self.lm, previous)
            for module, flag in zip((m for m in self.lm.modules() if isinstance(m, LoRALinear)), was_disabled):
                module.disabled = flag

    def quantize_weights(self, mode: str = "float16") -> int:
        """Smaller frozen base weights, everything else float32, for CPU inference only
        (`quantize_dynamic_bases`). Returns how many layers were converted. Not reversible, and
        not a thing to do to a model that is going to train: the bases hold no gradient anyway,
        but a converted layer has no float32 weight left for `merged_base` or for a checkpoint.
        """
        if self.device.type != "cpu":
            raise RuntimeError(f"this is a CPU inference path and this model is on {self.device}")
        if self.training:
            raise RuntimeError("quantize_weights is for inference; call .eval() first")
        n = quantize_dynamic_bases(self.lm, mode)
        # Last, because what is left in half precision after the bases are gone is the embedding
        # table, and converting it is what drops the last reference to the memory-mapped weight
        # file: 694 MB of resident pages at SmolLM2-360M, returned here and not before.
        float32_in_place(self.lm)
        release_freed_arenas()
        self.cpu_weights = mode
        return n

    # ---- text to pieces --------------------------------------------------------------------

    def _ids(self, texts: list[str]) -> list[list[int]]:
        if not texts:
            return []
        return [list(x) for x in self.tok(texts, add_special_tokens=False)["input_ids"]]

    def _c(self, text: str) -> list[int]:
        if text not in self._const:
            self._const[text] = self._ids([text])[0]
        return self._const[text]

    def encode_texts(self, texts: list[str]) -> torch.Tensor:
        """``[N, K, d_lat]`` for N sentences, by whichever encoder form this reader was built
        with, with grad where the caller has it. Outside training the latents take the float16
        round trip a stored memory takes, so a reader-only evaluation reads what the deployed
        reader will.

        When nothing on the writing side has a gradient — ``--hop-only``, where the head is all
        that trains — the pass runs under ``no_grad``: the latents are then a constant, and a
        constant's activations have no business being kept for a backward."""
        if self.training and not self._encoder_trains():
            with torch.no_grad():
                latents = self._encode_lm(texts) if self.cfg.encoder_form == "lm" else self._encode_compressor(texts)
            return latents
        latents = self._encode_lm(texts) if self.cfg.encoder_form == "lm" else self._encode_compressor(texts)
        return latents if self.training else latents.half().float()

    def _encode_compressor(self, texts: list[str]) -> torch.Tensor:
        """The frozen backbone under no_grad, the compressor with grad."""
        states, mask, _ = self.backbone(texts)
        return self.compressor(states.to(self.device), mask.to(self.device))

    def _encode_lm(self, texts: list[str]) -> torch.Tensor:
        """The ICAE pass: ``[BOS] <sentence> <K memory tokens>`` through this reader's own
        language model under the **encoder** adapter, then one of three things at the K memory
        positions: the bottleneck over the last hidden state (``memory_injection`` anything but
        ``gist`` or ``ced``), that model's own per-layer key and value states (``gist``), or its
        hidden state at the middle layer (``ced``, `CEDMemory.mid`).

        Sentences are **left**-padded so the memory tokens are the last K positions of every row
        and the real content is contiguous at the right; the padding is masked and the position
        ids are counted from the mask, so a sentence's latents do not depend on what it was
        batched with (pinned for both forms in `tests/test_mind_reader.py`). The adapter is
        switched on the whole model and restored afterwards, so the reading pass that follows in
        the same ``assemble`` is unaffected whichever way this returns.
        """
        holder = self.gist if self.gist is not None else (self.ced if self.ced is not None else self.lm_compressor)
        K = self.cfg.K
        rows = self._ids_truncated(list(texts), self.cfg.enc_max_len)
        B, longest = len(rows), max(len(r) for r in rows)
        width = 1 + longest                      # BOS and the sentence, before the memory tokens
        ids = torch.full((B, width), self.eos_id, dtype=torch.long, device=self.device)
        mask = torch.zeros(B, width + K, dtype=torch.bool, device=self.device)
        for i, row in enumerate(rows):
            ids[i, width - 1 - len(row):] = torch.tensor([self.bos_id] + row, dtype=torch.long, device=self.device)
            mask[i, width - 1 - len(row):] = True
        table = self._embed()(ids)
        embeds = torch.cat([table, holder.tokens.to(table.dtype).expand(B, K, holder.d_lm)], 1)
        pos = (mask.cumsum(-1) - 1).clamp(min=0)
        gist, ced = self.gist is not None, self.ced is not None
        previous = set_adapter(self.lm, "enc")
        try:
            out = self._body()(inputs_embeds=embeds, attention_mask=mask.long(), position_ids=pos,
                               use_cache=False, output_hidden_states=gist or ced)
            # Under the encoder adapter still, because k_proj and v_proj are adapted layers too.
            latents = (self._gist_kv(out.hidden_states, K) if gist else
                       out.hidden_states[self.ced.mid][:, -K:].float() if ced else None)
        finally:
            set_adapter(self.lm, previous)
        self._hold_adapter_through_recompute(out.last_hidden_state, "enc")
        if gist or ced:
            # The loss reaches the encoder through a layer *boundary*, not through the final
            # hidden state, so the hook above is not on the backward path here. Registering on
            # each boundary as well covers every order autograd can take them in, and
            # `set_adapter` is idempotent, so the extra hooks cost one attribute write each.
            for h in out.hidden_states:
                self._hold_adapter_through_recompute(h, "enc")
            return latents
        # float32 into the bottleneck, as the compressor form's token states already are: its
        # LayerNorm keeps float32 weights and autocast casts the Linear back down by itself.
        return holder(out.last_hidden_state[:, -K:].float())

    def _gist_kv(self, hidden_states: tuple, K: int) -> torch.Tensor:
        """``[N, K, n_layers * 2 * d_kv]``: every layer's key and value states at the K memory
        positions, laid out ``[k_0, v_0, k_1, v_1, …]``.

        They are taken **before** the rotary embedding — everything the attention does to a key
        except rotate it is done here — so a stored entry carries no position and `_prefix`
        rotates it at the position it is recalled into. They are also recomputed from
        ``hidden_states``, the layer boundaries the model returns, rather than caught out of a
        cache inside the attention: a tensor that leaves a gradient-checkpointed segment by a
        side channel has no safe backward, and a layer boundary is a proper output.

        **QK-norm.** For Llama, SmolLM2 and Qwen2.5 a key is ``k_proj(input_layernorm(h_l))`` and
        nothing else. Newer families — `qwen3`, `qwen3_moe`, `qwen3_next`, `gemma3`, `olmo2` —
        put an RMS norm over each key head between the projection and the rotation
        (``self.k_norm``, `transformers/models/qwen3/modeling_qwen3.py`), and a prefix stored
        without it is on a different scale from every real key the reading pass computes, at
        every layer, while the queries it is compared against are normed by the model itself.
        So the norm is applied here when the attention has one, per head over ``head_dim``,
        exactly as the attention applies it. A family without ``k_norm`` takes the identical path
        it always did, which is what keeps every checkpoint written before this unchanged; both
        halves of that are pinned in `tests/test_mind_reader.py`.

        Found on 2026-09-21, after row A16's Qwen3-1.7B pilot was recorded as losing to
        Qwen2.5-1.5B on the key-value *shape*: the candidate was the first QK-norm model this
        readout had ever been given, its step-1 loss was above the uniform prior, and the
        comparison cannot be read until it is re-run. The value half needs no norm in any of
        these families.

        A consequence worth knowing: layer ``l``'s key and value come from the *input* to layer
        ``l``, so the **last** layer's own attention output and MLP never reach the loss in this
        mode, and its encoder-side adapters on ``q_proj``, ``o_proj`` and the MLP get no gradient
        (2.7% of the encoder adapter at SmolLM2-360M; pinned in `tests/test_mind_reader.py`).
        """
        parts = []
        for layer, h in zip(self._layers(), hidden_states):
            attn = layer.self_attn
            x = layer.input_layernorm(h[:, -K:])
            parts.append(_qk_normed(attn.k_proj(x), getattr(attn, "k_norm", None), attn))
            parts.append(attn.v_proj(x))
        return torch.cat(parts, -1).float()

    def _ids_truncated(self, texts: list[str], max_len: int) -> list[list[int]]:
        """Token ids with room kept for the BOS the encoding pass puts in front of them."""
        out = self._ids(texts)
        cap = max(1, int(max_len) - 1)
        return [row[:cap] if len(row) > cap else (row or [self.eos_id]) for row in out]

    # ---- which adapter is live -------------------------------------------------------------

    def _use_adapter(self, name: str) -> None:
        """Select an adapter where this model has more than one; a no-op where it has one, and
        a no-op while `adapter_only` holds one (the block chose the adapter, not this pass)."""
        if self._held_adapter is not None:
            return
        if self.cfg.enc_r or self.cfg.call_r:
            set_adapter(self.lm, name)

    def _hold_adapter_through_recompute(self, out: torch.Tensor, name: str) -> None:
        """Re-select ``name`` when this segment's backward begins.

        Gradient checkpointing re-runs a segment's *forward* during the backward pass, and that
        re-run reads ``LoRALinear.active`` at the moment it happens — by which time the other
        pass has long since switched it. A hook on the segment's output runs just before that
        segment's backward, which is the one place where "the encoding pass is about to be
        recomputed" is known. Both passes set their own adapter on the way in and on the way
        back, so neither has to restore anything for the other. Registered whether or not
        checkpointing is on: it costs one attribute write per adapted layer and it does not
        depend on a `transformers` internal staying where it is.
        """
        if (self.cfg.enc_r or self.cfg.call_r) and out.requires_grad:
            def hook(grad, name=name):  # noqa: ARG001  the gradient is not modified
                set_adapter(self.lm, name)

            out.register_hook(hook)

    # ---- the sequence ----------------------------------------------------------------------

    def assemble(self, examples: list[Example], *, with_targets: bool = True, pad_side: str = "right") -> Assembled:
        cfg = self.cfg
        texts: dict[str, int] = {}          # sentence -> row of the latent table
        given: list[torch.Tensor] = []      # latents that arrived already encoded
        tok_texts: list[str] = []           # every string to tokenise, once, in one call
        plans: list[list[tuple]] = []
        # One (latent reference, recency rank) per recalled entry, per example, for the KV prefix.
        # It is filled from the same `latent_ref` the soft tokens use, so one encode feeds both
        # injections and a floor that swaps `Example.entries` swaps what the prefix reads too.
        kv_plans: list[list[tuple]] = []

        def want(text: str) -> tuple:
            tok_texts.append(text)
            return ("tok", len(tok_texts) - 1)

        def latent_ref(entry) -> tuple:
            if isinstance(entry, str):
                return ("text", texts.setdefault(entry, len(texts)))
            z = entry.detach().float() if torch.is_tensor(entry) else torch.as_tensor(np.asarray(entry, dtype=np.float32))
            if tuple(z.shape) != (cfg.K, cfg.d_lat):
                raise ValueError(f"a memory entry must be [{cfg.K}, {cfg.d_lat}] latents, got {tuple(z.shape)}")
            given.append(z)
            return ("given", len(given) - 1)

        for ex in examples:
            if ex.task not in ("qa", "ae", "hop"):
                raise ValueError(f"unknown task {ex.task!r}")
            if ex.task == "hop" and self.query_head is None:
                raise ValueError("a 'hop' example ends at a <query> position and this reader has no query head; "
                                 "build it with ReaderConfig(query_head=True)")
            if self._base_only and ex.task != "qa":
                raise ValueError(f"under adapters_off() this is the published base model with no memory in front of "
                                 f"it, and a {ex.task!r} example has nothing to read there")
            if ex.hop_after is not None:
                if ex.task != "hop":
                    raise ValueError(f"hop_after moves a hop's <query> position, and this is a {ex.task!r} example")
                if ex.hop_after < 0:
                    raise ValueError(f"hop_after is None or a count of answer tokens, not {ex.hop_after}")
                if ex.hop_after > 0 and ex.target is None:
                    raise ValueError("hop_after > 0 takes its tokens from the target, and this example has none")
            # ``adapters_off`` takes the memory with it: no entry is read, so no gist prefix and
            # no soft token is assembled and the sequence is the plain text the base model was
            # tuned on (`adapters_off`).
            entries = ([] if cfg.memory_form == "none" or self._base_only
                       else list(ex.entries)[-cfg.max_entries:])
            if ex.task == "ae" and len(entries) != 1:
                raise ValueError("an autoencoding example reads exactly one entry")
            plan: list[tuple] = [("ids", [self.bos_id])]
            kv_plan: list[tuple] = []
            if cfg.memory_form == "latents":
                for j, entry in enumerate(entries):
                    ref, rank = latent_ref(entry), len(entries) - 1 - j
                    if cfg.embed_injection:
                        plan.append(("soft", ref, rank))
                        plan.append(("sep",))
                    if cfg.prefix_injection:
                        kv_plan.append((ref, rank))
            elif cfg.memory_form == "text":
                if any(not isinstance(e, str) for e in entries):
                    raise TypeError("the text arm reads sentences, not latents")
                # Nothing recalled: no header either, so "no memory" is the same prompt in every
                # arm. `floor_none` compares the arms at exactly this sequence, and a bare
                # "Memory:" with nothing under it is a fourth prompt shape nothing was trained on.
                if entries:
                    plan.append(("ids", self._c("Memory:\n")))
                    for entry in entries:
                        plan.append(want(f"- {entry.strip()}\n") + (cfg.max_fact_tokens,))
            if ex.task == "ae":
                plan.append(("ids", self._c("\nRepeat:")))
            elif cfg.question_form == "latents":
                plan.append(("qsoft", latent_ref(ex.question.strip())))
                plan.append(("sep",))
                plan.append(("ids", self._c("\nAnswer:")))
            else:
                plan.append(("ids", self._c("\nQuestion:")))
                plan.append(want(" " + ex.question.strip()) + (cfg.max_question_tokens,))
                # A hop ends at the <query> vector instead of the answer cue: the sequence is the
                # entries and the question, and what comes out of the last position is an address
                # and not a word (`QueryHead`).
                if ex.task != "hop":
                    plan.append(("ids", self._c("\nAnswer:")))
                elif ex.hop_after is not None:
                    # Row A31's pre-pilot: the same head read where a think step fired during the
                    # answer would read it -- after the cue, then after the first ``hop_after``
                    # tokens of the answer, teacher-forced. They are prompt and not target (no
                    # label), so ``n_target`` stays 0 and the query position stays ``n_prompt - 1``.
                    plan.append(("ids", self._c("\nAnswer:")))
                    if ex.hop_after:
                        plan.append(want(" " + ex.target.strip()) + (min(ex.hop_after, cfg.max_target_tokens),))
                    plan.append(("query",))
                else:
                    plan.append(("query",))
            if with_targets and ex.task != "hop":
                if ex.target is None:
                    raise ValueError("with_targets=True needs a target on every example")
                plan.append(("target",) + want(" " + ex.target.strip())[1:]
                            + (cfg.max_ae_tokens if ex.task == "ae" else cfg.max_target_tokens,))
            plans.append(plan)
            kv_plans.append(kv_plan)

        latents = soft = None
        if texts or given:
            parts = []
            if texts:
                parts.append(self.encode_texts(list(texts)))
            if given:
                parts.append(torch.stack(given).to(self.device))
            latents = torch.cat(parts, 0)
            if self.projector is not None:
                soft = self.projector(latents)
        n_text = len(texts)
        tokenised = self._ids(tok_texts)

        def row_of(ref: tuple) -> int:
            src, idx = ref
            return idx if src == "text" else n_text + idx

        flat: list[int] = []
        resolved: list[list[tuple]] = []
        n_prompt, n_target, label_rows = [], [], []
        for plan in plans:
            row, labels = [], []
            for piece in plan:
                kind = piece[0]
                if kind in ("ids", "tok", "target"):
                    ids = piece[1] if kind == "ids" else tokenised[piece[1]][:piece[2]]
                    if kind == "target":
                        ids = ids + [self.eos_id]
                    row.append(("t", len(flat), len(flat) + len(ids)))
                    flat.extend(ids)
                    labels.extend(ids if kind == "target" else [-100] * len(ids))
                elif kind in ("soft", "qsoft"):
                    row.append((kind, row_of(piece[1]), piece[2] if kind == "soft" else 0))
                    labels.extend([-100] * cfg.K)
                elif kind == "query":
                    row.append(("query",))
                    labels.append(-100)
                else:
                    row.append(("sep",))
                    labels.append(-100)
            resolved.append(row)
            label_rows.append(labels)
            n_target.append(sum(1 for x in labels if x != -100))
            n_prompt.append(len(labels) - n_target[-1])

        table = self._embed()(torch.tensor(flat, dtype=torch.long, device=self.device))
        dtype = table.dtype
        seqs = []
        for row in resolved:
            segs = []
            for piece in row:
                if piece[0] == "t":
                    segs.append(table[piece[1]:piece[2]])
                elif piece[0] == "soft":
                    segs.append((soft[piece[1]] + self.projector.order_emb[piece[2]]).to(dtype))
                elif piece[0] == "qsoft":
                    segs.append((soft[piece[1]] + self.projector.type_q).to(dtype))
                elif piece[0] == "query":
                    segs.append(self.query_head.token.to(dtype)[None])
                else:
                    segs.append(self.projector.sep.to(dtype)[None])
            seqs.append(torch.cat(segs, 0))

        B, T = len(seqs), max(s.shape[0] for s in seqs)
        embeds = torch.zeros(B, T, self.d_lm, dtype=dtype, device=self.device)
        mask = torch.zeros(B, T, dtype=torch.bool, device=self.device)
        labels = torch.full((B, T), -100, dtype=torch.long, device=self.device)
        for i, (s, lab) in enumerate(zip(seqs, label_rows)):
            n = s.shape[0]
            sl = slice(0, n) if pad_side == "right" else slice(T - n, T)
            embeds[i, sl] = s
            mask[i, sl] = True
            labels[i, sl] = torch.tensor(lab, dtype=torch.long, device=self.device)

        kv_latents = kv_mask = n_kv = None
        widest = max((len(p) for p in kv_plans), default=0)
        if widest:
            # Left-padded, so a row's entries are contiguous and the newest of them sits against
            # the first token: no padding ever falls between two slots of the same entry, and a
            # row with fewer entries starts further right rather than leaving holes.
            P = widest * cfg.K
            # The clock, in whichever space the prefix lives: a learned recency vector in `kv` and
            # in `ced`, a learned recency bias on the stored values in `gist`. All are indexed by
            # rank and all are `[max_entries, d_lat]`.
            order = (self.kv.order_emb if self.kv is not None else
                     self.ced.order_emb if self.ced is not None else self.gist.order_vector())
            kv_latents = torch.zeros(B, P, cfg.d_lat, dtype=latents.dtype, device=self.device)
            kv_mask = torch.zeros(B, P, dtype=torch.bool, device=self.device)
            n_kv = [len(p) * cfg.K for p in kv_plans]
            for i, kv_plan in enumerate(kv_plans):
                start = P - n_kv[i]
                for j, (ref, rank) in enumerate(kv_plan):
                    at = start + j * cfg.K
                    kv_latents[i, at:at + cfg.K] = latents[row_of(ref)] + order[rank]
                kv_mask[i, start:] = True
        return Assembled(embeds, mask, labels, n_prompt, n_target, kv_latents, kv_mask, n_kv)

    # ---- the memory as a prefix ---------------------------------------------------------------

    def _split_gist(self, latents: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """``[B, P, n_layers * 2 * d_kv]`` back into the per-layer key and value entries it was
        written as (`GistMemory`). No projection: this is a view of what was stored."""
        g = self.gist
        B, P, _ = latents.shape
        z = latents.view(B, P, g.n_layers, 2, g.n_kv_heads, g.head_dim).permute(2, 3, 0, 4, 1, 5)
        return list(z[:, 0]), list(z[:, 1])

    def _ced_kv(self, latents: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """``[B, P, d_model]`` stored hidden states to the per-layer key and value entries
        `_split_gist` returns for the same prefix — ``[B, n_kv_heads, P, head_dim]``, one pair per
        layer — through `CEDMemory`'s trained low-rank projections (row A23).

        **Why the QK norm is applied here, after the projection, and not before it.** On the
        families that have one (`qwen3`, `qwen3_moe`, `qwen3_next`, `gemma3`, `olmo2`) a real key
        is ``k_norm(k_proj(input_layernorm(h)))``, per head, and then rotated. `_gist_kv` stores
        the normed form because that is what the attention would have compared against its
        queries; if a key that this mode *projects* were left un-normed, the two modes would mean
        different things by "a key" — `gist`'s prefix would sit at the model's own key scale and
        `ced`'s at whatever its projection drifted to, at every layer, while the queries both are
        compared against are normed by the model itself. That is the defect that cost row A16 a
        Qwen3 run on 2026-09-21 (`docs/research/06-iterative-refinement-and-beyond-gpu.md`
        Part C), reintroduced by a different route.

        Before the projection is not an alternative: ``k_norm`` is an RMS norm over ``head_dim``
        and the thing arriving here is a ``d_model`` hidden state, which is not a key and has no
        heads. The projection stands in for ``k_proj`` — it emits the *pre*-norm key — so the norm
        goes exactly where the attention puts it, between the projection and the rotation, and
        `_prefix` rotates afterwards. A family without ``k_norm`` takes the identity path, so
        nothing changes for Llama, SmolLM2 or Qwen2.5.

        The values take no norm, in this mode or in `gist`, because no family in this readout
        norms them.

        A consequence worth knowing, the analogue of `_gist_kv`'s: what is stored is the input to
        layer ``mid``, so the encoder pass's **upper half** never reaches the loss and its
        encoder-side adapters there get no gradient. That half of the encoding pass is also
        compute this mode does not need; stopping the pass at ``mid`` would halve it and is not
        done here (one more `transformers` internal to depend on for a pilot's worth of seconds).
        """
        c = self.ced
        keys, values = c(latents)
        out_k, out_v = [], []
        for layer, k, v in zip(self._layers(), keys, values):
            attn = layer.self_attn
            k = _qk_normed(k, getattr(attn, "k_norm", None), attn)
            B, P, _ = k.shape
            out_k.append(k.view(B, P, c.n_kv_heads, c.head_dim).transpose(1, 2))
            out_v.append(v.view(B, P, c.n_kv_heads, c.head_dim).transpose(1, 2))
        return out_k, out_v

    def _prefix_kv(self, latents: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """The prefix's per-layer keys and values, before the rotation, by whichever of the three
        prefix modes this reader was built with: projected from a chosen latent (`KVMemory`),
        read back out of what was stored (`_split_gist`), or projected from one stored hidden
        state per slot (`_ced_kv`)."""
        if self.kv is not None:
            return self.kv(latents)
        if self.ced is not None:
            return self._ced_kv(latents)
        return self._split_gist(latents)

    def _prefix(self, asm: Assembled, *, growing: bool = False) -> tuple:
        """``(past_key_values, attention_mask, position_ids)`` for one assembled batch.

        With no KV memory this is what this file passed before one existed — no cache, the token
        mask, no position ids — so the ``embed`` path is unchanged to the bit. With one, the
        prefix takes RoPE positions ``0 … mK-1`` of each row and the tokens follow, both counted
        from the **joined** mask, so a row's positions do not depend on how many entries the rows
        beside it had or on which side the tokens were padded.

        ``growing=False`` returns the read-only `PrefixKV` a loss pass wants (see that class on
        gradient checkpointing); ``growing=True`` a real ``DynamicCache`` pre-filled with the same
        entries, which is what the decode loop appends to, step by step, as it always has.
        """
        if asm.kv_latents is None:
            return None, asm.mask.long(), None
        full = torch.cat([asm.kv_mask, asm.mask], 1)
        pos = (full.long().cumsum(-1) - 1).clamp(min=0)
        P = asm.kv_mask.shape[1]
        keys, values = self._prefix_kv(asm.kv_latents)
        cos, sin = self._rope(pos[:, :P], asm.embeds)
        keys = self._apply_rope(keys, cos, sin)
        if not growing:
            return PrefixKV(keys, values), full.long(), pos[:, P:]
        from transformers.cache_utils import DynamicCache

        past = DynamicCache(config=self.lm.config)
        for layer, (k, v) in enumerate(zip(keys, values)):
            past.update(k.detach(), v.detach(), layer)
        return past, full.long(), pos[:, P:]

    # ---- loss ------------------------------------------------------------------------------

    def forward(self, examples: list[Example]) -> dict:
        """Teacher-forced loss on the target tokens only. The head runs on the target positions
        and nowhere else: at a 49k vocabulary the full logits tensor is the largest thing in
        the step, and it killed this VPS once (`scripts/run_decoder_probe.py`, ``CHUNK``).

        The loss is a mean over **examples** of each example's mean token loss, so a 40-token
        autoencoding target does not outvote a two-token answer ten to one.
        """
        with self._autocast():
            asm = self.assemble(examples)     # the encoding pass runs in here, under its own adapter
            self._use_adapter("read")
            past, attn, pos = self._prefix(asm)
            hidden = self._body()(inputs_embeds=asm.embeds, attention_mask=attn, position_ids=pos,
                                  past_key_values=past, use_cache=False).last_hidden_state
            self._hold_adapter_through_recompute(hidden, "read")
            sel = asm.labels[:, 1:] != -100
            logits = self._head()(hidden[:, :-1][sel])
        logits = logits.float()
        target = asm.labels[:, 1:][sel]
        nll = F.cross_entropy(logits, target, reduction="none")
        row = sel.nonzero()[:, 0]
        B = len(examples)
        count = torch.zeros(B, device=nll.device).index_add_(0, row, torch.ones_like(nll)).clamp(min=1.0)
        per_ex = torch.zeros(B, device=nll.device).index_add_(0, row, nll) / count
        hit = (logits.argmax(-1) == target).float()
        acc = torch.zeros(B, device=nll.device).index_add_(0, row, hit.detach()) / count
        weight = torch.tensor([self.cfg.ae_weight if ex.task == "ae" else 1.0 for ex in examples], device=nll.device)
        loss = (per_ex * weight).sum() / weight.sum()

        def part(keep) -> float | None:
            idx = [i for i, ex in enumerate(examples) if keep(ex)]
            return float(per_ex.detach()[idx].mean()) if idx else None

        return {"loss": loss, "per_example_nll": per_ex.detach(), "per_example_acc": acc,
                "per_example_exact": (acc >= 1.0).float(), "n_tokens": int(sel.sum()),
                "qa": part(lambda ex: ex.task == "qa" and not ex.idk),
                "idk": part(lambda ex: ex.task == "qa" and ex.idk),
                "ae": part(lambda ex: ex.task == "ae")}

    # ---- the hop: an address out of the reader's own state ---------------------------------

    def query_hidden(self, examples: list[Example]) -> torch.Tensor:
        """``[B, d_lm]`` float32: the hidden state at each example's ``<query>`` position.

        Every example is read as a ``hop`` — the recalled entries, the question, and the learned
        query embedding last, or behind the answer cue and the first answer tokens when
        ``hop_after`` says so — whatever task it says it is, so a caller with ordinary ``qa``
        examples in hand does not have to rebuild them. The prompt is **right**-padded, so the
        query position is ``n_prompt - 1`` of its row and the padding that follows is outside
        the attention mask; a row therefore emits the same vector alone or batched.
        """
        if self.query_head is None:
            raise ValueError("this reader has no query head; build it with ReaderConfig(query_head=True)")
        rows = [ex if ex.task == "hop" else Example("hop", list(ex.entries), ex.question, ex.target, hop_after=ex.hop_after)
                for ex in examples]
        with self._autocast():
            asm = self.assemble(rows, with_targets=False)
            self._use_adapter("read")
            past, attn, pos = self._prefix(asm)
            hidden = self._body()(inputs_embeds=asm.embeds, attention_mask=attn, position_ids=pos,
                                  past_key_values=past, use_cache=False).last_hidden_state
            self._hold_adapter_through_recompute(hidden, "read")
        at = torch.tensor([n - 1 for n in asm.n_prompt], dtype=torch.long, device=hidden.device)
        return hidden[torch.arange(len(rows), device=hidden.device), at].float()

    def query_vectors(self, examples: list[Example]) -> torch.Tensor:
        """``[B, d_key]`` unit vectors in the frozen backbone's key space, with grad where the
        caller has it. This is what a second recall is keyed by; no token is decoded to get it."""
        return self.query_head(self.query_hidden(examples))

    @torch.no_grad()
    def fact_keys(self, texts: list[str]) -> torch.Tensor:
        """``[N, d_key]`` unit key vectors, from the **frozen backbone** and nothing else.

        These are the addresses `memory.LatentMemory` actually stores (`encoder.Backbone`'s third
        return, the pooled unit vector), so the head is trained toward the vectors a real recall
        will compare against and not toward a second space that would have to be aligned. Repeats
        cost one pass: a micro-batch's facts overlap heavily and the backbone is run once per
        distinct sentence.
        """
        if self.backbone is None:
            raise ValueError("keys come from the frozen sentence encoder and this reader has none")
        uniq = list(dict.fromkeys(str(t) for t in texts))
        keys: dict[str, torch.Tensor] = {}
        for s in range(0, len(uniq), 64):
            chunk = uniq[s:s + 64]
            keys.update(zip(chunk, self.backbone(chunk)[2].float().to(self.device)))
        return torch.stack([keys[str(t)] for t in texts])

    def hop_loss(self, examples: list[Example], targets: list[str], *,
                 extra_negatives: tuple[str, ...] = ()) -> dict:
        """InfoNCE between the emitted queries and the keys of this micro-batch's facts.

        ``examples`` are the state after a first recall that found the bridge: the bridge fact
        and the task's distractors, **without** the answer fact. ``targets[i]`` is the answer
        fact, whose key is row ``i``'s positive. The negatives are every other distinct fact
        sentence in the micro-batch — including each row's own entries, so the bridge the reader
        has just read is a negative and must score **below** the fact it is missing. That is the
        whole difficulty: the question's own key already scores the bridge highest, which is what
        the single recall does today and what this has to beat (A12's second clause).

        The keys are the frozen backbone's, so nothing on this side of the loss trains but the
        head and the ``<query>`` embedding; `treehop` does the same with a store's negatives.
        Returns the loss with its gradient and a handful of detached diagnostics.
        """
        if len(examples) != len(targets):
            raise ValueError(f"{len(examples)} hop examples against {len(targets)} targets")
        if not examples:
            raise ValueError("hop_loss needs at least one example")
        own = [[e for e in ex.entries if isinstance(e, str)] for ex in examples]
        texts = list(dict.fromkeys(list(targets) + [t for row in own for t in row] + list(extra_negatives)))
        at = {t: i for i, t in enumerate(texts)}
        keys = self.fact_keys(texts)                                   # [C, d_key], frozen
        q = self.query_vectors(examples)                               # [B, d_key], trained
        pos = torch.tensor([at[t] for t in targets], dtype=torch.long, device=q.device)
        logits = (q @ keys.t()) / self.cfg.hop_temperature
        loss = F.cross_entropy(logits, pos)
        with torch.no_grad():
            sims = q @ keys.t()
            pos_sim = sims.gather(1, pos[:, None])[:, 0]
            rank = (sims > pos_sim[:, None]).sum(-1)                   # 0 when the answer fact is nearest
            beats = []
            for i, row in enumerate(own):
                idx = [at[t] for t in row if t != targets[i]]
                beats.append(1.0 if not idx else float(pos_sim[i] > sims[i, idx].max()))
            other = sims.scatter(1, pos[:, None], -float("inf"))
            return {"loss": loss, "acc": float((rank == 0).float().mean()),
                    "recall_at_3": float((rank < 3).float().mean()), "mean_rank": float(rank.float().mean()),
                    "pos_sim": float(pos_sim.mean()), "hardest_neg_sim": float(other.max(-1).values.mean()),
                    "beats_its_own_entries": float(np.mean(beats)) if beats else None,
                    "n_candidates": len(texts), "n": len(examples)}

    # ---- generation ------------------------------------------------------------------------

    def abstain_ids(self) -> list[int]:
        """The abstention target's tokens, written the way `assemble` writes any target: a
        leading space, no special tokens. Resolved once and kept with the other constants.

        Only the **first** of them is ever read (`generate_scored`). ``" I don't know"`` is
        several tokens under every tokenizer this project has used — SmolLM2 starts it with
        ``" I"`` — so there is no single abstention token to threshold, and at the first decision
        the first token is all there is. The cost is named where it is paid: an answer that
        honestly begins with the same token ("I work as a marine surveyor") is scored by this
        number too, so ``p_abstain`` is an upper bound on the refusal and a threshold can move a
        first token that was never going to be a refusal.
        """
        return self._c(" " + IDK)

    @torch.no_grad()
    def generate(self, examples: list[Example], max_new_tokens: int = 24, *,
                 abstain_threshold: float | None = None) -> list[str]:
        """Greedy decoding from ``inputs_embeds``: left-padded prompts, explicit position ids,
        one KV-cache. A hand-written loop because it is twenty lines and does not move when
        ``generate`` does."""
        return self.generate_scored(examples, max_new_tokens, abstain_threshold=abstain_threshold).texts

    @torch.no_grad()
    def generate_scored(self, examples: list[Example], max_new_tokens: int = 24, *,
                        abstain_threshold: float | None = None, fetch=None, fire=None,
                        hop_place: str = "rebuild", hop_max: int = 1, keep_think: bool = False,
                        shuffle_query: bool = False, reads_nothing: bool = False,
                        record_think: bool = False, record_call: bool = False,
                        record_steps: int | None = None, preview=None) -> Generation:
        """`generate`, with ``p_abstain`` beside the text and one decision at the first step.

        ``abstain_threshold=None`` is greedy decoding, unchanged to the token: the probability is
        computed and nothing is done with it. When it is set and the greedy first token **is** the
        abstention's first token while its probability is **below** the threshold, the best token
        other than that one is taken instead and the decode continues greedily from there. So 0.0
        is exactly today's behaviour (nothing is ever below it) and 1.0 means "abstain only when
        nothing else is possible". Nothing later than the first step is touched: a reader that
        starts an answer and then talks itself into "I don't know" is a different failure, and one
        this has not been seen to have.

        The decision is per row, so a batch with one confident abstention and one hesitant one
        keeps the first and rewrites the second. The threshold does not *cause* abstentions: a row
        whose greedy first token is something else is not looked at.

        **The hop during the answer (row A31).** With ``fire`` set (`FireRule`: ``("step", t)``,
        ``("p_abstain", tau)`` or ``("entropy", tau, t_max)``) the decode can stop mid-answer, ask
        the memory for what it is missing and go on with the answer in front of it, at most
        ``hop_max`` times per row. At a firing step, before that step's token is committed:

        1. The **think step**. The ``<query>`` embedding (`QueryHead.token`, the only position the
           head was ever trained at) is fed as the next input of every row of the batch, one
           forward over the cache, and the head reads the last hidden state into unit queries in
           key space. The think column is then masked out again for every row, or left visible
           for the rows that fired with ``keep_think`` (the Coconut-style thought).
        2. The **fetch**. ``fetch(queries, live)`` is the caller's closure: ``queries`` is a
           ``[len(live), d_key]`` float32 CPU tensor, ``live`` the indices into ``examples`` of the
           rows that fired, and it returns one item per live row — a list of ``[K, d_lat]``
           entries (arrays or tensors, the newest **last**, as `system.Mind.hop` orders what it
           adds), None for nothing, or, under the rebuild only, a **tuple** ``(entries, order)``:
           ``order`` a permutation of ``range(len(existing) + len(entries))`` over the row's
           current sequence then the new entries, giving the rebuilt sequence oldest first. A
           list appends (the fetched entries take the newest ranks whatever their age); an
           order lets the caller lay the union out by age, which is what `system.Mind` does so
           that a rebuild presents the layout its pre-answer hop presents. ``existing`` is the
           row's entries as the previous firing left them (its prompt's at the first). An order
           that is not a permutation is refused, and so is any order under the tail, whose
           entries sit behind the answer at ranks of their own. What a query is recalled against is the closure's business,
           and so is the **random-query floor**: this decode bypasses `system.Mind.hop_queries`,
           so a closure that does not honour the system's ``random_query_seed`` measures the true
           query under a floor's name. The shuffled-query floor is measured here, inside the same
           code path: ``shuffle_query`` hands the closure the queries rolled by one row across the
           rows that **fired** at this step (never a row that did not fire or is finished), while
           `Generation.query_keys` keeps each row's own. A step at which exactly one row fires has
           no other firing row to take a query from and is refused (ValueError), as is a batch of
           one, rather than measured against the row's own query or a query from a state that
           asked nothing. This is the **within-batch** variant; the system's shuffled-query
           control (`system.Mind`) is done in its fetch closure instead, with another episode's
           query. ``reads_nothing`` (M3, the control that
           has to lose) performs the think step and skips the fetch.
        3. The **placement**. ``"rebuild"`` (M1) appends the fetched entries to the row's entries
           at the newest ranks, or lays the union out in the fetch's ``order``, and rebuilds the
           whole batch — `assemble` and `_prefix` again, the
           answer decoded so far laid out behind the prompt at the positions that continue it, one
           prefill (`_hop_rebuild`) — and re-decides the firing step's token in the trained
           layout. ``assemble`` keeps the newest ``max_entries``, so a fetch can push a row's
           oldest entries out (`Generation.hop_dropped`). A row that did not fire is assembled to
           the **layout** it had, but it is re-prefilled with its decoded tokens rather than kept
           in its cache: on the CPU in float32 its logits match to rounding, and on the GPU in
           bf16 they carry the numeric noise of a different kernel order, so a near-tie can flip
           a token. Bit-identity to the plain decode holds only on the default path (``fire=None``
           or ``hop_max=0``). ``"tail"`` (M2) writes the fetched entries' key/value columns into
           the running cache behind the think column, rotated at the positions that follow it
           (`_hop_tail`); the token already chosen for the firing step is then fed after them, so
           the entries reach the answer from the **next** step on — under a causal mask no state
           before them can be recomputed to see them. The prefix and the tail together hold at
           most ``max_entries``: only as many fetched entries (the newest) are admitted as there
           is room for, and the rest are counted in ``hop_dropped``. The tail's entries take the
           recency ranks from 0 upward, the **same** ranks the prefix's newest entries already
           carry — two entries at one rank, a collision no trained layout has, and one more reason
           M2 may read as hop-off. Inference-only: `PrefixKV` prepends and cannot express a block
           behind the tokens, so nothing trains this layout. Under the tail the cache has one set
           of columns for the batch and cannot be cropped per row, so a row that did not fire
           keeps every new column masked and reads exactly the keys it read before.

        **R4, the gate** (``fire=("gate", tau)``, a reader built with ``fire_gate``). At step 0 the
        think step runs for every row, `FireGate` reads its state, and the rows whose probability
        is at or above ``tau`` fire with the query that same think step emitted -- no second
        forward. For the rows that do not fire the think column is masked out again, exactly as a
        step-0 firing masks it for the rows beside it, so a non-firing row reads what the plain
        decode read. ``("random", p)`` fires the rows whose question's `FireRule.draw` is below
        ``p``: the gate's rate without its choice.

        ``record_think=True`` is the dump path for fitting that gate: the think step at step 0
        runs for every row, its column is masked, nothing fires, and `Generation.think_hidden`
        and ``think_query`` carry the state and the query. It is refused beside a fire rule that
        can fire, because a state recorded in a decode that hopped is not the state the gate reads.

        **The call route** (``fire=("call", tau)``, a reader built with ``call_head``). At step 0,
        before anything else, `CallHead.token` is fed as the next input of every row under the
        ``"call"`` adapter (`_call_logit`) -- the prompt's keys and values were computed under
        ``"read"`` and are not recomputed -- the head scores the state, the adapter goes back to
        ``"read"`` and the decision column is **masked** for every row. The rows at or above ``tau``
        then fire exactly as ``("step", 0)`` fires them: the think step under ``"read"`` for the
        query, the fetch, the placement. A row that does not call reads what the plain decode
        reads. ``record_call=True`` scores every row, fires none (refused beside a rule that can
        fire) and leaves `Generation.call_prob` for the dump. ``("rows", mask)`` fires the rows
        ``mask`` names at step 0 and scores nothing: a second look's inherited decision.

        **E2's forced schedule and per-step features** (row A31, `scripts/e2_table.py`).
        ``("at", steps)`` fires each row at exactly the steps its set names, at most ``hop_max``
        times, under either placement. ``record_steps=T`` records, at every step ``t <= T`` and for
        every row not yet done, the features a per-step rule would read (`Generation.step_features`),
        **before** the step's fire decision: from the step's logits, the entropy, top-1 probability
        and margin; the call head read at step ``t`` (the decision token fed under ``"call"`` as at
        step 0, its column masked at once; the head was trained at step 0 only, so later reads are
        a feature, not a decision it learned); and, given ``preview``, the **novelty** of a fetch:
        a think step fed for every row and masked at once, its queries handed to
        ``preview(queries, live)`` -- which must return, per live row, the fetch's candidates as
        ``(similarity, latents)`` pairs and must not touch the memory -- and the best similarity
        among the candidates not already in the row's context (None when every candidate is).
        The recording columns are masked for every row and a rebuild drops them, so what is
        decoded is what the same decode without them decodes (to the numeric noise of a longer
        masked cache in bf16). ``preview`` is rebuild-only: the tail's context is not tracked as
        entries. Under the call rule the step-0 call is the rule's own read, not a second one.

        ``fire=None`` and ``hop_max=0`` are the decode this always was, to the bit. `Generation`
        carries per row the steps that fired, the fetched entries in context, the entries the
        hops cost, and the queries emitted.
        """
        if not examples:
            return Generation([], [])
        if self.training:  # dropout in the adapters would make a greedy decode a sampled one
            self.eval()
            try:
                return self.generate_scored(examples, max_new_tokens, abstain_threshold=abstain_threshold,
                                            fetch=fetch, fire=fire, hop_place=hop_place, hop_max=hop_max,
                                            keep_think=keep_think, shuffle_query=shuffle_query,
                                            reads_nothing=reads_nothing, record_think=record_think,
                                            record_call=record_call, record_steps=record_steps, preview=preview)
            finally:
                self.train()
        if abstain_threshold is not None and not 0.0 <= float(abstain_threshold) <= 1.0:
            raise ValueError(f"abstain_threshold is a probability in [0, 1] or None, got {abstain_threshold}")
        rule = self._hop_rule(examples, fetch=fetch, fire=fire, hop_place=hop_place, hop_max=hop_max,
                              keep_think=keep_think, shuffle_query=shuffle_query, reads_nothing=reads_nothing)
        if record_think:
            if self.query_head is None:
                raise ValueError("record_think reads the think step's state, and this reader has no query head")
            if rule is not None:
                raise ValueError("record_think is the dump path and fires nothing; with a fire rule that can fire the "
                                 "recorded state would not be the one a gate reads. Pass fire=None or hop_max=0")
            if any(ex.task != "qa" for ex in examples):
                raise ValueError("record_think reads the state at the answer cue, and only a 'qa' example has one")
        if record_call:
            if self.call_head is None:
                raise ValueError("record_call reads the call head at the answer cue, and this reader has none")
            if rule is not None:
                raise ValueError("record_call is the dump path and fires nothing; beside a fire rule that can fire, "
                                 "pass fire=('call', tau) to have the same score decide, or fire=None / hop_max=0")
            if record_think:
                raise ValueError("record_call and record_think each feed a column at the answer cue; one instrument "
                                 "per decode, so neither state is read beside the other's column")
            if any(ex.task != "qa" for ex in examples):
                raise ValueError("record_call reads the state at the answer cue, and only a 'qa' example has one")
        if record_steps is not None:
            if isinstance(record_steps, bool) or int(record_steps) != record_steps or int(record_steps) < 0:
                raise ValueError(f"record_steps is the last decode step recorded, a non-negative int, got {record_steps!r}")
            if record_call or record_think:
                raise ValueError("record_steps feeds its own columns at the answer cue; one instrument per decode, "
                                 "so it is not run beside record_call or record_think")
            if any(ex.task != "qa" for ex in examples):
                raise ValueError("record_steps reads the decode of an answer, and only a 'qa' example has one")
        if preview is not None:
            if record_steps is None:
                raise ValueError("preview is read only by record_steps; alone it would be silently ignored")
            if self.cfg.memory_form == "text":
                raise ValueError("preview's novelty compares fetched latents with the row's context, and this reader "
                                 "reads words")
            if self.query_head is None:
                raise ValueError("preview is handed the think step's queries, and this reader has no query head")
            if hop_place != "rebuild":
                raise ValueError("preview's novelty is read against the row's entries, which only the rebuild tracks")
        calls = record_call or (rule is not None and rule.kind == "call")
        draws = None
        if rule is not None and rule.kind == "random":
            draws = torch.tensor([FireRule.draw(ex.question) for ex in examples], dtype=torch.float64)
        idk = self.abstain_ids()
        body, head, embed = self._body(), self._head(), self._embed()
        B = len(examples)
        p_abstain = torch.zeros(B, dtype=torch.float32, device=self.device)
        # The hop's ledger, per row: when it fired, what it added, what it asked for; the entries
        # every rebuild puts in front of the row; and everything fed since the prompt, which a
        # rebuild lays out again behind it.
        hop_steps: list[list[int]] = [[] for _ in range(B)]
        hop_added = [0] * B
        hop_dropped = [0] * B
        query_keys: list[list[np.ndarray]] = [[] for _ in range(B)]
        gate_scores: list[float | None] = [None] * B
        call_probs: list[float | None] = [None] * B
        think_hidden = think_query = None
        feats: list[list[dict]] = [[] for _ in range(B)]
        n_fired = torch.zeros(B, dtype=torch.long, device=self.device)
        # Under the rebuild, each row's entries in the order they are laid out (oldest first, the
        # newest ``cap`` read) and, beside them, which of them a hop fetched.
        seq: list[list] = [list(ex.entries) for ex in examples]
        from_hop: list[list[bool]] = [[False] * len(s) for s in seq]
        history: list[list[tuple]] = [[] for _ in range(B)]
        # What each row's context holds, in entries: the prompt's (as `assemble` keeps them) and,
        # under the tail, what the hops have written behind the answer so far.
        cap = self.cfg.max_entries
        in_prefix = [len(list(ex.entries)[-cap:]) for ex in examples]
        in_tail = [0] * B
        with self._autocast():
            out, past, mask, last_pos = self._prefill(examples)
            done = torch.zeros(B, dtype=torch.bool, device=self.device)
            eos = torch.full((B,), self.eos_id, dtype=torch.long, device=self.device)
            steps: list[torch.Tensor] = []
            for t in range(max_new_tokens):
                logits = head(out.last_hidden_state[:, -1]).float()
                if t == 0 and idk:
                    p_abstain = logits.softmax(-1)[:, idk[0]]
                # The probability the threshold reads: the first look, unless a hop at step 0
                # re-decided the token, in which case the look the token was really chosen on.
                p_now = p_abstain
                call_now = None
                if calls and t == 0:
                    # The call route decides first: its own token, under its own adapter, and its
                    # column dark at once for every row, before any row's think step is fed.
                    logit, past, mask = self._call_logit(past, mask, last_pos)
                    mask[:, -1] = 0
                    call_now = torch.sigmoid(logit)
                    for i, s in enumerate(call_now.tolist()):
                        call_probs[i] = float(s)
                if record_think and t == 0:
                    # The dump path: the think step for every row, its column masked at once, so
                    # the decode goes on reading what the plain decode reads.
                    q, past, mask, _, h = self._think(past, mask, last_pos)
                    mask[:, -1] = 0
                    think_hidden = h.detach().float().cpu().numpy().copy()
                    think_query = q.detach().float().cpu().numpy().copy()
                if record_steps is not None and t <= int(record_steps):
                    # E2's instrument: every column it feeds is dark again before the rule decides.
                    past, mask = self._record_step(t, logits, p_abstain, call_now, past, mask, last_pos, done,
                                                   n_fired, preview, seq, cap, in_prefix, in_tail,
                                                   hop_place, feats, call_probs)
                if rule is not None:
                    # R4 thinks before it decides: the gate reads the think step's own state, and
                    # the rows that fire then reuse the query that step emitted.
                    thought, extra = None, {}
                    if rule.kind == "gate" and t == 0:
                        q, past, mask, think, h = self._think(past, mask, last_pos)
                        # Float32 with autocast off (`FireGate.logit`): the score offline is this one.
                        score = self.query_head.gate(h.float()).float()
                        thought, extra["gate_score"] = (q, past, mask, think), score
                        for i, s in enumerate(score.tolist()):
                            gate_scores[i] = float(s)
                    elif rule.kind == "random":
                        extra["draw"] = draws
                    elif rule.kind == "call" and t == 0:
                        extra["call_prob"] = call_now
                    firing = rule.wants(t, logits, p_abstain, **extra) & ~done & (n_fired < int(hop_max))
                    if shuffle_query and int(firing.sum()) == 1:
                        raise ValueError(f"shuffle_query hands a firing row the query another firing row emitted, "
                                         f"and at step {t} one row fired: the control would measure its own query "
                                         f"or one from a row that asked nothing")
                    if thought is not None and not bool(firing.any()):
                        # Nobody fired: the think column goes dark for every row, as it does for
                        # the rows beside a firing one.
                        mask[:, -1] = 0
                    if bool(firing.any()):
                        n_fired = n_fired + firing.long()
                        if thought is not None:
                            q, past, mask, think = thought
                        else:
                            q, past, mask, think, _ = self._think(past, mask, last_pos)
                        live = [i for i in range(B) if bool(firing[i])]
                        q_cpu = q.detach().float().cpu()
                        for i in live:
                            hop_steps[i].append(t)
                            query_keys[i].append(q_cpu[i].numpy().copy())
                        if not shuffle_query:
                            asked = q_cpu[live]
                        else:
                            # Rolled among the rows that fired and no others: a row that did not
                            # fire, or is finished, asked nothing, and its query is not a query.
                            asked = q_cpu[live].roll(1, 0)
                        got, orders = (([[] for _ in live], [None] * len(live)) if reads_nothing
                                       else self._fetched(fetch(asked, list(live)), len(live)))
                        new: list[list[torch.Tensor]] = [[] for _ in range(B)]
                        for j, i in enumerate(live):
                            if hop_place == "rebuild":
                                # The row's entries then the fetched ones -- or, given an order,
                                # the union in that order -- and `assemble` keeps the newest `cap`.
                                union, mark = seq[i] + list(got[j]), from_hop[i] + [True] * len(got[j])
                                if orders[j] is not None:
                                    perm = self._permutation(orders[j], len(union))
                                    union, mark = [union[p] for p in perm], [mark[p] for p in perm]
                                hop_dropped[i] += min(len(seq[i]), cap) + len(got[j]) - min(len(union), cap)
                                seq[i], from_hop[i] = union, mark
                                hop_added[i] = sum(mark[-cap:])
                            else:
                                if orders[j] is not None:
                                    raise ValueError("an order lays out a rebuilt prefix, and the tail writes its "
                                                     "entries behind the answer at ranks of their own: a fetch "
                                                     "under hop_place='tail' returns entries only")
                                # The prefix and the tail share `cap`; the newest fetched fill the room.
                                room = max(cap - in_prefix[i] - in_tail[i], 0)
                                new[i] = got[j][len(got[j]) - min(room, len(got[j])):]
                                in_tail[i] += len(new[i])
                                hop_dropped[i] += len(got[j]) - len(new[i])
                                hop_added[i] = in_tail[i]
                        kept = firing if keep_think else torch.zeros_like(firing)
                        mask[:, -1] = kept.to(mask.dtype)
                        if keep_think:
                            for i in live:
                                history[i].append(("think", None))
                        if hop_place == "rebuild":
                            rows = [Example("qa", list(seq[i]), ex.question) for i, ex in enumerate(examples)]
                            out, mask, last_pos = self._hop_rebuild(rows, history)
                            past = out.past_key_values
                            logits = head(out.last_hidden_state[:, -1]).float()
                            if t == 0 and idk:
                                p_now = logits.softmax(-1)[:, idk[0]]
                        else:
                            mask, last_pos = self._hop_tail(past, mask, last_pos + kept.long()[:, None], new, firing, think)
                nxt = logits.argmax(-1)
                if t == 0 and idk and abstain_threshold is not None:
                    take_other = (nxt == idk[0]) & (p_now < float(abstain_threshold))
                    if bool(take_other.any()):
                        other = logits.clone()
                        other[:, idk[0]] = -math.inf
                        nxt = torch.where(take_other, other.argmax(-1), nxt)
                nxt = torch.where(done, eos, nxt)
                steps.append(nxt)
                if rule is not None:
                    for i, tok in enumerate(nxt.tolist()):
                        history[i].append(("tok", tok))
                done = done | (nxt == self.eos_id)
                if bool(done.all()) or t == max_new_tokens - 1:
                    break
                mask = torch.cat([mask, torch.ones(B, 1, dtype=mask.dtype, device=self.device)], 1)
                last_pos = last_pos + 1
                out = body(inputs_embeds=embed(nxt)[:, None], attention_mask=mask, position_ids=last_pos,
                           past_key_values=past, use_cache=True)
                past = out.past_key_values
        ids = torch.stack(steps, 1).tolist()
        texts = []
        for row in ids:
            if self.eos_id in row:
                row = row[:row.index(self.eos_id)]
            texts.append(self.tok.decode(row, skip_special_tokens=True).strip())
        return Generation(texts, [float(p) for p in p_abstain], hop_steps, hop_added, query_keys, hop_dropped,
                          gate_scores, think_hidden, think_query, call_probs,
                          feats if record_steps is not None else [])

    def _record_step(self, t: int, logits: torch.Tensor, p_abstain: torch.Tensor, call_now, past,
                     mask: torch.Tensor, last_pos: torch.Tensor, done: torch.Tensor, n_fired: torch.Tensor,
                     preview, seq: list[list], cap: int, in_prefix: list[int], in_tail: list[int], hop_place: str,
                     feats: list[list[dict]], call_probs: list[float | None]) -> tuple:
        """One step of `generate_scored`'s ``record_steps``: appends a feature dict to every live
        row's ``feats`` and returns the cache and the mask, every column fed here masked. At
        step 0 the call it reads is written to ``call_probs`` too (the call rule's own read,
        ``call_now``, where there is one)."""
        B = logits.shape[0]
        awake = [i for i in range(B) if not bool(done[i])]
        if not awake:
            return past, mask
        probs = logits.softmax(-1)
        top = probs.topk(min(2, probs.shape[-1]), -1).values
        lp = logits.log_softmax(-1)
        ent = -(lp.exp() * lp).sum(-1)
        call = None
        if call_now is not None:
            call = call_now
        elif self.call_head is not None:
            logit, past, mask = self._call_logit(past, mask, last_pos)
            mask[:, -1] = 0
            call = torch.sigmoid(logit)
        novelty: dict[int, tuple[float | None, int]] = {}
        if preview is not None:
            q, past, mask, _, _ = self._think(past, mask, last_pos)
            mask[:, -1] = 0
            got = preview(q.detach().float().cpu()[awake], list(awake))
            if not isinstance(got, (list, tuple)) or len(got) != len(awake):
                raise ValueError(f"preview must return one candidate list per live row ({len(awake)})")
            for i, cands in zip(awake, got):
                here = [_as_array(z) for z in seq[i][-cap:]]
                new = [float(s) for s, z in (cands or [])
                       if not any(np.array_equal(_as_array(z), h) for h in here)]
                novelty[i] = (max(new) if new else None, len(new))
        for i in awake:
            c = None if call is None else float(call[i])
            if t == 0 and c is not None:
                call_probs[i] = c
            n_ctx = min(len(seq[i]), cap) if hop_place == "rebuild" else in_prefix[i] + in_tail[i]
            nov, n_new = novelty.get(i, (None, None))
            feats[i].append({"t": int(t), "fires": int(n_fired[i]), "call": c, "entropy": float(ent[i]),
                             "top1": float(top[i, 0]), "margin": float(top[i, 0] - top[i, -1]) if top.shape[-1] > 1 else None,
                             "p_abstain": float(p_abstain[i]), "n_context": int(n_ctx), "novelty": nov, "n_novel": n_new})
        return past, mask

    def _prefill(self, examples: list[Example]) -> tuple:
        """The prompt, left-padded, through the reading pass once, as every decode starts: returns
        the forward's output, the growing cache, the joined mask and each row's last position.
        One function so that `call_logits` trains on exactly the state `generate_scored` decides
        on."""
        asm = self.assemble(examples, with_targets=False, pad_side="left")
        self._use_adapter("read")
        past, mask, pos = self._prefix(asm, growing=True)
        if pos is None:
            pos = (mask.cumsum(-1) - 1).clamp(min=0)
        out = self._body()(inputs_embeds=asm.embeds, attention_mask=mask, position_ids=pos,
                           past_key_values=past, use_cache=True)
        return out, out.past_key_values, mask, pos[:, -1:]

    def _call_logit(self, past, mask: torch.Tensor, last_pos: torch.Tensor) -> tuple:
        """Row A31's decision forward: `CallHead.token` fed as the next input of every row, over
        the running cache, under the ``"call"`` adapter where there is one -- and ``"read"`` put
        back before returning, whatever happens, so no other forward can run under it. Returns
        the ``[B]`` float32 logits (with grad where the caller has it), the cache one column
        longer, and the mask with that column **visible**; the caller masks it."""
        if self.call_head is None:
            raise ValueError("this reader has no call head; build it with ReaderConfig(call_head=True)")
        B = mask.shape[0]
        token = self.call_head.token.to(self._embed().weight.dtype)[None, None].repeat(B, 1, 1)
        mask = torch.cat([mask, torch.ones(B, 1, dtype=mask.dtype, device=self.device)], 1)
        previous = set_adapter(self.lm, CALL) if self.cfg.call_r else None
        try:
            out = self._body()(inputs_embeds=token, attention_mask=mask, position_ids=last_pos + 1,
                               past_key_values=past, use_cache=True)
        finally:
            if previous is not None:
                set_adapter(self.lm, previous)
        return self.call_head.logit(out.last_hidden_state[:, -1]), out.past_key_values, mask

    def call_logits(self, examples: list[Example], *, with_p_abstain: bool = False):
        """``[B]`` float32 call logits for ``qa`` examples, with grad through the call route only:
        the prompt runs under ``"read"`` with no grad (`_prefill`, the decode's own), then the
        decision forward under ``"call"`` with grad (`_call_logit`). What `scripts/train_call.py`
        trains, and by construction the number `generate_scored` compares with tau.
        ``with_p_abstain`` also returns each row's first-step ``p_abstain`` off the same prefill
        (`Generation.p_abstain`, the untrained floor the call is read against)."""
        if any(ex.task != "qa" for ex in examples):
            raise ValueError("the call decision is read at the answer cue, and only a 'qa' example has one")
        with self._autocast():
            with torch.no_grad():
                out, past, mask, last_pos = self._prefill(examples)
                p_abstain = None
                if with_p_abstain:
                    idk = self.abstain_ids()
                    first = self._head()(out.last_hidden_state[:, -1]).float()
                    p_abstain = first.softmax(-1)[:, idk[0]] if idk else None
            logit, _, _ = self._call_logit(past, mask, last_pos)
        return (logit, p_abstain) if with_p_abstain else logit

    # ---- the hop during the answer (row A31) ------------------------------------------------

    def _hop_rule(self, examples: list[Example], *, fetch, fire, hop_place: str, hop_max: int, keep_think: bool,
                  shuffle_query: bool, reads_nothing: bool) -> FireRule | None:
        """The hop's arguments, checked once; None when nothing will ever fire. A knob that
        would be silently ignored is refused instead (`docs/plan/failure-points.md`, shape 1),
        and every knob is checked before ``hop_max=0`` is taken as hop-off, so an arm switched
        off that way is refused for what it would refuse switched on."""
        if hop_place not in ("rebuild", "tail"):
            raise ValueError(f"hop_place is 'rebuild' (M1) or 'tail' (M2), got {hop_place!r}")
        if int(hop_max) < 0 or int(hop_max) != hop_max:
            raise ValueError(f"hop_max counts firings per row and cannot be {hop_max}")
        if fire is None:
            if keep_think or shuffle_query or reads_nothing:
                raise ValueError("keep_think, shuffle_query and reads_nothing say what a firing does; with fire=None "
                                 "nothing fires and they would be silently ignored")
            return None
        rule = FireRule(fire)
        if rule.kind in ("p_abstain", "p_abstain_band") and not self.abstain_ids():
            raise ValueError("the p_abstain rule reads the abstention's first token and this tokenizer gives it none")
        if self.query_head is None:
            raise ValueError("the hop reads its query off the <query> token and this reader has no query head; "
                             "build it with ReaderConfig(query_head=True)")
        if rule.kind == "gate" and self.query_head.gate is None:
            raise ValueError("the gate rule reads FireGate at the think step and this reader has none; load a checkpoint "
                             "written by scripts/fit_fire_gate.py (ReaderConfig(fire_gate=True))")
        if rule.kind == "call" and self.call_head is None:
            raise ValueError("the call rule reads CallHead at the answer cue and this reader has none; load a "
                             "checkpoint written by scripts/train_call.py (ReaderConfig(call_head=True))")
        if rule.kind == "rows" and len(rule.rows) != len(examples):
            raise ValueError(f"('rows', mask) names {len(rule.rows)} rows and this batch has {len(examples)}")
        if rule.kind == "at" and len(rule.steps) != len(examples):
            raise ValueError(f"('at', steps) names {len(rule.steps)} rows and this batch has {len(examples)}")
        if fetch is None and not reads_nothing:
            raise ValueError("a fire rule needs a fetch closure, or reads_nothing=True for the control that fetches nothing")
        if any(ex.task != "qa" for ex in examples):
            raise ValueError("the hop fires inside an answer, and only a 'qa' example has one")
        if hop_place == "tail" and not (self.cfg.prefix_injection and not self.cfg.embed_injection):
            raise ValueError("the tail placement writes key/value columns behind the answer and this reader injects "
                             "soft tokens; use hop_place='rebuild'")
        if int(hop_max) == 0:
            if keep_think or shuffle_query or reads_nothing:
                raise ValueError("keep_think, shuffle_query and reads_nothing say what a firing does; with hop_max=0 "
                                 "nothing fires and they would be silently ignored")
            return None
        if shuffle_query and len(examples) == 1:
            raise ValueError("shuffle_query hands a row the query another row emitted, and this batch has one row: "
                             "the control would measure the true query")
        return rule

    def _think(self, past, mask: torch.Tensor, last_pos: torch.Tensor) -> tuple:
        """The think step: `QueryHead.token` fed as the next input of every row, one forward over
        the running cache, the head read at it. Returns the ``[B, d_key]`` queries, the cache
        (one column longer), the mask with that column **visible** — the caller decides what
        stays visible — the think embedding, which the tail placement rotates its keys like, and
        the ``[B, d_lm]`` float32 state the head read, which `FireGate` reads too (R4)."""
        B = mask.shape[0]
        think = self.query_head.token.to(self._embed().weight.dtype)[None, None].repeat(B, 1, 1)
        mask = torch.cat([mask, torch.ones(B, 1, dtype=mask.dtype, device=self.device)], 1)
        out = self._body()(inputs_embeds=think, attention_mask=mask, position_ids=last_pos + 1,
                           past_key_values=past, use_cache=True)
        h = out.last_hidden_state[:, -1].float()
        return self.query_head(h), out.past_key_values, mask, think, h

    def _fetched(self, got, n: int) -> tuple[list[list[torch.Tensor | str]], list[list[int] | None]]:
        """What a fetch closure returned, checked: one item per live row, each None, a list of
        entries of the stored shape, or a **tuple** ``(entries, order)``; returned as the entries
        (float32 CPU tensors) and the orders (None where the item carried none). The order is
        checked against the row's length where it is applied (`_permutation`).

        A text reader (``memory_form="text"``, row A54) is handed each fetched entry's **words**
        and nothing else, as its prompt's entries are (`system.Mind._payloads`), and they come back
        as the strings they are."""
        if not isinstance(got, (list, tuple)) or len(got) != n:
            raise ValueError(f"fetch must return one item per live row ({n}), got "
                             f"{type(got).__name__}{'' if not isinstance(got, (list, tuple)) else f' of {len(got)}'}")
        K, d_lat = self.cfg.K, self.cfg.d_lat
        words = self.cfg.memory_form == "text"
        rows, orders = [], []
        for item in got:
            order = None
            if isinstance(item, tuple):
                if len(item) != 2:
                    raise ValueError(f"a fetched row is None, a list of entries or a pair (entries, order); "
                                     f"got a tuple of {len(item)}")
                item, order = item
                order = [int(p) for p in order]
            orders.append(order)
            row = []
            for z in (item or []):
                if words:
                    if not isinstance(z, str):
                        raise ValueError(f"this reader reads words, and a fetched entry was a {type(z).__name__}: "
                                         "a text reader's fetch returns each entry's words")
                    row.append(z)
                    continue
                z = z.detach().float().cpu() if torch.is_tensor(z) else torch.as_tensor(np.asarray(z, dtype=np.float32))
                if tuple(z.shape) != (K, d_lat):
                    raise ValueError(f"a fetched entry must be [{K}, {d_lat}] latents, got {tuple(z.shape)}")
                row.append(z)
            rows.append(row)
        return rows, orders

    @staticmethod
    def _permutation(order: list[int], n: int) -> list[int]:
        """``order`` checked as a permutation of ``range(n)``: a repeated or missing index would
        read one entry twice or drop one without a count, so it is refused."""
        if sorted(order) != list(range(n)):
            raise ValueError(f"a fetch's order is a permutation of range({n}) -- the row's entries then the fetched "
                             f"ones -- giving the rebuilt sequence oldest first; got {order}")
        return order

    def _hop_rebuild(self, rows: list[Example], history: list[list[tuple]]) -> tuple:
        """M1: the batch assembled again with the hop's entries in every row that has them, the
        answer so far laid out behind the prompt, and one prefill over it. Returns the forward's
        output, the joined mask and the last position of each row.

        The trained layout exactly: entries in the prefix (the newest at rank 0; more than
        ``max_entries`` and `assemble` keeps the newest, as it always has), the tokens after
        them at the positions that continue the prompt's, both counted from the joined mask as
        `_prefix` counts them, and a kept think token where it was fed. Everything is
        **left**-padded again, so the last column of every row is its last real input and the
        decode reads ``[:, -1]`` as it always has. A row that got no entries is assembled to the
        layout it had — more left padding at most — but re-prefilled with its decoded tokens, not
        read from its cache: equal to rounding on the CPU in float32, and on the GPU in bf16 its
        logits carry numeric noise (`generate_scored`, step 3).
        """
        embed = self._embed()
        asm = self.assemble(rows, with_targets=False, pad_side="left")
        self._use_adapter("read")
        B, T = asm.embeds.shape[:2]
        dtype = asm.embeds.dtype
        ids = [tok for items in history for kind, tok in items if kind == "tok"]
        table = embed(torch.tensor(ids, dtype=torch.long, device=self.device)) if ids else None
        think = self.query_head.token.to(dtype)[None]
        lengths = [asm.n_prompt[i] + len(history[i]) for i in range(B)]
        T2 = max(lengths)
        embeds = torch.zeros(B, T2, self.d_lm, dtype=dtype, device=self.device)
        mask = torch.zeros(B, T2, dtype=torch.bool, device=self.device)
        at = 0
        for i in range(B):
            segs = [asm.embeds[i, T - asm.n_prompt[i]:]]
            for kind, _ in history[i]:
                if kind == "tok":
                    segs.append(table[at:at + 1])
                    at += 1
                else:
                    segs.append(think)
            embeds[i, T2 - lengths[i]:] = torch.cat(segs, 0)
            mask[i, T2 - lengths[i]:] = True
        again = Assembled(embeds, mask, torch.full((B, T2), -100, dtype=torch.long, device=self.device),
                          lengths, [0] * B, asm.kv_latents, asm.kv_mask, asm.n_kv)
        past, full, pos = self._prefix(again, growing=True)
        if pos is None:
            pos = (full.cumsum(-1) - 1).clamp(min=0)
        out = self._body()(inputs_embeds=embeds, attention_mask=full, position_ids=pos,
                           past_key_values=past, use_cache=True)
        return out, full, pos[:, -1:]

    def _hop_tail(self, past, mask: torch.Tensor, last_pos: torch.Tensor, entries: list[list[torch.Tensor]],
                  firing: torch.Tensor, like: torch.Tensor) -> tuple:
        """M2: the fetched entries as key/value columns **behind** the answer so far, in the cache
        the decode is running over. Returns the mask with the new columns and each row's last
        visible position, after its entries where it fired.

        ``entries`` are what the caller admitted: it caps prefix plus tail at ``max_entries``
        (`generate_scored`), so nothing is cut here. The entries take the prefix's own per-layer
        key/value route (`_prefix_kv`), the recency bias of the newest ranks (0 upward; the
        entries already in the prefix keep theirs, so two entries share a rank — a collision no
        trained layout has) and are rotated at the positions that follow the row's
        last visible input, exactly as `_prefix` rotates the prefix at its own. The cache has one
        set of columns for the whole batch and cannot be cropped per row, so the columns are
        appended for every row and masked True only where a row fired and only over its real
        entries; a row that did not fire reads exactly the keys it read before. Inference-only:
        `PrefixKV` prepends and cannot express a block behind the tokens, so nothing trains this.
        """
        cfg = self.cfg
        B = mask.shape[0]
        kept = entries
        if any(len(r) > cfg.max_entries for r in kept):
            raise ValueError(f"the tail takes at most {cfg.max_entries} entries per row; the caller caps them")
        m = max(len(r) for r in kept)
        if m == 0:
            return mask, last_pos
        P = m * cfg.K
        order = (self.kv.order_emb if self.kv is not None else
                 self.ced.order_emb if self.ced is not None else self.gist.order_vector())
        latents = torch.zeros(B, P, cfg.d_lat, dtype=torch.float32, device=self.device)
        cols = torch.zeros(B, P, dtype=torch.bool, device=self.device)
        for i, row in enumerate(kept):
            for j, z in enumerate(row):
                latents[i, j * cfg.K:(j + 1) * cfg.K] = z.to(self.device) + order[len(row) - 1 - j]
            cols[i, :len(row) * cfg.K] = True
        cols = cols & firing[:, None]
        pos = last_pos + 1 + torch.arange(P, device=self.device)[None]
        keys, values = self._prefix_kv(latents)
        cos, sin = self._rope(pos, like)
        keys = self._apply_rope(keys, cos, sin)
        for layer, (k, v) in enumerate(zip(keys, values)):
            past.update(k.detach(), v.detach(), layer)
        added = torch.tensor([len(r) * cfg.K for r in kept], dtype=torch.long, device=self.device) * firing.long()
        return torch.cat([mask, cols.to(mask.dtype)], 1), last_pos + added[:, None]


# --------------------------------------------------------------------------------------
# The `lm` encoder form's face to the memory
# --------------------------------------------------------------------------------------

class LMMindEncoder(BatchedEncoder):
    """``types.Encoder`` for ``encoder_form="lm"``: the key from the frozen backbone, the latents
    from the reader's **own** language model under its encoder adapter.

    It holds the `ReaderModel` rather than a language model of its own, because there is only one
    in the process and loading a second copy of a 360M base to write memories would double the
    cost of the thing this form exists to make cheap. ``encode`` runs the model in eval mode
    under ``torch.inference_mode`` (the base class) and puts it back the way it found it.

    Lives here and not in `encoder.py` because the encoding pass is the reader's: it needs the
    language model, its tokenizer and the LoRA switch, none of which that module holds.
    """

    def __init__(self, model: "ReaderModel", *, batch_size: int = 16, query_prefix: str = "") -> None:
        holder = model.gist if model.gist is not None else (model.ced if model.ced is not None else model.lm_compressor)
        if holder is None:
            raise ValueError("this reader has no lm_compressor, gist memory or ced memory; it was not built with "
                             "encoder_form='lm'")
        if model.backbone is None:
            raise ValueError("the key still comes from the frozen sentence encoder, and this reader has none")
        self.model = model
        self.backbone = model.backbone
        self.batch_size = int(batch_size)
        self.query_prefix = query_prefix
        self.d_key = model.backbone.dim
        self.K = holder.K
        # In the `gist` injection the stored unit is the language model's own key/value width and
        # in `ced` it is the model's hidden width, so `d_lat` is not a chosen latent size in
        # either. The memory core never reads it as anything but a shape, which is what makes
        # that legal (`types.Encoded`).
        self.d_lat = model.cfg.d_lat

    @property
    def encoder_id(self) -> str:
        """The backbone that writes the addresses, the language model that writes the contents,
        and a hash over **both** trained encoder-side parts: the bottleneck (or, in the ``gist``
        and ``ced`` injections, the memory tokens and the clock) and the encoder adapter. Changing
        either gives a different name and the memories written by the old one are refused, which
        is `memory.LatentMemory.load`'s whole point.

        The whole holder goes into the hash, which in ``ced`` includes the read-side projections
        as well. That over-refuses — re-training only the projections would leave the stored
        vectors valid — and it is the direction to err in, and it is what ``gist`` already does
        with its recency bias."""
        m = self.model
        prefix = "gist" if m.gist is not None else ("ced" if m.ced is not None else "lm_compressor")
        holder = getattr(m, prefix) if prefix != "lm_compressor" else m.lm_compressor
        state = {f"{prefix}.{k}": v for k, v in holder.state_dict().items()}
        state.update({n: p.detach() for n, p in m.named_parameters() if ".enc_lora_" in n})
        # The bottleneck form's name is left exactly as it was: no memory written by a checkpoint
        # of that form should stop loading because a fourth or fifth injection was added beside it.
        tag = "" if prefix == "lm_compressor" else f"{prefix}:"
        return (f"{self.backbone.name}|{self.backbone.pooling}|lm:{tag}{m.cfg.lm}|"
                f"K{self.K}r{m.cfg.enc_lora_r}d{self.d_lat}|{state_hash(state)}")

    def _latents(self, texts: list[str], states: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """The backbone's token states are not read here: this form's content comes from the
        language model, and only the pooled key came out of the backbone."""
        was_training = self.model.training
        self.model.eval()
        try:
            return self.model.encode_texts(list(texts))
        finally:
            self.model.train(was_training)


# --------------------------------------------------------------------------------------
# The Reader the rest of the system sees
# --------------------------------------------------------------------------------------

class MindReader:
    """``types.Reader`` over a ``ReaderModel`` in eval mode.

    ``memories`` are ``[K, d_lat]`` arrays, oldest first, for a reader of latents, and
    sentences for the ``text`` ceiling twin. More than ``max_entries`` and the oldest are
    dropped, because the order embedding has no vector for them. ``encoder`` is the matching
    encoder for this checkpoint's form — a `MindEncoder` over this reader's own backbone and
    compressor, or an `LMMindEncoder` over this reader's own language model — and None for an
    arm that writes no latents at all."""

    def __init__(self, model: ReaderModel, *, batch_size: int = 16, info: dict | None = None) -> None:
        self.model = model.eval()
        self.batch_size = int(batch_size)
        self.info = dict(info or {})
        # Row A18's consolidation adapter, or None: a reader has one only where a system was
        # built to consolidate into weights (`system.Mind`, ``consolidate_weights``), and it is
        # attached explicitly (`attach_slow_adapter`) so that nothing can acquire one by reading.
        self.slow = None
        # Row A18, E1: the closed-form edit store (`edit.Editor`), or None; attached explicitly
        # (`attach_editor`) by a system built with ``edit_weights=True``.
        self.editor = None
        self.encoder = None
        if model.compressor is not None:
            self.encoder = MindEncoder(model.backbone, model.compressor, query_prefix=model.cfg.query_prefix)
        elif model.lm_compressor is not None or model.gist is not None or model.ced is not None:
            self.encoder = LMMindEncoder(model, query_prefix=model.cfg.query_prefix)

    @property
    def encoder_id(self) -> str | None:
        return None if self.encoder is None else self.encoder.encoder_id

    def _run(self, examples: list[Example], max_new_tokens: int, *,
             abstain_threshold: float | None = None, fetch=None, fire=None, hop_place: str = "rebuild",
             hop_max: int = 1, keep_think: bool = False, shuffle_query: bool = False,
             reads_nothing: bool = False, record_think: bool = False, record_call: bool = False,
             record_steps: int | None = None, preview=None) -> Generation:
        order = sorted(range(len(examples)), key=lambda i: (len(examples[i].entries), i))
        chunks = [order[s:s + self.batch_size] for s in range(0, len(order), self.batch_size)]
        rows_mask = at_steps = None
        if fire is not None and FireRule(fire).kind == "rows":
            # A per-row rule is in the caller's order and the batches are not: each batch is
            # handed its own rows' slice, checked for length here and not at the last batch.
            rows_mask = FireRule(fire).rows
            if len(rows_mask) != len(examples):
                raise ValueError(f"('rows', mask) names {len(rows_mask)} rows and {len(examples)} were asked")
        if fire is not None and FireRule(fire).kind == "at":
            at_steps = FireRule(fire).steps
            if len(at_steps) != len(examples):
                raise ValueError(f"('at', steps) names {len(at_steps)} rows and {len(examples)} were asked")
        fires = fire is not None and int(hop_max) > 0
        if shuffle_query and fires and len(chunks) > 1 and len(chunks[-1]) == 1:
            # A lone row has no other row's query to take and `generate_scored` refuses it; it
            # joins the batch before it rather than end the control arm at the last question.
            # Only where a rule will fire: otherwise `generate_scored` refuses the knob itself,
            # and the batches stay the ones every other arm decodes in.
            chunks[-2].extend(chunks.pop())
        n = len(examples)
        out, p_abstain = [""] * n, [0.0] * n
        hop_steps: list[list[int]] = [[] for _ in range(n)]
        hop_added, hop_dropped = [0] * n, [0] * n
        query_keys: list[list[np.ndarray]] = [[] for _ in range(n)]
        gate_score: list[float | None] = [None] * n
        call_prob: list[float | None] = [None] * n
        step_features: list[list[dict]] = [[] for _ in range(n)] if record_steps is not None else []
        hidden = query = None
        if record_think and n:
            hidden = np.zeros((n, self.model.d_lm), dtype=np.float32)
            query = np.zeros((n, self.model.cfg.d_key), dtype=np.float32)
        with torch.inference_mode():
            for idx in chunks:
                # The closure is told the caller's indices, not the batch's: what a query is
                # recalled against belongs to the question, whatever batch the row landed in.
                local = None if fetch is None else (lambda q, live, idx=idx: fetch(q, [idx[j] for j in live]))
                peek = None if preview is None else (lambda q, live, idx=idx: preview(q, [idx[j] for j in live]))
                here = fire if rows_mask is None else ("rows", [rows_mask[i] for i in idx])
                if at_steps is not None:
                    here = ("at", [at_steps[i] for i in idx])
                got = self.model.generate_scored([examples[i] for i in idx], max_new_tokens,
                                                 abstain_threshold=abstain_threshold, fetch=local, fire=here,
                                                 hop_place=hop_place, hop_max=hop_max, keep_think=keep_think,
                                                 shuffle_query=shuffle_query, reads_nothing=reads_nothing,
                                                 record_think=record_think, record_call=record_call,
                                                 record_steps=record_steps, preview=peek)
                for j, i in enumerate(idx):
                    if record_steps is not None:
                        step_features[i] = got.step_features[j]
                    out[i], p_abstain[i] = got.texts[j], got.p_abstain[j]
                    hop_steps[i], hop_added[i], query_keys[i] = got.hop_steps[j], got.hop_added[j], got.query_keys[j]
                    hop_dropped[i] = got.hop_dropped[j]
                    gate_score[i] = got.gate_score[j] if got.gate_score else None
                    call_prob[i] = got.call_prob[j] if got.call_prob else None
                    if hidden is not None:
                        hidden[i], query[i] = got.think_hidden[j], got.think_query[j]
        return Generation(out, p_abstain, hop_steps, hop_added, query_keys, hop_dropped, gate_score, hidden, query,
                          call_prob, step_features)

    def answer_scored(self, questions: list[str], memories: list[list], *, max_new_tokens: int = 24,
                      abstain_threshold: float | None = None, fetch=None, fire=None, hop_place: str = "rebuild",
                      hop_max: int = 1, keep_think: bool = False, shuffle_query: bool = False,
                      reads_nothing: bool = False, record_think: bool = False,
                      record_call: bool = False, record_steps: int | None = None, preview=None) -> Generation:
        """`answer_batch` with each row's ``p_abstain`` beside its text, in the caller's order, and
        row A31's hop during the answer passed through to `ReaderModel.generate_scored`: ``fetch``
        and ``preview`` are called with indices into ``questions``, whatever batch a row was
        decoded in; with ``record_think`` the think step's state and query come back in the
        caller's order too, as do ``step_features`` with ``record_steps``, and ``call_prob``
        always does. A ``("rows", mask)`` or ``("at", steps)`` rule is in the caller's order."""
        if len(questions) != len(memories):
            raise ValueError(f"{len(questions)} questions against {len(memories)} memory lists")
        return self._run([Example("qa", list(m), q) for q, m in zip(questions, memories)], max_new_tokens,
                         abstain_threshold=abstain_threshold, fetch=fetch, fire=fire, hop_place=hop_place,
                         hop_max=hop_max, keep_think=keep_think, shuffle_query=shuffle_query,
                         reads_nothing=reads_nothing, record_think=record_think, record_call=record_call,
                         record_steps=record_steps, preview=preview)

    def answer_batch(self, questions: list[str], memories: list[list], *, max_new_tokens: int = 24,
                     abstain_threshold: float | None = None) -> list[str]:
        return self.answer_scored(questions, memories, max_new_tokens=max_new_tokens,
                                  abstain_threshold=abstain_threshold).texts

    def answer(self, question: str, memories: list[np.ndarray], *, max_new_tokens: int = 24,
               abstain_threshold: float | None = None) -> str:
        return self.answer_batch([question], [memories], max_new_tokens=max_new_tokens,
                                 abstain_threshold=abstain_threshold)[0]

    @property
    def has_query_head(self) -> bool:
        """Whether this checkpoint can emit a query. A reader trained before A12, or with
        ``--hop-weight 0``, cannot, and a caller wiring the hop into `system.Mind` asks here
        rather than catching an exception."""
        return self.model.query_head is not None

    @property
    def has_call_head(self) -> bool:
        """Whether this checkpoint can decide to call the memory (row A31's `CallHead`); asked by
        `system.Mind` before it lets a text reader make its own call (decision 46, shape T)."""
        return self.model.call_head is not None

    def query_batch(self, questions: list[str], memories: list[list]) -> np.ndarray:
        """``[N, d_key]`` float32 unit vectors: what each question asks the memory for *next*,
        having already read ``memories`` (oldest first, exactly as `answer_batch` takes them).

        This is A12's emitted query. It is a second recall's key and nothing else — no token is
        decoded to produce it and it is never read as words. Rows are batched by entry count and
        returned in the caller's order; a row's vector does not depend on what it was batched
        with, which `tests/test_mind_reader.py` pins.
        """
        if len(questions) != len(memories):
            raise ValueError(f"{len(questions)} questions against {len(memories)} memory lists")
        examples = [Example("hop", list(m), q) for q, m in zip(questions, memories)]
        out = np.zeros((len(examples), self.model.cfg.d_key), dtype=np.float32)
        order = sorted(range(len(examples)), key=lambda i: (len(examples[i].entries), i))
        with torch.inference_mode():
            for s in range(0, len(order), self.batch_size):
                idx = order[s:s + self.batch_size]
                got = self.model.query_vectors([examples[i] for i in idx]).float().cpu().numpy()
                for j, i in enumerate(idx):
                    out[i] = got[j]
        return out

    def query(self, question: str, memories: list) -> np.ndarray:
        """``[d_key]`` float32 unit vector for one question and what has been recalled for it."""
        return self.query_batch([question], [memories])[0]

    def reconstruct_batch(self, latents: list, *, max_new_tokens: int = 48) -> list[str]:
        return self._run([Example("ae", [z]) for z in latents], max_new_tokens).texts

    def reconstruct(self, latents: np.ndarray, *, max_new_tokens: int = 48) -> str:
        return self.reconstruct_batch([latents], max_new_tokens=max_new_tokens)[0]

    # ---- row A18: the slow store in weights ---------------------------------------------------

    def attach_slow_adapter(self, **kwargs):
        """Give this reader the consolidation adapter and return it (`consolidate.ConsolidationAdapter`).

        Called once, by `system.Mind` when it is built with ``consolidate_weights=True``, and
        refused a second time: two adapters under one name would mean half a model reading under
        one of them. Attaching changes no answer -- the pair starts at ``B = 0`` -- so a run that
        attaches one and never trains it answers every question exactly as it did before.
        """
        from .consolidate import ConsolidationAdapter  # the optimiser, and only here

        if self.slow is not None:
            raise RuntimeError("this reader already carries a consolidation adapter; a second one under the same "
                               "name would leave half the model reading under the other")
        if self.editor is not None:
            raise RuntimeError("this reader carries a closed-form edit store; the gradient pass and the edits are "
                               "alternatives (row A18, E1)")
        self.slow = ConsolidationAdapter(self.model, **kwargs)
        return self.slow

    def consolidate_step(self, texts: list[str], **kwargs) -> dict:
        """Row A18: train the consolidation adapter on these sentences and say what happened.

        The sentences are the memory's own reconstructions of what a sleep consolidated
        (`system.Mind.sleep`); the report is `consolidate.ConsolidationAdapter.train_on`'s.
        """
        if self.slow is None:
            raise RuntimeError("this reader has no consolidation adapter: call attach_slow_adapter() first "
                               "(system.Mind does it when it is built with consolidate_weights=True)")
        return self.slow.train_on(texts, **kwargs)

    def attach_editor(self, *, stats_dir, layers=None, method: str = "alphaedit", hparams: dict | None = None,
                      seed: int = 0):
        """Row A18, E1: give this reader the closed-form edit store and return it (`edit.Editor`).

        The covariance statistics are read from ``stats_dir`` (written by the stats stage of
        `scripts/edit_pilot.py`). Attaching installs nothing: until `install_edits` is called the
        slow view is the published base. Refused beside a gradient consolidation adapter, because
        the edits are solved against the base and a trained slow pair would change what that is.
        """
        from .edit import DEFAULT_LAYERS, Editor, load_stats  # torch, and only here

        if self.editor is not None:
            raise RuntimeError("this reader already carries an edit store")
        if self.slow is not None:
            raise RuntimeError("this reader carries a gradient consolidation adapter; closed-form edits and the "
                               "gradient pass are alternatives (row A18, E1)")
        C, meta = load_stats(stats_dir, list(layers or DEFAULT_LAYERS))
        m = self.model
        self.editor = Editor(m.lm, m.tok, C, bos_id=m.bos_id, eos_id=m.eos_id, method=method, hparams=hparams,
                             seed=seed, stats_meta=meta)
        return self.editor

    def install_edits(self, facts, *, method: str | None = None) -> dict:
        """Row A18, E1: re-solve the whole held fact set into the slow deltas (`edit.Editor.solve`)."""
        if self.editor is None:
            raise RuntimeError("this reader has no edit store: call attach_editor() first")
        return self.editor.solve(list(facts), method=method)

    def clear_edits(self) -> None:
        if self.editor is not None:
            self.editor.clear()

    def answer_closed_book(self, questions: list[str], *, adapter: bool = True,
                           max_new_tokens: int = 24) -> list[str]:
        """Row A18: these questions and nothing else -- no entry, no key, no recall.

        Two arms, and the whole of the row's readability is that they differ in one thing:

        * ``adapter=True`` is the row's own number, the published base under the consolidation
          adapter alone (`ReaderModel.adapter_only`). What comes back was learned at some sleep
          or was in the base model already;
        * ``adapter=False`` is the floor, the published base with every adapter switched off
          (`ReaderModel.adapters_off`). The same prompt, the same decode, the same tokens -- so
          whatever it answers, the difference between the two arms is the adapter.

        Neither arm can be handed an entry: both run with the memory inert, so `assemble` reads
        none whatever the examples carry. The ``read`` adapter contributes to neither, which is
        why this is not `answer_batch` with an empty list -- that would be the *reader* answering
        from no memory, which is a different floor and is already measured
        (`scripts/eval_mind.py`, ``closed_book``).
        """
        asked = [str(q) for q in questions]
        if not asked:
            return []
        if adapter and self.slow is None and self.editor is None:
            raise RuntimeError("closed book with the consolidation adapter was asked for and this reader has none: "
                               "answering with the bare base model instead would report row A18's number from row "
                               "A18's floor. Call attach_slow_adapter() first")
        examples = [Example("qa", [], q) for q in asked]
        with (self.model.adapter_only(SLOW) if adapter else self.model.adapters_off()):
            return self._run(examples, int(max_new_tokens)).texts


# --------------------------------------------------------------------------------------
# Checkpoint io
# --------------------------------------------------------------------------------------

def save_checkpoint(path: str | Path, model: ReaderModel, extra: dict | None = None) -> int:
    """Trainable tensors only, float16, beside a config of plain JSON types, so the file loads
    with ``weights_only=True`` and the base models come from their own ids. Written to a
    temporary name and moved, so a run killed mid-save leaves the previous file whole. Returns
    the size in bytes; the 50 MiB bound is checked **after** the file exists, so a run that
    trips it has lost nothing."""
    state = {}
    for name, p in model.trainable_state().items():
        half = p.to("cpu", torch.float16).contiguous()
        if not bool(torch.isfinite(half).all()):
            raise ValueError(f"{name} is not finite in float16; the checkpoint would not reproduce the model")
        state[name] = half
    config = model.cfg.to_json()
    config.update({"compressor": model.compressor.config() if model.compressor is not None else None,
                   "lm_compressor": model.lm_compressor.config() if model.lm_compressor is not None else None,
                   "kv_memory": model.kv.config() if model.kv is not None else None,
                   "gist": model.gist.config() if model.gist is not None else None,
                   "ced": model.ced.config() if model.ced is not None else None,
                   "query_head_config": model.query_head.config() if model.query_head is not None else None,
                   "d_lm": model.d_lm, "tokenizer": model.cfg.lm, "lora_layers": len(model.lora_paths),
                   "trainable": model.trainable_counts()})
    config.update(extra or {})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save({"format": CHECKPOINT_FORMAT, "config": config, "state": state}, str(tmp))
    os.replace(tmp, path)
    size = path.stat().st_size
    if size >= MAX_CHECKPOINT_BYTES:
        raise ValueError(f"{path} is {size / 2 ** 20:.1f} MiB, over the {MAX_CHECKPOINT_BYTES // 2 ** 20} MiB a committed "
                         "checkpoint may be. It has been written; lower --lora-r or narrow --lora-targets next time.")
    return size


def load_reader(path: str | Path, device: str | torch.device = "cpu", *, lm: nn.Module | None = None, tokenizer=None,
                backbone: Backbone | None = None, merge: bool | None = None, dtype: torch.dtype | None = None,
                batch_size: int = 16, cpu_weights: str = "float32") -> MindReader:
    """Rebuild everything a checkpoint names and return the reader (its ``.encoder`` is the
    matching encoder). ``lm``, ``tokenizer`` and ``backbone`` may be passed already built.

    ``merge`` folds the read adapter into the base weights; by default that happens on the CPU,
    where the base is float32 and the merge is exact, and not on a bf16 GPU model — **and never
    for an ``encoder_form="lm"`` checkpoint**, whose encoding pass runs on those same base
    weights under the other adapter (`merge_lora`). An explicit ``merge=True`` on such a
    checkpoint raises rather than quietly returning a reader whose encoder is wrong. An ``lm``
    that is a shared-base twin (row A54) refuses any merge, the default one included: build a
    text reader on another reader's base with `load_text_twin`, which passes ``merge=False``.

    ``cpu_weights`` is the other end of the same problem and is ``"float32"`` by default, so
    nothing about training or the laptop's evaluation changes: ``"float16"`` or ``"int8"`` shrinks
    the frozen base of every adapted layer (`quantize_dynamic_bases`, which carries the
    measurement that says float16 costs nothing and int8 costs a great deal). It excludes
    ``merge`` — a converted layer has no float32 weight to fold into.

    It also reads the base at **float16**, and that is not cosmetic. These weights are published
    in bfloat16, so `transformers` hands a bfloat16 model the memory-mapped file itself, with no
    copy — and then those 694 MB stay resident right through the conversion, beside the 629 MB
    being built, because the mapping is only dropped when its last tensor is. Asking for float16
    forces the copy up front, the mapping is released when loading returns, and the conversion
    runs against 200 MB less. Measured on this VPS: 2069 MB peak from bfloat16, 1868 MB from
    float16, the same answers out of both.
    """
    device = torch.device(device)
    if cpu_weights not in CPU_WEIGHTS:
        raise ValueError(f"cpu_weights must be one of {CPU_WEIGHTS}, got {cpu_weights!r}")
    if cpu_weights != "float32":
        if device.type != "cpu":
            raise ValueError(f"cpu_weights={cpu_weights!r} is a CPU inference path and device is {device}")
        if merge:
            raise ValueError(f"cpu_weights={cpu_weights!r} and merge are alternatives: a converted base has no "
                             "float32 weight left to fold the read adapter into. Pass one or the other.")
        merge = False
        if dtype is None and lm is None:
            dtype = torch.float16
    ckpt = read_checkpoint(path)
    cfg = ReaderConfig.from_json(ckpt["config"])
    model = ReaderModel.build(cfg, device, lm=lm, tokenizer=tokenizer, backbone=backbone, dtype=dtype)
    model.load_trainable_state(ckpt["state"])
    # The trainable tensors are in the model now and this is another 34 MiB of float16 at 360M,
    # held until the caller drops the reader. The config stays: `MindReader.info` is it.
    ckpt["state"] = {}
    model.eval()
    if merge if merge is not None else (device.type == "cpu" and not cfg.enc_r and not cfg.call_r):
        model.merge_lora()
    if cpu_weights != "float32":
        model.quantize_weights(cpu_weights)
    return MindReader(model, batch_size=batch_size, info=ckpt["config"])
