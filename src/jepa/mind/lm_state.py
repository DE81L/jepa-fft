"""The reader's own language model's state as a feature: one adapters-off decoder forward, pooled.

Two rows read a decision off Qwen3-1.7B's hidden states instead of the 384-d encoder key: row A35, the
write gate (`scripts/a35_probe.py`), and row A33 routing v4, the self route (`scripts/self_route_probe.py`
fits it; `system.Mind` reads it at ``self_route="v4"``). Both read the same thing: one layer's states of
the reader's own language model with every adapter off (`reader.ReaderModel.adapters_off`, the published
model, no memory), either pooled over the real tokens or read at the last one, of either the plain line or
the line inside one fixed question through the chat template with thinking off. This module is that one
implementation. A head is fitted on what the probe computed here and scored at run time on what the system
computes here, so the two cannot drift apart: a second copy that pooled or padded differently would move a
score across a cut chosen on the first.

The probes' grid is ``INPUTS x LAYERS x POOLS`` (A35 K0's), and a configuration is named
``"<input>/L<layer>/<pool>"`` (`config_name`, `parse_config`).

Row A45 v2's first gate reads no state but the model's own next-token decision, from the same forward:
`first_token_margin`, the margin of one token at the first generated position of a rendered prompt.

Numpy at import; torch only inside `pool` and `features`, so the system interpreter can import it.
"""
from __future__ import annotations

import time

import numpy as np

LAYERS = (7, 14, 21, 28)
POOLS = ("last", "mean")
INPUTS = ("plain", "prompted")


def config_name(inp: str, layer: int, how: str) -> str:
    return f"{inp}/L{layer}/{how}"


def parse_config(name) -> tuple[str, int, str]:
    """``"prompted/L28/mean"`` as ``("prompted", 28, "mean")``, `config_name`'s inverse. Refused outside the
    probes' grid: a head names the configuration it was fitted on, and one no probe measured is not a head
    anything here can compute the feature of."""
    parts = name.split("/") if isinstance(name, str) else []
    if len(parts) == 3:
        inp, layer, how = parts
        if (inp in INPUTS and how in POOLS and layer.startswith("L") and layer[1:].isdigit()
                and int(layer[1:]) in LAYERS):
            return inp, int(layer[1:]), how
    raise ValueError(f"not a probe configuration: {name!r} (one of {'/'.join(INPUTS)} x L{LAYERS} x "
                     f"{'/'.join(POOLS)}, as 'prompted/L28/mean')")


def pool(hidden, mask, how: str):
    """``[batch, d]`` from one layer's ``[batch, seq, d]`` states: the last real token (the batch is
    left-padded, so it is the last position, which is checked) or the masked mean."""
    if how == "last":
        if not bool(mask[:, -1].all()):
            raise ValueError("last-token pooling needs left padding: a row's last position is padding")
        return hidden[:, -1, :]
    if how == "mean":
        m = mask.unsqueeze(-1).to(hidden.dtype)
        return (hidden * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
    raise ValueError(f"pooling is one of {POOLS}, got {how!r}")


def features(model, texts: list[str], *, prompted: bool, layers, batch: int, max_len: int,
             prompt: str | None = None, yes: int | None = None, no: int | None = None, pools=POOLS,
             progress=None):
    """Pooled states ``{(layer, pool): [n, d]}`` (float32) for the texts, and the Yes-minus-No logit at the
    last position when the input is prompted and both answer tokens are given (else None).

    ``model`` is a `reader.ReaderModel` (or anything with its ``tok``, ``lm`` and ``adapters_off``).
    ``prompt`` is the question a prompted input asks, ``{text}`` standing for the line; it goes through the
    tokenizer's chat template with the generation prompt and thinking off. The texts are read ``batch`` at
    a time, left-padded and cut at ``max_len`` tokens, in the order given: the same texts in other batches
    pad differently, which moves a state at the precision of the forward, so a run that has to reproduce
    a fitted head reads them as the fit did. ``progress(done, total, seconds)`` is called every 25 batches.

    The decoder alone gives the states, and the output head runs on the last position only, where the
    answer logit is read: a full forward computes the logits of every position over the 151,936-word
    vocabulary (32 x 160 x 151,936 at batch 32), which is what ran A35 K0's first attempt out of the 6 GB
    card. The tokenizer is left-padded with a pad token, as the reader's self bridge already sets it
    (`bridge.TextBridge.from_reader`)."""
    if prompted and prompt is None:
        raise ValueError("a prompted input needs the prompt it asks ('{text}' stands for the line)")
    import torch

    margin_wanted = prompted and yes is not None and no is not None
    tok, lm = model.tok, model.lm
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    out = {(layer, how): [] for layer in layers for how in pools}
    margin: list[np.ndarray] = []
    t0 = time.time()
    decoder, head = getattr(lm, "model", None), getattr(lm, "lm_head", None)
    if decoder is None or head is None:
        raise TypeError(f"{type(lm).__name__} has no .model/.lm_head; the probe reads a causal LM's decoder and head")
    with model.adapters_off(), torch.no_grad():
        for s in range(0, len(texts), batch):
            chunk = texts[s:s + batch]
            if prompted:
                chunk = [tok.apply_chat_template([{"role": "user", "content": prompt.format(text=t)}], tokenize=False,
                                                 add_generation_prompt=True, enable_thinking=False) for t in chunk]
            enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=max_len,
                      add_special_tokens=False).to(lm.device)
            got = decoder(**enc, output_hidden_states=True)
            for layer in layers:
                h = got.hidden_states[layer].float()
                for how in pools:
                    out[(layer, how)].append(pool(h, enc["attention_mask"], how).cpu().numpy())
            if margin_wanted:
                last = head(got.last_hidden_state[:, -1, :]).float()
                margin.append((last[:, yes] - last[:, no]).cpu().numpy())
            if progress is not None and (s // batch) % 25 == 0:
                progress(min(s + batch, len(texts)), len(texts), time.time() - t0)
    feats = {k: np.concatenate(v).astype(np.float32) for k, v in out.items()}
    return feats, (np.concatenate(margin) if margin_wanted else None)


def first_token_margin(model, prompt: str, token_id: int) -> float:
    """log P(``token_id``) - log(1 - P(``token_id``)) at the first position after ``prompt``, which is already rendered
    (the chat template wrote everything the model wants in front, so no special token is added): row A45 v2's first
    gate (`bridge.TextBridge.call_margin`). One text, unpadded; the decoder's states and the output head on the last
    position only, as `features` reads its answer logit, with every adapter off. Computed as the token's logit less the
    log-sum-exp of every other logit: the same quantity without forming 1 - P, which rounds to nothing near 1."""
    import torch

    tok, lm = model.tok, model.lm
    decoder, head = getattr(lm, "model", None), getattr(lm, "lm_head", None)
    if decoder is None or head is None:
        raise TypeError(f"{type(lm).__name__} has no .model/.lm_head; the margin reads a causal LM's decoder and head")
    token_id = int(token_id)
    with model.adapters_off(), torch.no_grad():
        enc = tok([prompt], return_tensors="pt", add_special_tokens=False).to(lm.device)
        got = decoder(**enc, use_cache=False)
        logits = head(got.last_hidden_state[:, -1, :]).float()[0]
    if not 0 <= token_id < int(logits.shape[0]):
        raise ValueError(f"token {token_id} is outside the model's {int(logits.shape[0])} logits")
    others = torch.cat([logits[:token_id], logits[token_id + 1:]])
    return float(logits[token_id] - torch.logsumexp(others, dim=0))


__all__ = ["INPUTS", "LAYERS", "POOLS", "config_name", "features", "first_token_margin", "parse_config", "pool"]
