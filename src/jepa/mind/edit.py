"""Row A18, E1: sleep into weights by a closed-form edit (AlphaEdit, with MEMIT as the second arm).

The gradient pass at sleep (`consolidate.py`) taught an adapter to recite sentences and not to
answer about them (row A18, refuted 2026-09-24). This replaces it with the locate-then-edit
recipe: each consolidated fact becomes a (subject + relation prompt -> value) association, and
``down_proj`` at layers 4-8 gets a least-squares update that makes the key of the prompt's last
token produce the value's residual vector. No training pass, no loss over sentences.

Ported from the published algorithms, not from their code (EasyEdit and the AlphaEdit repository
pin conflicting library versions and cannot see `reader.LoRALinear`); the formulas and the
hyper-parameters are theirs (`memit`, `alphaedit` in `docs/research/papers.md`):

* **keys** ``k``: the input of ``down_proj`` at the prompt's last token, averaged over the prompt
  alone and five short model-sampled prefixes (MEMIT's context templates: ``"The"``,
  ``"Therefore"``, ``"Because"``, ``"I"``, ``"You"``, 10 tokens, top-k 5);
* **values**: a residual delta at the output of the **last** edited layer, optimised for
  ``v_steps`` Adam steps on MEMIT's objective (target NLL over the prefixed prompts + KL on
  ``"{subject} is a"`` + weight decay, norm clamped), then spread over the layers low to high,
  each layer taking ``1 / (layers left)`` of what is still missing (MEMIT's ``resid``);
* **MEMIT**: ``dW = R K^T (lambda C + K K^T)^-1``, ``C = E[k k^T]`` over generic text, float64;
* **AlphaEdit**: ``dW^T = (P K K^T + l2 I)^-1 P K R^T`` with ``P`` the projector onto the
  eigenvectors of ``C`` whose eigenvalue is below ``null_threshold`` (2e-2, the paper's absolute
  threshold on the second moment): the update is confined to directions generic text does not
  use, so preserved keys are left nearly where they were.

Hyper-parameters are AlphaEdit's ``hparams/AlphaEdit/Llama3-8B.json`` (fetched 2026-09-28):
layers 4-8, 25 steps at lr 0.1, weight decay 0.5, clamp 0.75, KL 0.0625, lambda 15000, l2 10,
threshold 2e-2. Qwen3-1.7B is a Llama-shaped 28-layer model; nothing here was tuned on it.

**Re-solved, not stacked.** `Editor.solve` clears every delta and solves the whole held fact set
against the unedited base each time, so a superseded fact is dropped by the caller removing it
and never has to be un-edited. This sidesteps the sequential decay `wise` measured for MEMIT
(0.04 at T=1000) at the price of a solve that grows with the held set.

**Where the edit lives.** Not in the base weights: each edited ``down_proj`` (a `LoRALinear`)
carries a dense ``slow_delta`` that applies only while the ``slow`` adapter is active
(`reader.LoRALinear.forward`), so closed book (`ReaderModel.adapter_only(SLOW)`) reads base +
edits, and a reading pass under ``read`` cannot see them.

Numpy-only at import (torch and `reader` are imported inside the functions that use them), so
`system.py` and the tests of the prompt table run on the system interpreter.
"""
from __future__ import annotations

import json
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence

DEFAULT_LAYERS = (4, 5, 6, 7, 8)
METHODS = ("alphaedit", "memit")
STATS_FORMAT = "jepa-edit-stats/1"
# AlphaEdit's Llama3-8B hparams, verbatim (see the module docstring). MEMIT's own solve uses the
# same value optimisation and lambda; only the solve differs.
HPARAMS = {"v_steps": 25, "v_lr": 0.1, "v_weight_decay": 0.5, "clamp_norm_factor": 0.75,
           "kl_factor": 0.0625, "mom2_update_weight": 15000.0, "l2": 10.0, "null_threshold": 2e-2,
           "n_context": 5, "context_len": 10}
CONTEXT_SEEDS = ("The", "Therefore", "Because", "I", "You")

# ----- the prompt table (frozen 2026-09-28, before any run) -------------------------------------
# One declarative prompt per told-world attribute (`told_bank.ATTRIBUTES`), ending where the value
# begins. ``{P}`` is the subject's possessive ("My", "My younger sister's", "Anna's"). The same
# table serves the template-assisted split (attribute from the generator) and the reader-derived
# one (attribute from the `attr` probe's argmax), so neither can be tuned against the other.
ATTR_PROMPTS: dict[str, str] = {
    "city": "{P} home city is", "hometown": "{P} hometown is",
    "country_visited": "{P} most recent trip abroad was to", "nationality": "{P} nationality is",
    "job": "{P} job is", "employer": "{P} employer is", "school": "{P} school was",
    "major": "{P} major was", "language": "{P} second language is",
    "fav_food": "{P} favourite food is", "fav_colour": "{P} favourite colour is",
    "fav_band": "{P} favourite band is", "fav_film": "{P} favourite film is",
    "fav_book": "{P} favourite book is", "fav_sport": "{P} favourite sport is",
    "team": "{P} football club is", "fav_drink": "{P} favourite drink is",
    "coffee_order": "{P} usual coffee order is", "cuisine": "{P} favourite cuisine is",
    "hobby": "{P} main hobby is", "instrument": "{P} instrument is", "pet_name": "{P} pet's name is",
    "pet_species": "{P} pet is a", "car": "{P} car is a", "allergy": "{P} allergy is",
    "birthday": "{P} birthday is", "age": "{P} age is", "shoe_size": "{P} shoe size is",
    "floor": "{P} flat is on the", "phone": "{P} phone is a", "name": "{P} name is",
    "wedding_year": "{P} wedding year is", "grad_year": "{P} graduation year is",
    "gym_day": "{P} gym day is", "wifi_password": "{P} wifi password is",
    "door_code": "{P} door code is", "parking_spot": "{P} parking spot is", "breed": "{P} breed is",
    "fav_toy": "{P} favourite toy is a", "fav_treat": "{P} favourite treat is",
}


def subject_phrase(subject_key: str) -> tuple[str, str]:
    """``(subject, possessive)`` for a told-world subject key (`data.Subject.key`): "speaker" is
    ("I", "My"), "relation:younger sister" ("My younger sister", "My younger sister's"), "pet:dog"
    likewise, "named:Anna" ("Anna", "Anna's")."""
    if subject_key == "speaker":
        return "I", "My"
    kind, _, rest = subject_key.partition(":")
    if not rest:
        raise ValueError(f"not a subject key: {subject_key!r}")
    if kind == "named":
        return rest, f"{rest}'s"
    if kind in ("relation", "pet"):
        return f"My {rest}", f"My {rest}'s"
    raise ValueError(f"unknown subject kind {kind!r} in {subject_key!r}")


@dataclass(frozen=True)
class Fact:
    """One edit request. ``key`` is its identity for supersession (a newer fact with the same key
    replaces the older one in the held set); ``prompt`` ends where ``value`` begins; ``subject``
    is what the KL prompt ``"{subject} is a"`` is built on; ``source`` is provenance only."""

    prompt: str
    value: str
    subject: str
    key: tuple = ()
    source: str = ""
    meta: dict = field(default_factory=dict, compare=False, hash=False)

    @property
    def kl_prompt(self) -> str:
        return f"{self.subject} am a" if self.subject == "I" else f"{self.subject} is a"


def told_fact(subject_key: str, attribute: str, value: str, *, source: str = "", split: str = "") -> Fact:
    """The fact the prompt table makes of a (subject, attribute, value) triple."""
    if attribute not in ATTR_PROMPTS:
        raise KeyError(f"attribute {attribute!r} has no prompt in ATTR_PROMPTS")
    subject, possessive = subject_phrase(subject_key)
    return Fact(prompt=ATTR_PROMPTS[attribute].format(P=possessive), value=str(value).strip(), subject=subject,
                key=(subject_key, attribute), source=source, meta={"split": split} if split else {})


# ----- the closed forms --------------------------------------------------------------------------


def null_projector(C, threshold: float):
    """``(P, n_null)``: the projector onto the eigenvectors of ``C`` (``[d, d]``, symmetric PSD)
    whose eigenvalue is below ``threshold``, and how many there are (AlphaEdit's ``get_project``;
    ``eigh`` because ``C`` is symmetric, which is what its SVD computes)."""
    import torch

    evals, evecs = torch.linalg.eigh(C.float())
    small = evecs[:, evals < float(threshold)]
    return small @ small.T, int(small.shape[1])


def memit_update(K, R, C, lam: float):
    """MEMIT's ``[d_out, d_in]`` update: ``R K^T (lam C + K K^T)^-1``, in float64 as MEMIT solves.
    ``K`` is ``[d_in, n]`` keys, ``R`` ``[d_out, n]`` residuals."""
    import torch

    K64, R64 = K.double(), R.double()
    adj = torch.linalg.solve(float(lam) * C.double() + K64 @ K64.T, K64)
    return (R64 @ adj.T).float()


def alphaedit_update(K, R, P, l2: float, cache=None):
    """AlphaEdit's ``[d_out, d_in]`` update: ``((P (K K^T + cache) + l2 I)^-1 P K R^T)^T``.
    ``cache`` is the sequential form's past keys; re-solving from the base passes None."""
    import torch

    Kf, Rf, Pf = K.float(), R.float(), P.float()
    A = Kf @ Kf.T
    if cache is not None:
        A = A + cache.float()
    eye = torch.eye(A.shape[0], dtype=A.dtype, device=A.device)
    return torch.linalg.solve(Pf @ A + float(l2) * eye, Pf @ Kf @ Rf.T).T


# ----- the model side ----------------------------------------------------------------------------


class _Stop(Exception):
    """Raised by a hook once the last layer anything reads has run: the rest of the forward is waste."""


def decoder_layers(lm):
    body = getattr(lm, lm.base_model_prefix, lm)
    layers = getattr(body, "layers", None)
    if layers is None:
        raise ValueError(f"{type(lm).__name__} has no decoder layers at .{lm.base_model_prefix}.layers")
    return layers


def down_proj(lm, i: int):
    from .reader import LoRALinear

    mod = decoder_layers(lm)[i].mlp.down_proj
    if not isinstance(mod, LoRALinear):
        raise TypeError(f"layer {i}'s down_proj is a {type(mod).__name__}, not a LoRALinear: the edit lives in its "
                        "slow_delta, so the reader must be loaded unmerged")
    return mod


def _hidden(out):
    return out[0] if isinstance(out, tuple) else out


def _padded(rows: list[list[int]], pad: int, device):
    import torch

    T = max(len(r) for r in rows)
    ids = torch.full((len(rows), T), int(pad), dtype=torch.long)
    mask = torch.zeros((len(rows), T), dtype=torch.long)
    for i, r in enumerate(rows):
        ids[i, :len(r)] = torch.tensor(r, dtype=torch.long)
        mask[i, :len(r)] = 1
    return ids.to(device), mask.to(device)


@contextmanager
def slow_view(lm):
    """Every adapted layer under the ``slow`` adapter and enabled, put back afterwards: base plus
    whatever ``slow_delta`` is installed (plus the slow LoRA pair, which `Editor` asserts is zero)."""
    from .reader import SLOW, LoRALinear, set_adapter, set_adapters_disabled

    was = set_adapters_disabled(lm, False)
    previous = set_adapter(lm, SLOW)
    try:
        yield lm
    finally:
        set_adapter(lm, previous)
        for module, flag in zip((m for m in lm.modules() if isinstance(m, LoRALinear)), was):
            module.disabled = flag


@contextmanager
def base_view(lm):
    """Every adapter off: the published base (the stats and the IKE ceiling are read here)."""
    from .reader import LoRALinear, set_adapters_disabled

    was = set_adapters_disabled(lm, True)
    try:
        yield lm
    finally:
        for module, flag in zip((m for m in lm.modules() if isinstance(m, LoRALinear)), was):
            module.disabled = flag


def collect_stats(lm, rows: Iterable[list[int]], layers: Sequence[int], *, max_tokens: int, batch: int = 8,
                  pad_id: int = 0, progress: Callable[[str], None] | None = None) -> tuple[dict, int]:
    """``({layer: E[k k^T]}, n_tokens)`` over token rows, adapters off, float32 sums on the model's
    device. The forward stops after the highest layer's ``down_proj`` (nothing above it is read)."""
    import torch

    layers = sorted(int(i) for i in layers)
    mods = {i: down_proj(lm, i) for i in layers}
    dev = next(lm.parameters()).device
    acc = {i: None for i in layers}
    state = {"mask": None}

    def hook_for(i):
        def pre(module, args):
            x = args[0]
            m = state["mask"].reshape(-1).bool()
            k = x.reshape(-1, x.shape[-1])[m].float()
            acc[i] = k.T @ k if acc[i] is None else acc[i].addmm_(k.T, k)
            if i == layers[-1]:
                raise _Stop
        return pre

    handles = [mods[i].register_forward_pre_hook(hook_for(i)) for i in layers]
    n, chunk, t0, said = 0, [], time.time(), 0
    try:
        with base_view(lm), torch.no_grad():
            def run(chunk):
                ids, mask = _padded(chunk, pad_id, dev)
                state["mask"] = mask
                try:
                    lm(input_ids=ids, attention_mask=mask)
                except _Stop:
                    pass
                return int(mask.sum())
            for row in rows:
                chunk.append(row)
                if len(chunk) == batch:
                    n += run(chunk)
                    chunk = []
                    if progress and n - said >= 100_000:
                        said = n
                        progress(f"  stats: {n:,} / {max_tokens:,} tokens, {time.time() - t0:.0f}s")
                if n >= max_tokens:
                    break
            if chunk and n < max_tokens:
                n += run(chunk)
    finally:
        for h in handles:
            h.remove()
    if n == 0:
        raise ValueError("no tokens were read; the covariance would be empty")
    return {i: (acc[i] / n).cpu() for i in layers}, n


def save_stats(stats_dir, C: dict, n_tokens: int, meta: dict) -> None:
    import torch

    d = Path(stats_dir).expanduser()
    d.mkdir(parents=True, exist_ok=True)
    for i, c in C.items():
        torch.save(c.contiguous(), d / f"L{i}.pt")
    (d / "meta.json").write_text(json.dumps({"format": STATS_FORMAT, "n_tokens": int(n_tokens),
                                             "layers": sorted(int(i) for i in C), **meta}, indent=1) + "\n")


def load_stats(stats_dir, layers: Sequence[int]) -> tuple[dict, dict]:
    import torch

    d = Path(stats_dir).expanduser()
    meta_path = d / "meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"{d} has no meta.json: run the covariance stage first")
    meta = json.loads(meta_path.read_text())
    if meta.get("format") != STATS_FORMAT:
        raise ValueError(f"{meta_path} is format {meta.get('format')!r}, not {STATS_FORMAT!r}")
    missing = [i for i in layers if int(i) not in meta.get("layers", [])]
    if missing:
        raise ValueError(f"{d} has no statistics for layer(s) {missing}")
    return {int(i): torch.load(d / f"L{int(i)}.pt", weights_only=True).float() for i in layers}, meta


class Editor:
    """The edit store of one reader: statistics, projectors, and the deltas it has installed.

    ``C`` maps layer -> ``E[k k^T]`` (``[d_ff, d_ff]``, CPU); ``method`` is the default solve.
    The projectors are built once here, on the model's device, and kept on the CPU.
    """

    def __init__(self, lm, tok, C: dict, *, bos_id: int, eos_id: int, method: str = "alphaedit",
                 hparams: dict | None = None, seed: int = 0, stats_meta: dict | None = None) -> None:
        import torch

        from .reader import SLOW, LoRALinear, add_adapter

        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, got {method!r}")
        self.lm, self.tok = lm, tok
        self.bos_id, self.eos_id = int(bos_id), int(eos_id)
        self.layers = sorted(int(i) for i in C)
        if not self.layers:
            raise ValueError("no layers to edit")
        self.method = method
        self.hp = {**HPARAMS, **(hparams or {})}
        self.seed = int(seed)
        self.stats_meta = dict(stats_meta or {})
        self.device = next(lm.parameters()).device
        self.mods = {i: down_proj(lm, i) for i in self.layers}
        # ``set_adapter(SLOW)`` needs the pair on every adapted layer. A rank-1 pair with B = 0
        # contributes exactly nothing, so where no consolidation adapter was attached this is it.
        if not all(m.has_adapter(SLOW) for m in lm.modules() if isinstance(m, LoRALinear)):
            add_adapter(lm, SLOW, 1, seed=self.seed)
        self.C = {i: C[i].float().cpu() for i in self.layers}
        self.P, self.n_null = {}, {}
        for i in self.layers:
            P, n_null = null_projector(self.C[i].to(self.device), self.hp["null_threshold"])
            self.P[i], self.n_null[i] = P.cpu(), n_null
        self._contexts: list[str] | None = None
        self._z: dict[tuple, object] = {}
        self.installed: list[Fact] = []
        self.last: dict = {}

    # ----- what it is ----------------------------------------------------------------------------

    @property
    def info(self) -> dict:
        return {"method": self.method, "layers": self.layers, "hparams": dict(self.hp),
                "null_dims": {str(i): self.n_null[i] for i in self.layers},
                "d_ff": int(next(iter(self.C.values())).shape[0]), "stats": self.stats_meta,
                "n_installed": len(self.installed)}

    # ----- installing ----------------------------------------------------------------------------

    def clear(self) -> None:
        for m in self.mods.values():
            m.slow_delta = None
        self.installed = []

    @contextmanager
    def _bare(self):
        """The unedited base under the slow view for the length of a block, whatever is installed:
        contexts and value targets are always read off the base, and the deltas come back after."""
        held = {i: m.slow_delta for i, m in self.mods.items()}
        for m in self.mods.values():
            m.slow_delta = None
        try:
            with slow_view(self.lm):
                yield
        finally:
            for i, m in self.mods.items():
                m.slow_delta = held[i]

    def _check_slow_pair_zero(self) -> None:
        from .reader import LoRALinear

        for m in self.lm.modules():
            if isinstance(m, LoRALinear) and m.slow_r and bool(m.slow_lora_B.detach().abs().sum() > 0):
                raise RuntimeError("the slow LoRA pair is not zero: the edits would be solved against base + a "
                                   "trained adapter, not the base. Edit and gradient consolidation are alternatives")

    # ----- prompts -------------------------------------------------------------------------------

    def _ids(self, text: str) -> list[int]:
        return list(self.tok(text, add_special_tokens=False)["input_ids"])

    def contexts(self) -> list[str]:
        """``[""] + n_context`` sampled prefixes, each ending ``". "`` (MEMIT's context templates),
        drawn once per editor from the base with a seeded generator, top-k 5."""
        import torch

        if self._contexts is not None:
            return self._contexts
        out = [""]
        g = torch.Generator(device="cpu").manual_seed(self.seed)
        with self._bare(), torch.no_grad():
            for j in range(int(self.hp["n_context"])):
                ids = [self.bos_id] + self._ids(CONTEXT_SEEDS[j % len(CONTEXT_SEEDS)])
                for _ in range(int(self.hp["context_len"])):
                    logits = self.lm(input_ids=torch.tensor([ids], device=self.device)).logits[0, -1].float()
                    top = torch.topk(logits, 5)
                    probs = torch.softmax(top.values, -1).cpu()
                    ids.append(int(top.indices[int(torch.multinomial(probs, 1, generator=g))]))
                text = self.tok.decode(ids[1:], skip_special_tokens=True).replace("{", " ").replace("}", " ")
                out.append(" ".join(text.split()) + ". ")
        self._contexts = out
        return out

    # ----- values (MEMIT's compute_z) ------------------------------------------------------------

    def target(self, fact: Fact):
        """The residual vector at the last edited layer's output, at the prompt's last token, that
        makes the base model say ``fact.value`` there. Computed on the base and cached by
        (prompt, value), so the mutant and the MEMIT arm reuse it."""
        import torch

        key = (fact.prompt, fact.value, fact.subject)
        if key in self._z:
            return self._z[key]
        hp, L = self.hp, self.layers[-1]
        tgt = self._ids(" " + fact.value)
        if not tgt:
            raise ValueError(f"value {fact.value!r} tokenises to nothing")
        rows, look, spans = [], [], []
        for ctx in self.contexts():
            p = [self.bos_id] + self._ids(ctx + fact.prompt)
            rows.append(p + tgt[:-1])
            look.append(len(p) - 1)
            spans.append(len(p) - 1)
        kl = [self.bos_id] + self._ids(fact.kl_prompt)
        rows.append(kl)
        look.append(len(kl) - 1)
        n_rw = len(rows) - 1
        ids, mask = _padded(rows, self.eos_id, self.device)
        B, T = ids.shape
        where = torch.zeros(B, T, 1, device=self.device)
        for b, pos in enumerate(look):
            where[b, pos] = 1.0
        labels = torch.full((n_rw, T), -100, dtype=torch.long, device=self.device)
        for b in range(n_rw):
            for j, t in enumerate(tgt):
                labels[b, spans[b] + j] = t
        d = self.lm.config.hidden_size
        delta = torch.zeros(d, device=self.device, dtype=torch.float32, requires_grad=True)
        state = {"init": None}

        def edit_out(module, args, out):
            h = _hidden(out)
            if state["init"] is None:
                state["init"] = h[0, look[0]].detach().float().clone()
            h2 = h + (where * delta).to(h.dtype)
            return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2

        handle = decoder_layers(self.lm)[L].register_forward_hook(edit_out)
        opt = torch.optim.Adam([delta], lr=float(hp["v_lr"]))
        kl_init, losses = None, []
        try:
            with self._bare(), torch.enable_grad():
                for it in range(int(hp["v_steps"])):
                    opt.zero_grad()
                    logits = self.lm(input_ids=ids, attention_mask=mask).logits
                    kl_logp = torch.log_softmax(logits[n_rw, look[n_rw]].float(), -1)[None]
                    if kl_init is None:
                        kl_init = kl_logp.detach().clone()
                    logp = torch.log_softmax(logits[:n_rw].float(), -1)
                    gold = torch.gather(logp, 2, labels.clamp(min=0)[..., None])[..., 0]
                    m = (labels != -100).float()
                    nll = (-(gold * m).sum(1) / len(tgt)).mean()
                    kl_loss = float(hp["kl_factor"]) * torch.nn.functional.kl_div(
                        kl_init, kl_logp, log_target=True, reduction="batchmean")
                    wd = float(hp["v_weight_decay"]) * (delta.norm() / state["init"].norm() ** 2)
                    loss = nll + kl_loss + wd
                    losses.append(round(float(loss.detach()), 4))
                    if losses[-1] < 5e-2 or it == int(hp["v_steps"]) - 1:
                        break
                    loss.backward()
                    opt.step()
                    max_norm = float(hp["clamp_norm_factor"]) * state["init"].norm()
                    with torch.no_grad():
                        if delta.norm() > max_norm:
                            delta.mul_(max_norm / delta.norm())
        finally:
            handle.remove()
        z = (state["init"] + delta.detach()).float()
        self._z[key] = z
        self.last.setdefault("z_losses", []).append(losses)
        return z

    # ----- keys ----------------------------------------------------------------------------------

    def _read(self, facts: Sequence[Fact], layer: int, *, batch: int = 32):
        """``(K [d_ff, n] averaged over contexts, Z [d, n] at the last layer's output for the bare
        prompt)`` under the current deltas."""
        import torch

        ctxs = self.contexts()
        rows, look, owner, bare = [], [], [], []
        for f_i, f in enumerate(facts):
            for c_i, ctx in enumerate(ctxs):
                p = [self.bos_id] + self._ids(ctx + f.prompt)
                rows.append(p)
                look.append(len(p) - 1)
                owner.append(f_i)
                bare.append(c_i == 0)
        L = self.layers[-1]
        mod = self.mods[layer]
        d_ff = mod.base.in_features
        K = torch.zeros(len(facts), d_ff, dtype=torch.float32, device=self.device)
        Z = torch.zeros(len(facts), self.lm.config.hidden_size, dtype=torch.float32, device=self.device)
        cur = {}

        def pre(module, args):
            cur["k"] = args[0]

        def post(module, args, out):
            cur["h"] = _hidden(out)
            raise _Stop

        h1 = mod.register_forward_pre_hook(pre)
        h2 = decoder_layers(self.lm)[L].register_forward_hook(post)
        try:
            with slow_view(self.lm), torch.no_grad():
                for s in range(0, len(rows), batch):
                    ids, mask = _padded(rows[s:s + batch], self.eos_id, self.device)
                    try:
                        self.lm(input_ids=ids, attention_mask=mask)
                    except _Stop:
                        pass
                    for j in range(ids.shape[0]):
                        r = s + j
                        K[owner[r]] += cur["k"][j, look[r]].float()
                        if bare[r]:
                            Z[owner[r]] = cur["h"][j, look[r]].float()
        finally:
            h1.remove()
            h2.remove()
        return (K / len(ctxs)).T, Z.T

    # ----- the solve -----------------------------------------------------------------------------

    def solve(self, facts: Sequence[Fact], *, method: str | None = None) -> dict:
        """Clear every delta, then write ``facts`` into layers ``self.layers`` against the base.
        Returns what it did: per-layer update norms, the value error before and after."""
        import torch

        method = method or self.method
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, got {method!r}")
        t0 = time.time()
        self._check_slow_pair_zero()
        self.clear()
        facts = list(facts)
        report = {"method": method, "n_facts": len(facts), "layers": {}}
        prompts = [f.prompt for f in facts]
        report["conflicting_prompts"] = sum(1 for p in set(prompts)
                                            if len({f.value for f in facts if f.prompt == p}) > 1)
        if not facts:
            report["seconds"] = round(time.time() - t0, 2)
            self.last = report
            return report
        self.last = {}
        zs = torch.stack([self.target(f).to(self.device) for f in facts], 1)          # [d, n]
        for n_i, layer in enumerate(self.layers):
            K, cur = self._read(facts, layer)
            R = (zs - cur) / (len(self.layers) - n_i)
            if n_i == 0:
                report["z_error_before"] = float(torch.linalg.norm(zs - cur, dim=0).mean())
            if method == "memit":
                # float64 as MEMIT solves, on the CPU: a [6144, 6144] double system is 300 MB a copy,
                # which a 6 GB card holding the reader has no room for.
                upd = memit_update(K.cpu(), R.cpu(), self.C[layer], self.hp["mom2_update_weight"]).to(self.device)
            else:
                upd = alphaedit_update(K, R, self.P[layer].to(self.device), self.hp["l2"])
            self.mods[layer].slow_delta = upd.float().contiguous()
            report["layers"][str(layer)] = {"upd_norm": round(float(upd.norm()), 4),
                                            "w_norm": round(float(self.mods[layer].base.weight.float().norm()), 2)}
        _, after = self._read(facts, self.layers[-1])
        report["z_error_after"] = float(torch.linalg.norm(zs - after, dim=0).mean())
        report["z_losses_first_last"] = [(l[0], l[-1]) for l in self.last.get("z_losses", [])][:50]
        report["seconds"] = round(time.time() - t0, 2)
        self.installed = facts
        self.last = report
        return report

    # ----- reading back --------------------------------------------------------------------------

    def greedy(self, prompts: Sequence[list[int]], max_new_tokens: int) -> list[str]:
        """Greedy continuations of token-id prompts under whatever view the caller set, one row at
        a time (these prompts are short; no cache, no padding to get wrong)."""
        import torch

        out = []
        with torch.no_grad():
            for p in prompts:
                ids = list(p)
                new = []
                for _ in range(int(max_new_tokens)):
                    nxt = int(self.lm(input_ids=torch.tensor([ids], device=self.device)).logits[0, -1].argmax())
                    if nxt == self.eos_id:
                        break
                    ids.append(nxt)
                    new.append(nxt)
                out.append(self.tok.decode(new, skip_special_tokens=True).strip())
        return out

    def complete(self, facts: Sequence[Fact], *, edited: bool = True, extra_tokens: int = 3) -> list[str]:
        """What the model says after each fact's bare prompt: under the slow view (base + the
        installed deltas) or with every adapter off (the base)."""
        rows = [[self.bos_id] + self._ids(f.prompt) for f in facts]
        n = max((len(self._ids(" " + f.value)) for f in facts), default=1) + int(extra_tokens)
        with (slow_view(self.lm) if edited else base_view(self.lm)):
            return self.greedy(rows, n)


__all__ = ["ATTR_PROMPTS", "DEFAULT_LAYERS", "Editor", "Fact", "HPARAMS", "METHODS", "alphaedit_update",
           "base_view", "collect_stats", "decoder_layers", "down_proj", "load_stats", "memit_update",
           "null_projector", "save_stats", "slow_view", "subject_phrase", "told_fact"]
