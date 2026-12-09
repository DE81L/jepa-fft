"""Row A18: what a sleep consolidated, trained into a third adapter, so it can be answered
with no recall at all.

The memory already has two stores: a fast buffer and a slow one, both of vectors, both read by
retrieval. This is the third, and it is not a store of vectors -- it is the reader's own weights.
At every sleep the entries that were just consolidated are reconstructed to sentences by the
reader (`system.Mind.sleep`) and a small LoRA adapter takes a few gradient steps of plain
next-token prediction on those sentences. Asked afterwards with the memory switched off entirely,
the model answers some of them out of the adapter. That is decision 24's "what can be ours next":
the two-store idea of CLS-ER in weight space, measured against a closed-book floor.

Three things about it are load-bearing, and each is here rather than in a comment on the run:

* **It trains on statements, never on questions.** The sentences are the reader's
  reconstructions of stored latents; no evaluation question is ever in the text handed to
  `ConsolidationAdapter.train_on`. `scripts/eval_mind.py` counts that per episode and writes the
  count into its artefact (``questions_in_training_text``), because "we did not train on the
  questions" is a claim and not a design note, and a claim with no field cannot be checked.
* **Only the third adapter moves.** The base is frozen (it was frozen by `reader.apply_lora`
  before this module existed), and the ``read`` and ``enc`` pairs have their gradient switched
  off for the length of the step and switched back exactly as they were. Nothing that a reading
  pass uses is in the optimiser.
* **A reading pass cannot see it anyway.** `reader.LoRALinear` applies exactly one adapter at a
  time, so the slow pair contributes nothing at ``active="read"``. Rows A1-A5 therefore cannot
  move by training this, by construction -- the closing run re-measures them with the adapter
  attached and trained, and they must come back *identical*, not merely within their intervals.

The recipe, stated because a number produced by it has to be read with it:

* rank 8 over the reader's own LoRA targets (`reader.LORA_TARGETS`), alpha 16 -- the same shape
  as the reader's ``read`` adapter, so the slow store has the capacity the reading adapter has
  and no more. On Qwen2.5-1.5B-Instruct that is **9.2 M float32 parameters**, 0.6% of the base,
  37 MB of weights and 74 MB of Adam moments, none of which is ever written to a checkpoint.
* AdamW, weight decay 0, gradient clipping at 1.0, **one optimiser for the whole session**: the
  moments carry across sleeps, because a sleep is one small pass of a continuing training run
  and not a fresh one.
* the sentences of one sleep in micro-batches of 4, each truncated to 48 tokens, accumulated into
  one step and repeated ``steps`` times. The micro-batch is what keeps a 1.5B backward inside
  6 GB beside the reader's own weights; the truncation is what keeps a runaway reconstruction
  from costing a batch.

This module sits on the torch side of the system, beside `reader.py`, which it imports for the
adapter's name and for `add_adapter`; importing it therefore imports torch. That is why nothing
on the numpy side names it: `system.Mind` reaches the adapter through the reader's own methods
(`reader.MindReader.attach_slow_adapter`, ``consolidate_step``, ``answer_closed_book``) and never
through this file, so `system.py` stays importable on an interpreter with no torch, as it has
always been. Inside this module torch is still imported inside the functions that use it, as the
rest of the package does.
"""
from __future__ import annotations

from contextlib import contextmanager

from .reader import SLOW, add_adapter

# The adapter's shape. Rank and alpha match the reader's own ``read`` adapter on the shipped
# checkpoint (`configs/reader-full-qwen.json`: ``--lora-r 8``), which is the smallest defensible
# choice: the slow store gets the capacity the reading adapter has, and a difference between the
# two would be a free parameter nobody measured.
DEFAULT_RANK = 8
DEFAULT_ALPHA = 16.0
# The pass. Eight steps over the ~25 sentences an episode consolidates is six to twelve seconds
# of a 3060, which is what keeps the closing suite at 150 episodes inside an hour
# (`configs/e2e-qwen-sleep-weights.json` carries the arithmetic and where each term came from).
DEFAULT_STEPS = 8
DEFAULT_LR = 2e-4
# What fits: four sentences of at most 48 tokens per backward. The logits of one micro-batch are
# [4, 48, 151936] and are upcast to float32 by the loss, which is 117 MB; eight would be 234 MB
# on a card that is already holding 3.1 GB of reader.
DEFAULT_MICRO_BATCH = 4
DEFAULT_MAX_TOKENS = 48


class ConsolidationAdapter:
    """The third LoRA adapter over a loaded reader, and the optimiser that moves it.

    Built once per session, by `reader.MindReader.attach_slow_adapter`, which `system.Mind` calls
    when it is told to consolidate into weights. Attaching changes nothing any adapter answers --
    every ``B`` starts at zero -- so a reader that has one and never trains it is the reader it
    was.

    ``trained_steps`` and ``trained_texts`` are what an artefact is read with: a closed-book
    number from an adapter that took no step is the floor's number wearing the row's name, and
    `scripts/eval_mind.py` refuses to call the row readable without them.
    """

    def __init__(self, model, *, rank: int = DEFAULT_RANK, alpha: float = DEFAULT_ALPHA,
                 lr: float = DEFAULT_LR, micro_batch: int = DEFAULT_MICRO_BATCH,
                 max_tokens: int = DEFAULT_MAX_TOKENS, seed: int = 0) -> None:
        if int(rank) < 1:
            raise ValueError(f"the consolidation adapter's rank must be at least 1, got {rank}")
        if float(lr) <= 0:
            raise ValueError(f"the consolidation adapter's learning rate must be positive, got {lr}")
        if int(micro_batch) < 1 or int(max_tokens) < 1:
            raise ValueError(f"micro_batch and max_tokens must be at least 1, got {micro_batch} and {max_tokens}")
        self.model = model
        self.rank, self.alpha, self.lr = int(rank), float(alpha), float(lr)
        self.micro_batch, self.max_tokens = int(micro_batch), int(max_tokens)
        self.seed = int(seed)
        self.paths = add_adapter(model.lm, SLOW, self.rank, self.alpha, seed=self.seed)
        self.params = [p for name, p in model.lm.named_parameters() if f".{SLOW}_lora_" in name]
        if not self.params:
            raise RuntimeError(f"no {SLOW!r} parameter was created on {type(model).__name__}; there is nothing to train")
        self.n_params = sum(p.numel() for p in self.params)
        self.trained_steps = 0
        self.trained_texts = 0
        self.trained_sleeps = 0
        self._opt = None

    # ----- what it is ---------------------------------------------------------------------------

    @property
    def info(self) -> dict:
        """Everything a reader of an artefact needs to know it was this adapter and this recipe."""
        return {"adapter": SLOW, "rank": self.rank, "alpha": self.alpha, "lr": self.lr,
                "micro_batch": self.micro_batch, "max_tokens": self.max_tokens, "seed": self.seed,
                "n_layers": len(self.paths), "n_params": self.n_params,
                "trained_steps": self.trained_steps, "trained_texts": self.trained_texts,
                "trained_sleeps": self.trained_sleeps}

    # ----- training ----------------------------------------------------------------------------

    def train_on(self, texts: list[str], *, steps: int = DEFAULT_STEPS, lr: float | None = None) -> dict:
        """A few gradient steps of next-token prediction on ``texts``, and a report.

        Plain language modelling and nothing else: ``[BOS] sentence``, every token of the sentence
        its own target. No question, no answer cue, no memory -- the adapter is being taught what
        the system was told, not how to answer.

        The report carries the loss **before and after**, measured on the same sentences under
        ``no_grad`` and in the same order, because a training pass whose loss did not fall did
        nothing and an artefact that only said "8 steps" could not tell the difference.
        """
        import torch

        said = [t for t in (str(x).strip() for x in texts) if t]
        report = {"n_texts": len(said), "n_given": len(texts), "steps": 0, "lr": self.lr if lr is None else float(lr),
                  "loss_before": None, "loss_after": None, "n_tokens": 0, "texts": said}
        if not said or int(steps) < 1:
            return report
        batches = self._batches(said)
        report["n_tokens"] = int(sum(n for *_, n in batches))   # target positions, not characters
        if not report["n_tokens"]:
            return report
        was_training = self.model.training
        self.model.eval()   # dropout in the adapters would make one step depend on the last
        try:
            with self.model.adapter_only(SLOW), self._only_slow_trains():
                report["loss_before"] = self._loss(batches)
                opt = self._optimizer(lr)
                total = float(sum(n for *_, n in batches))
                for _ in range(int(steps)):
                    opt.zero_grad(set_to_none=True)
                    for ids, mask, labels, n in batches:
                        # Under the model's own autocast, and for the reason `reader.LoRALinear`
                        # gives: the adapters are float32 over a bf16 base, and without autocast
                        # every layer input is copied to float32 and kept for the backward --
                        # seven times a block, twenty-eight blocks, on a 6 GB card. The backward
                        # is outside the block, as torch asks.
                        with self.model._autocast():
                            # Weighted by the micro-batch's own live tokens, so accumulating is
                            # the step the whole sleep would have taken in one backward.
                            loss = self.model.lm(input_ids=ids, attention_mask=mask, labels=labels,
                                                 use_cache=False).loss * (n / total)
                        loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.params, 1.0)
                    opt.step()
                    self.trained_steps += 1
                    report["steps"] += 1
                report["loss_after"] = self._loss(batches)
        finally:
            if was_training:
                self.model.train()
        self.trained_texts += len(said)
        self.trained_sleeps += 1
        return report

    def _optimizer(self, lr: float | None):
        """One AdamW for the session, built at the first sleep. The moments carry across sleeps
        because the sleeps are one continuing pass over what the memory keeps deciding to keep."""
        import torch

        if self._opt is None:
            self._opt = torch.optim.AdamW(self.params, lr=self.lr, weight_decay=0.0)
        if lr is not None:
            for group in self._opt.param_groups:
                group["lr"] = float(lr)
        return self._opt

    @contextmanager
    def _only_slow_trains(self):
        """Every parameter of the language model frozen but this adapter's, restored exactly.

        The base was frozen when the LoRA was applied and the ``read`` and ``enc`` pairs were not,
        because a training run trains them. Here they must not move and must not even have a
        gradient: `tests/test_consolidate.py` compares the tensors before and after, which is the
        check that says this is a third store and not a second training run.
        """
        was = [(p, p.requires_grad) for p in self.model.lm.parameters()]
        mine = {id(p) for p in self.params}
        try:
            for p, _ in was:
                p.requires_grad_(id(p) in mine)
            yield
        finally:
            for p, flag in was:
                p.requires_grad_(flag)
            for p in self.params:
                p.grad = None

    def _batches(self, texts: list[str]) -> list[tuple]:
        """``(input_ids, attention_mask, labels, live tokens)`` per micro-batch, built once.

        Right-padded, with the pad positions masked out of the attention **and** labelled -100 so
        they are out of the loss; the language model's own ``labels`` path does the shift, which
        is the definition of next-token prediction and not this module's to restate.
        """
        import torch

        model = self.model
        rows = [[model.bos_id] + ids[: self.max_tokens] for ids in model._ids(texts)]
        rows = [r for r in rows if len(r) > 1]   # a sentence that tokenised to nothing has no target
        out = []
        for s in range(0, len(rows), self.micro_batch):
            chunk = rows[s: s + self.micro_batch]
            width = max(len(r) for r in chunk)
            ids = torch.full((len(chunk), width), model.eos_id, dtype=torch.long, device=model.device)
            mask = torch.zeros((len(chunk), width), dtype=torch.long, device=model.device)
            labels = torch.full((len(chunk), width), -100, dtype=torch.long, device=model.device)
            for i, row in enumerate(chunk):
                ids[i, : len(row)] = torch.tensor(row, dtype=torch.long, device=model.device)
                mask[i, : len(row)] = 1
                labels[i, : len(row)] = ids[i, : len(row)]
            # The BOS is a prompt and not a target, and a shifted loss drops the last position
            # anyway; both are handled by the model's own shift, so only the padding is masked.
            # The count is of **target** positions, one fewer than live tokens per row, because
            # that is what the model's loss averages over and what the weights below must weight.
            out.append((ids, mask, labels, int(mask.sum().item()) - len(chunk)))
        return out

    def _loss(self, batches: list[tuple]) -> float:
        """The mean next-token loss over these sentences, with no gradient: what ``train_on``
        reports before and after so that a pass that did nothing says so."""
        import torch

        total = float(sum(n for *_, n in batches))
        with torch.no_grad(), self.model._autocast():
            got = sum(float(self.model.lm(input_ids=ids, attention_mask=mask, labels=labels,
                                          use_cache=False).loss) * (n / total)
                      for ids, mask, labels, n in batches)
        return round(float(got), 6)


def consolidate_step(reader, texts: list[str], *, steps: int = DEFAULT_STEPS, lr: float | None = None,
                     **kwargs) -> dict:
    """Train ``reader``'s consolidation adapter on ``texts`` and return the report (row A18).

    The function form, for a caller that has a reader and a list of sentences and does not want
    to know where the adapter lives: it attaches one if the reader has none -- with ``**kwargs``
    as the recipe, which is then the recipe for the session -- and trains it. `system.Mind`
    attaches at construction instead, so that a closed-book question asked *before* the first
    sleep is asked of an adapter that exists and has learned nothing, which is row A18's floor.
    """
    if getattr(reader, "slow", None) is None:
        reader.attach_slow_adapter(**kwargs)
    elif kwargs:
        raise ValueError(f"this reader already has a consolidation adapter, so {sorted(kwargs)} would be ignored; "
                         "the recipe is fixed when the adapter is attached")
    return reader.slow.train_on(texts, steps=steps, lr=lr)


__all__ = ["DEFAULT_ALPHA", "DEFAULT_LR", "DEFAULT_MAX_TOKENS", "DEFAULT_MICRO_BATCH", "DEFAULT_RANK",
           "DEFAULT_STEPS", "SLOW", "ConsolidationAdapter", "consolidate_step"]
