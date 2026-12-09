#!/usr/bin/env python3
"""Did the two LoRA adapters cost the reader its general ability? The published base model and
the adapted one, on four standard held-out sets, with the **paired** difference between them.

    .venv/bin/python scripts/bench_general.py --ckpt checkpoints/mind-reader-qwen.pt \\
        --json docs/log/bench-general-qwen.json --md docs/log/bench-general-qwen.md --device cuda

The reader is a published instruct model plus two adapters (`src/jepa/mind/reader.py`), trained
only on memory question-answering: SQuAD, HotpotQA dev, bAbI and a generated told world
(`docs/log/mind-data-conv-manifest.json`). Adapters are a low-rank *addition* to every attention
and MLP projection, and nothing about that addition is confined to the task it was trained on.
So the question a user asks -- "did it get better at things, or worse?" -- is a question about
the model outside its training distribution, and this script is the only place it is answered.

**Two arms on one loaded checkpoint, never two loads.** A second copy of a 1.5B model does not
fit on the laptop's 6 GB card beside the first, and it is not needed:

    base        ``ReaderModel.adapters_off()``: every `LoRALinear` contributes nothing, so the
                forward pass is the published instruct model's, weight for weight. Decision 20.
    adapted     the adapters on, under the ``read`` adapter, and no memory entry anywhere.

**There is no third arm**, and that is a fact about this codebase rather than a choice. "Adapters
on with an empty memory" and "adapters on" are the same forward pass: `ReaderModel.assemble`
builds a soft token or a KV-prefix slot per *entry*, so with zero entries it emits no soft token,
no separator and no prefix, and `_prefix` returns no cache at all. Nothing else in the model
reads the memory. An `adapted_empty_memory` arm would therefore be `adapted` run twice, and this
script runs the language model on plain token ids anyway -- exactly the sequence `assemble`
would build for zero entries, minus the reader's own ``Question:``/``Answer:`` scaffolding, which
is a prompt and not a memory.

**The control has to be able to fail** (CLAUDE.md). If ``adapters_off`` silently did nothing --
a merged checkpoint, a model whose layers were never wrapped -- the two arms would be one arm
and every difference would be exactly zero, which reads like "the adapters changed nothing".
`adapter_liveness` therefore runs one fixed probe through both arms before any task and refuses
to benchmark a model whose arms produce identical logits. That number is in the artefact.

The tasks, their sizes and their scoring rules -- the published protocols, not variants of them:

    mmlu        `cais/mmlu`, config ``all``, ``test``. 300 questions **stratified over the 57
                subjects** (round-robin through each subject's own seeded order, so the counts
                differ by at most one). 5-shot from the ``dev`` split, which holds exactly five
                questions per subject and is the few-shot pool MMLU ships for this purpose.
                Scored by log-likelihood of the single continuation " A" / " B" / " C" / " D"
                after ``Answer:`` -- the letter, not a generation. Guess floor 0.25.
    arc         `allenai/ai2_arc`, ``ARC-Challenge``, ``test``. 300 questions, the same
                letter-continuation scoring, 5-shot from its own ``train`` split. Restricted to
                the four-choice questions (the large majority) so the guess floor is exactly
                0.25 and the letter set is the same one MMLU uses; how many were dropped is in
                the artefact.
    gsm8k       `openai/gsm8k`, ``main``, ``test``. 100 problems, 8-shot chain-of-thought
                **generation**, greedy, through the tokenizer's chat template as one user turn,
                exact match on the final number. The exemplars are eight seeded problems from
                the ``train`` split with the dataset's own rationales (calculator annotations
                ``<<...>>`` stripped), which end in ``#### <n>`` and so fix the answer format.
                Train and test are disjoint by construction. Guess floor 0.0.
    hellaswag   `Rowan/hellaswag`, ``validation``. 300, 0-shot, log-likelihood of each of the
                four endings **normalised by the ending's character length** (the published
                ``acc_norm``; the unnormalised ``acc`` is reported beside it). Guess floor 0.25.

None of these four is in the reader's training data, and none of the reader's training sets is
in them. The prompts are built **once** per task and both arms consume the same list, so a
difference between the arms cannot be a difference in what they were asked.

Every number is in the artefact beside what bounds it: its 95% bootstrap interval over
questions, the random-guess floor, and -- the number the question is actually about -- the
paired difference ``adapted - base`` with its own bootstrap interval over the same questions,
the McNemar counts (how many questions each arm won) and the exact two-sided sign-test p over
the discordant pairs. Read the four paired differences first; an arm's absolute accuracy only
says how hard the task is.

Written incrementally: the JSON is rewritten after every task-arm pair, so a run killed in
HellaSwag still leaves MMLU, ARC and GSM8K.

Needs the `datasets` library and, on its first run, the network. Downloads happen on the laptop;
the VPS tests this file against fixture rows (`tests/test_bench_general.py`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jepa.cliutil import csv_list, flatten  # noqa: E402

TASKS = ("mmlu", "arc", "gsm8k", "hellaswag")
ARMS = ("base", "adapted")
LETTERS = ("A", "B", "C", "D")
GUESS_FLOOR = {"mmlu": 0.25, "arc": 0.25, "gsm8k": 0.0, "hellaswag": 0.25}

# The prompt shapes, recorded in the artefact verbatim so a later run can be compared to this one
# without reading this file.
MMLU_HEADER = "The following are multiple choice questions (with answers) about {subject}.\n\n"
ARC_HEADER = "The following are multiple choice science questions (with answers).\n\n"
MC_BLOCK = "{question}\nA. {a}\nB. {b}\nC. {c}\nD. {d}\nAnswer:"
GSM8K_HEADER = ("Solve the grade school math problems. Reason step by step, then give the final "
                "answer on its own line as '#### <number>'.\n\n")
GSM8K_BLOCK = "Question: {question}\nAnswer:"
MC_SCORING = "log-likelihood of each of the four letter continuations after 'Answer:', argmax"
CHAR_SCORING = "log-likelihood of each ending divided by its length in characters, argmax"
GEN_SCORING = "greedy generation, exact match on the final number"
# The probe `adapter_liveness` asks both arms. Any text would do; this one is short and its
# continuation is not something either adapter was trained to produce.
LIVENESS_PROBE = "The capital of France is"


# --------------------------------------------------------------------------------------
# Datasets: one seam, so the tests never touch the network
# --------------------------------------------------------------------------------------

def load_hf(path: str, name: str | None, split: str) -> list[dict]:
    """Rows of one Hugging Face split, as plain dicts. The single place this script reaches the
    network, so a test replaces this function and nothing else."""
    try:
        from datasets import load_dataset
    except ImportError as exc:  # pragma: no cover - the message is the point
        raise SystemExit(
            "the `datasets` library is not installed in this environment, and these four benchmarks "
            "come from it. On the laptop: `.venv/bin/pip install datasets` (or add it to "
            "requirements-gpu.txt and run the relay's `setup-env` verb). It is not needed on the VPS."
        ) from exc
    return [dict(row) for row in load_dataset(path, name, split=split)]


# --------------------------------------------------------------------------------------
# Subsets: seeded, and stratified where a task has strata
# --------------------------------------------------------------------------------------

def stratified_subset(groups, n: int, seed: int) -> list[int]:
    """``n`` row indices spread evenly over the values of ``groups``, deterministic in ``seed``.

    Round-robin through the group names in sorted order, each group giving up its rows in its
    own seeded permutation, so the counts per group differ by at most one wherever supply
    allows and no group's *membership* is the file's order. Returns the indices sorted, because
    the artefact's per-question list reads better in dataset order than in draw order.
    """
    if n <= 0:
        raise ValueError(f"a subset needs at least one row, got n={n}")
    by: dict[object, list[int]] = {}
    for i, g in enumerate(groups):
        by.setdefault(g, []).append(i)
    if not by:
        raise ValueError("no rows to draw a subset from")
    names = sorted(by, key=str)
    rng = np.random.default_rng(seed)
    order = {g: list(rng.permutation(len(by[g]))) for g in names}
    cursor = {g: 0 for g in names}
    picked: list[int] = []
    while len(picked) < n:
        moved = False
        for g in names:
            if len(picked) >= n:
                break
            if cursor[g] < len(by[g]):
                picked.append(by[g][int(order[g][cursor[g]])])
                cursor[g] += 1
                moved = True
        if not moved:  # every group exhausted: the dataset is smaller than the subset asked for
            break
    return sorted(picked)


def seeded_subset(n_rows: int, n: int, seed: int) -> list[int]:
    """``n`` row indices of ``n_rows``, one stratum. `stratified_subset` with a constant group."""
    return stratified_subset([0] * n_rows, n, seed)


# --------------------------------------------------------------------------------------
# The four tasks: raw rows in, requests out
# --------------------------------------------------------------------------------------

@dataclass
class Request:
    """One question, built once and read by both arms."""
    id: str
    group: str
    prompt: str
    gold: object
    choices: tuple[str, ...] = ()      # multiple choice: the continuations to score
    kind: str = "mc"                   # "mc" or "gen"


@dataclass
class TaskBuild:
    name: str
    requests: list[Request]
    norm: str                          # which of acc / acc_norm is this task's headline
    chat_template: bool
    scoring: str = ""
    meta: dict = field(default_factory=dict)


def _mc_block(question: str, choices) -> str:
    a, b, c, d = (str(x).strip() for x in choices)
    return MC_BLOCK.format(question=str(question).strip(), a=a, b=b, c=c, d=d)


def build_mmlu(test_rows: list[dict], dev_rows: list[dict], *, n: int, shots: int, seed: int) -> TaskBuild:
    idx = stratified_subset([r["subject"] for r in test_rows], n, seed)
    dev_by_subject: dict[str, list[dict]] = {}
    for r in dev_rows:
        dev_by_subject.setdefault(r["subject"], []).append(r)
    requests, counts = [], {}
    for i in idx:
        row = test_rows[i]
        subject = row["subject"]
        counts[subject] = counts.get(subject, 0) + 1
        head = MMLU_HEADER.format(subject=str(subject).replace("_", " "))
        shot_text = "".join(
            _mc_block(s["question"], s["choices"]) + f" {LETTERS[int(s['answer'])]}\n\n"
            for s in dev_by_subject.get(subject, [])[:shots])
        requests.append(Request(id=f"mmlu:{subject}:{i}", group=str(subject),
                                prompt=head + shot_text + _mc_block(row["question"], row["choices"]),
                                gold=int(row["answer"]), choices=tuple(f" {x}" for x in LETTERS)))
    return TaskBuild("mmlu", requests, norm="none", chat_template=False, scoring=MC_SCORING,
                     meta={"shots": shots, "subjects": len(counts), "per_subject": dict(sorted(counts.items())),
                           "n_pool": len(test_rows), "few_shot_source": "cais/mmlu dev split, per subject, in order"})


def _arc_four_choice(row: dict) -> tuple[list[str], int] | None:
    """``(texts, gold index)`` for a four-choice ARC row, or None. ARC labels are sometimes
    ``A``-``E`` and sometimes ``1``-``5``, so the gold is found by position in ``label``."""
    texts = list(row["choices"]["text"])
    labels = [str(x) for x in row["choices"]["label"]]
    key = str(row["answerKey"])
    if len(texts) != 4 or key not in labels:
        return None
    return texts, labels.index(key)


def build_arc(test_rows: list[dict], train_rows: list[dict], *, n: int, shots: int, seed: int) -> TaskBuild:
    usable = [(i, r) for i, r in enumerate(test_rows) if _arc_four_choice(r) is not None]
    dropped = len(test_rows) - len(usable)
    idx = seeded_subset(len(usable), n, seed)
    shot_pool = [r for r in train_rows if _arc_four_choice(r) is not None]
    shot_idx = seeded_subset(len(shot_pool), shots, seed) if shot_pool and shots else []
    shot_text = ""
    for j in shot_idx:
        texts, gold = _arc_four_choice(shot_pool[j])
        shot_text += _mc_block(shot_pool[j]["question"], texts) + f" {LETTERS[gold]}\n\n"
    requests = []
    for j in idx:
        i, row = usable[j]
        texts, gold = _arc_four_choice(row)
        requests.append(Request(id=f"arc:{row.get('id', i)}", group="ARC-Challenge",
                                prompt=ARC_HEADER + shot_text + _mc_block(row["question"], texts),
                                gold=gold, choices=tuple(f" {x}" for x in LETTERS)))
    return TaskBuild("arc", requests, norm="none", chat_template=False, scoring=MC_SCORING,
                     meta={"shots": shots, "n_pool": len(test_rows), "n_four_choice": len(usable),
                           "dropped_not_four_choice": dropped,
                           "few_shot_source": "allenai/ai2_arc ARC-Challenge train split, four-choice rows, seeded"})


_CALC = re.compile(r"<<[^>]*>>")


def clean_rationale(answer: str) -> str:
    """A GSM8K reference answer without its calculator annotations. ``#### <n>`` is left where it
    is: it is the answer format the few-shot prompt teaches and the extractor reads."""
    return _CALC.sub("", str(answer)).strip()


def gsm8k_gold(answer: str) -> str:
    """The number after ``####`` in a GSM8K reference answer, normalised as a prediction is."""
    tail = str(answer).rsplit("####", 1)
    if len(tail) != 2:
        raise ValueError(f"a GSM8K answer ends in '#### <number>'; got {answer!r}")
    got = normalise_number(tail[1])
    if got is None:
        raise ValueError(f"no number after '####' in {answer!r}")
    return got


def build_gsm8k(test_rows: list[dict], train_rows: list[dict], *, n: int, shots: int, seed: int) -> TaskBuild:
    shot_idx = seeded_subset(len(train_rows), shots, seed) if train_rows and shots else []
    shot_text = "".join(
        GSM8K_BLOCK.format(question=str(train_rows[j]["question"]).strip())
        + " " + clean_rationale(train_rows[j]["answer"]) + "\n\n" for j in shot_idx)
    idx = seeded_subset(len(test_rows), n, seed)
    requests = [Request(id=f"gsm8k:{i}", group="main", kind="gen",
                        prompt=GSM8K_HEADER + shot_text + GSM8K_BLOCK.format(
                            question=str(test_rows[i]["question"]).strip()),
                        gold=gsm8k_gold(test_rows[i]["answer"])) for i in idx]
    return TaskBuild("gsm8k", requests, norm="none", chat_template=True, scoring=GEN_SCORING,
                     meta={"shots": shots, "n_pool": len(test_rows),
                           "few_shot_source": "openai/gsm8k main train split, seeded, <<calculator>> stripped",
                           "disjoint_from_test": True})


_BRACKETED = re.compile(r"\[.*?\]")


def hellaswag_text(text: str) -> str:
    """The published HellaSwag preprocessing: the ``[title]`` and ``[substeps]`` markers of the
    WikiHow half are section headings, not words the model should be asked to predict."""
    out = str(text).strip().replace(" [title]", ". ")
    out = _BRACKETED.sub("", out)
    while "  " in out:
        out = out.replace("  ", " ")
    return out.strip()


def build_hellaswag(rows: list[dict], *, n: int, seed: int) -> TaskBuild:
    idx = seeded_subset(len(rows), n, seed)
    requests = []
    for i in idx:
        row = rows[i]
        ctx = f"{row['activity_label']}: {row['ctx_a']} {str(row['ctx_b']).capitalize()}"
        requests.append(Request(id=f"hellaswag:{row.get('ind', i)}", group=str(row.get("source_id", "")).split("~")[0],
                                prompt=hellaswag_text(ctx), gold=int(row["label"]),
                                choices=tuple(" " + hellaswag_text(e) for e in row["endings"])))
    return TaskBuild("hellaswag", requests, norm="char", chat_template=False, scoring=CHAR_SCORING,
                     meta={"shots": 0, "n_pool": len(rows),
                           "preprocessing": "activity_label + ': ' + ctx_a + ' ' + ctx_b.capitalize(); "
                                            "[title] -> '. ', other [brackets] removed"})


# --------------------------------------------------------------------------------------
# GSM8K scoring: the final number
# --------------------------------------------------------------------------------------

_NUMBER = re.compile(r"-?\$?\s?\d[\d,]*(?:\.\d+)?")
_HASHED = re.compile(r"####\s*(-?\$?\s?\d[\d,]*(?:\.\d+)?)")


def normalise_number(text: str) -> str | None:
    """``"$1,234."`` and ``"1234.0"`` are the same answer; ``"twelve"`` is not an answer."""
    s = str(text).strip().replace("$", "").replace(",", "").replace(" ", "").rstrip(".")
    if not s:
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    if not math.isfinite(v):
        return None
    if v == int(v) and abs(v) < 1e15:
        return str(int(v))
    return f"{v:f}".rstrip("0").rstrip(".")


def cut_at_next_question(text: str) -> str:
    """What the model answered, and not what it went on to make up. A few-shot prompt teaches the
    shape ``Question: ... Answer: ...``, so a model that finishes one answer often starts another
    question; everything from there on belongs to a problem nobody asked."""
    return str(text).split("\nQuestion:")[0].strip()


def final_number(text: str) -> str | None:
    """What the model answered: the last ``#### <n>`` if it used the format it was shown, else
    the last number anywhere in the text, else nothing at all (which is scored wrong, not
    skipped -- a model that stops mid-sentence has failed the question)."""
    hashed = _HASHED.findall(str(text))
    if hashed:
        return normalise_number(hashed[-1])
    found = _NUMBER.findall(str(text))
    return normalise_number(found[-1]) if found else None


# --------------------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------------------

def bootstrap_mean(values, *, n_boot: int, seed: int) -> dict:
    """``{"value", "lo", "hi", "n"}``: the 95% percentile bootstrap over questions."""
    x = np.asarray(list(values), dtype=np.float64)
    if x.size == 0:
        return {"value": None, "lo": None, "hi": None, "n": 0}
    mean = float(x.mean())
    if x.size == 1 or n_boot <= 0:
        return {"value": mean, "lo": mean, "hi": mean, "n": int(x.size)}
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot, dtype=np.float64)
    chunk = max(1, min(n_boot, 2_000_000 // x.size))
    for s in range(0, n_boot, chunk):
        stop = min(n_boot, s + chunk)
        draws[s:stop] = x[rng.integers(0, x.size, size=(stop - s, x.size))].mean(axis=1)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {"value": mean, "lo": float(lo), "hi": float(hi), "n": int(x.size)}


def paired_bootstrap(adapted, base, *, n_boot: int, seed: int) -> dict:
    """``mean(adapted) - mean(base)`` with an interval from resampling the **questions**, not the
    two arms independently: both arms answered the same question list, so the same resampled
    index set must be applied to both. Resampling them apart would widen the interval by the
    between-question variance the pairing already removes, and that variance dominates -- the
    two arms agree on most questions by construction, being the same weights plus a low-rank
    delta."""
    a = np.asarray(list(adapted), dtype=np.float64)
    b = np.asarray(list(base), dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"the arms answered different question counts: {a.shape} and {b.shape}")
    if a.size == 0:
        return {"value": None, "lo": None, "hi": None, "n": 0}
    value = float(a.mean() - b.mean())
    out = {"value": value, "lo": value, "hi": value, "n": int(a.size)}
    if a.size > 1 and n_boot > 0:
        rng = np.random.default_rng(seed)
        draws = np.empty(n_boot, dtype=np.float64)
        chunk = max(1, min(n_boot, 2_000_000 // a.size))
        for s in range(0, n_boot, chunk):
            stop = min(n_boot, s + chunk)
            idx = rng.integers(0, a.size, size=(stop - s, a.size))
            draws[s:stop] = a[idx].mean(axis=1) - b[idx].mean(axis=1)
        lo, hi = np.quantile(draws, [0.025, 0.975])
        out["lo"], out["hi"] = float(lo), float(hi)
    won = int(np.sum((a > b)))
    lost = int(np.sum((a < b)))
    out.update({"adapted_won": won, "base_won": lost, "tied": int(a.size - won - lost),
                "mcnemar_p": mcnemar_exact(won, lost)})
    return out


def mcnemar_exact(won: int, lost: int) -> float:
    """The two-sided exact sign test over the discordant pairs: under "the adapters changed
    nothing" each question that the arms disagree on is a fair coin. No discordant pair at all
    is p = 1.0 and not an error -- two identical arms is a result, and `adapter_liveness` is
    what rules out its uninteresting cause.

    The tail is divided in exact integers: ``float(2 ** n)`` overflowed past n = 1,023
    discordant pairs (noted 2026-10-07; A56 worked around it), and `bench_nomemory.paired_diff`
    calls this on every pool."""
    n = int(won) + int(lost)
    if n == 0:
        return 1.0
    k = min(int(won), int(lost))
    tail = sum(math.comb(n, i) for i in range(k + 1))
    return float(min(Fraction(1), Fraction(2 * tail, 2 ** n)))


# --------------------------------------------------------------------------------------
# The model: two arms on one checkpoint
# --------------------------------------------------------------------------------------

def arm_context(reader, arm: str, gain: float = 1.0):
    """The ``with`` block that puts the model in one arm. ``base`` disables every adapter for the
    length of the block and restores it after; ``adapted`` selects the ``read`` adapter -- the one
    every other evaluation in this repository runs under.

    ``gain`` is row A20's dial (decision 30) and applies to the ``adapted`` arm only: the read
    adapter's delta, multiplied, so this benchmark can be read at points between the published
    model and the trained one. It does not touch ``base``, which is the published model by
    definition and is the same fixed reference at every point of a sweep. At the default 1.0 the
    arm is exactly what it always was.
    """
    import contextlib

    from jepa.mind.reader import set_adapter

    if arm == "base":
        return reader.model.adapters_off()
    if arm != "adapted":
        raise ValueError(f"arm must be one of {ARMS}, got {arm!r}")
    set_adapter(reader.model.lm, "read")
    if gain == 1.0:
        return contextlib.nullcontext()
    return reader.model.adapter_gain(gain)


def adapter_liveness(reader, probe: str = LIVENESS_PROBE) -> dict:
    """The mutant check for the ``base`` arm: the same tokens through both arms must give
    *different* logits. If they do not, ``adapters_off`` is not switching anything off -- a
    merged checkpoint, or a model whose linears were never wrapped -- and every paired
    difference below would be exactly zero for a reason that has nothing to do with the
    adapters. Refused rather than reported, because a zero difference is the answer a reader
    would believe."""
    import torch

    from jepa.mind.reader import LoRALinear

    tok, model = reader.model.tok, reader.model.lm
    ids = tok(probe, return_tensors="pt").to(reader.model.device)
    body, head = body_and_head(model)
    with torch.inference_mode():
        on = head(body(**ids).last_hidden_state).float()
        with reader.model.adapters_off():
            off = head(body(**ids).last_hidden_state).float()
    delta = float((on - off).abs().max())
    n_lora = sum(1 for m in model.modules() if isinstance(m, LoRALinear))
    if not delta > 0.0:
        raise SystemExit(
            f"the two arms are the same model: {n_lora} adapted layer(s), and switching them off changed no "
            f"logit on {probe!r}. A merged checkpoint (load with merge=False) or an untrained adapter would do "
            "this, and benchmarking it would report 'the adapters changed nothing' for the wrong reason.")
    return {"probe": probe, "max_abs_logit_delta": delta, "arms_differ": True, "lora_layers": n_lora}


def _token_ids(tok, text: str, *, special: bool) -> list[int]:
    return list(tok(text, add_special_tokens=special)["input_ids"])


def body_and_head(lm):
    """``(transformer, output embedding)`` of a causal language model, through the public API.

    The scorer needs the two apart. Running the model whole would materialise a
    ``[batch, tokens, vocab]`` logit tensor -- at Qwen2.5's 151,936-token vocabulary and a 5-shot
    MMLU prompt that is gigabytes, for the sake of the one or two positions a continuation
    occupies. The head is applied to those positions and to nothing else.
    """
    return getattr(lm, lm.base_model_prefix), lm.get_output_embeddings()


def encode_pairs(tok, requests: list[Request], max_len: int) -> list[tuple]:
    """``(request, choice, ids, n_continuation_tokens, n_continuation_chars)`` per scored pair.

    The continuation's token ids are what tokenising *context + continuation* adds on top of the
    context, not what tokenising the continuation alone gives: a tokenizer merges across the
    boundary, and scoring ids the model would never see there is the classic way to get a
    multiple-choice number that is quietly about tokenisation.
    """
    prepared = []
    for i, r in enumerate(requests):
        ctx_ids = _token_ids(tok, r.prompt, special=True)
        for j, cont in enumerate(r.choices):
            cont_ids = _token_ids(tok, r.prompt + cont, special=True)[len(ctx_ids):]
            if not cont_ids:  # wholly absorbed into the context: fall back to its own ids
                cont_ids = _token_ids(tok, cont, special=False)
            ids = (ctx_ids + cont_ids)[-max_len:]
            prepared.append((i, j, ids, min(len(cont_ids), len(ids) - 1), len(cont)))
    return prepared


def score_choices(lm, tok, requests: list[Request], *, batch_size: int, device, max_len: int,
                  progress=None) -> list[dict]:
    """Per request, the summed log-probability of every continuation under teacher forcing.

    **Left**-padded with explicit position ids, so every row's sequence ends at the same column
    and the head has to be applied to one fixed slice instead of a ragged one. Left padding needs
    the positions passed in -- a causal model counts them from the start of the tensor, not from
    the first real token -- which is the same correction `ReaderModel._prefix` makes.

    A request's choices are never split across batches, so the progress count is honest and a
    request's four scores come out of one forward configuration.
    """
    import torch

    prepared = encode_pairs(tok, requests, max_len)
    by_request: dict[int, list[tuple]] = {}
    for item in prepared:
        by_request.setdefault(item[0], []).append(item)
    order = sorted(by_request, key=lambda i: len(by_request[i][0][2]))
    out = [{"logprob": [0.0] * len(r.choices), "chars": [0] * len(r.choices),
            "tokens": [0] * len(r.choices)} for r in requests]
    pad = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    body, head = body_and_head(lm)
    per_batch = max(1, batch_size)
    done, total = 0, len(requests)
    with torch.inference_mode():
        for s in range(0, len(order), per_batch):
            group = order[s:s + per_batch]
            batch = [item for i in group for item in by_request[i]]
            width = max(len(b[2]) for b in batch)
            keep = max(b[3] for b in batch)
            ids = torch.full((len(batch), width), pad, dtype=torch.long)
            mask = torch.zeros((len(batch), width), dtype=torch.long)
            for row, (_, _, seq, _, _) in enumerate(batch):
                ids[row, width - len(seq):] = torch.tensor(seq, dtype=torch.long)
                mask[row, width - len(seq):] = 1
            ids, mask = ids.to(device), mask.to(device)
            pos = (mask.cumsum(-1) - 1).clamp(min=0)
            hidden = body(input_ids=ids, attention_mask=mask, position_ids=pos).last_hidden_state
            # Row r's continuation sits at columns width-n_cont .. width-1, so the positions that
            # predict it are width-1-n_cont .. width-2. One slice covers every row in the batch.
            window = hidden[:, width - 1 - keep:width - 1]
            for row, (i, j, _seq, n_cont, n_chars) in enumerate(batch):
                want = ids[row, width - n_cont:width]
                logits = head(window[row, keep - n_cont:]).float()
                got = torch.log_softmax(logits, dim=-1).gather(-1, want[:, None]).sum()
                out[i]["logprob"][j] = float(got)
                out[i]["chars"][j] = max(1, n_chars)
                out[i]["tokens"][j] = n_cont
            done += len(group)
            if progress is not None and (done % 50 < len(group) or done == total):
                progress(done, total)
    for i, r in enumerate(requests):
        lp = np.asarray(out[i]["logprob"], dtype=np.float64)
        ch = np.asarray(out[i]["chars"], dtype=np.float64)
        out[i]["pred"] = int(lp.argmax())
        out[i]["pred_norm"] = int((lp / ch).argmax())
        out[i]["correct"] = int(out[i]["pred"] == int(r.gold))
        out[i]["correct_norm"] = int(out[i]["pred_norm"] == int(r.gold))
    return out


def generate_answers(lm, tok, requests: list[Request], *, batch_size: int, device, max_new_tokens: int,
                     chat_template: bool, max_len: int, progress=None) -> list[dict]:
    """Greedy generation, left-padded so every row's last position is a real token (``generate``
    derives the positions from the mask itself). The prompt is the tokenizer's chat template
    applied to one user turn when ``chat_template`` is set -- an instruct model asked in the form
    it was tuned for. Truncation is from the left, so a prompt too long loses an exemplar and
    never the question it is about."""
    import torch

    texts = [chat_prompt(tok, r.prompt) if chat_template else r.prompt for r in requests]
    was_side, was_trunc = tok.padding_side, tok.truncation_side
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = tok.truncation_side = "left"
    out: list[dict] = [{} for _ in requests]
    order = sorted(range(len(texts)), key=lambda k: len(texts[k]))
    t_last = 0
    try:
        with torch.inference_mode():
            for s in range(0, len(order), batch_size):
                idx = order[s:s + batch_size]
                enc = tok([texts[k] for k in idx], return_tensors="pt", padding=True, truncation=True,
                          max_length=max_len, add_special_tokens=not chat_template).to(device)
                got = lm.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                  pad_token_id=tok.pad_token_id)
                new = got[:, enc["input_ids"].shape[1]:]
                for row, k in enumerate(idx):
                    text = cut_at_next_question(tok.decode(new[row], skip_special_tokens=True))
                    pred = final_number(text)
                    out[k] = {"text": text, "pred": pred, "new_tokens": int(new.shape[1]),
                              "correct": int(pred is not None and pred == requests[k].gold)}
                t_last += len(idx)
                if progress is not None and (t_last % 50 < len(idx) or t_last == len(order)):
                    progress(t_last, len(order))
    finally:
        tok.padding_side, tok.truncation_side = was_side, was_trunc
    return out


def chat_prompt(tok, user: str) -> str:
    """One user turn through the model's own chat template. A tokenizer with no template (a test
    stand-in, an older base model) falls back to the plain text, and the artefact says which was
    used, because 'the same prompt' is the only thing keeping the two arms comparable.

    ``enable_thinking=False`` for the same reason `jepa.mind.bridge.template_kwargs` passes it
    (2026-09-22): Qwen3 and the families after it default a reasoning monologue **on**, and this
    benchmark gives GSM8K a 256-token budget for a chain of thought and an answer. A model that
    spends that budget thinking silently scores near zero on a task it can do — which is exactly
    what happened on the thirty-turn transcript before the flag was found, where fifteen of
    sixteen replies opened ``<think>`` and one closed it. Qwen2.5, SmolLM2 and Llama templates
    have no such variable and ignore the argument, so **every number measured before this date is
    unmoved** and `docs/log/bench-general-qwen.md` stays comparable.

    It is passed to *both* arms by construction, because both arms call this function; a flag on
    one arm only would be a prompt difference, which is the one thing this benchmark may not have.
    """
    if not getattr(tok, "chat_template", None):
        return user
    return tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)


# --------------------------------------------------------------------------------------
# Running a task
# --------------------------------------------------------------------------------------

def run_task(reader, build: TaskBuild, *, arms=ARMS, batch_size: int, gen_batch: int, max_new_tokens: int,
             max_len: int, n_boot: int, seed: int, quiet: bool = False, gain: float = 1.0) -> dict:
    """Both arms over one prompt list, then the per-arm accuracies and the paired difference."""
    results: dict[str, list[dict]] = {}
    seconds: dict[str, float] = {}
    for arm in arms:
        t0 = time.time()

        def progress(done, total, arm=arm):
            if not quiet:
                print(f"  [{build.name}/{arm}] {done}/{total} in {time.time() - t0:6.1f}s", flush=True)

        with arm_context(reader, arm, gain):
            if build.requests and build.requests[0].kind == "gen":
                results[arm] = generate_answers(reader.model.lm, reader.model.tok, build.requests,
                                                batch_size=gen_batch, device=reader.model.device,
                                                max_new_tokens=max_new_tokens, chat_template=build.chat_template,
                                                max_len=max_len, progress=progress)
            else:
                results[arm] = score_choices(reader.model.lm, reader.model.tok, build.requests,
                                             batch_size=batch_size, device=reader.model.device,
                                             max_len=max_len, progress=progress)
        seconds[arm] = round(time.time() - t0, 2)
    return summarise_task(build, results, seconds, n_boot=n_boot, seed=seed)


def summarise_task(build: TaskBuild, results: dict[str, list[dict]], seconds: dict[str, float], *,
                   n_boot: int, seed: int) -> dict:
    key = "correct_norm" if build.norm == "char" else "correct"
    arms = list(results)
    per_arm = {}
    for arm in arms:
        hits = [float(r[key]) for r in results[arm]]
        cell = bootstrap_mean(hits, n_boot=n_boot, seed=seed)
        cell["seconds"] = seconds.get(arm)
        if build.requests and build.requests[0].kind == "mc":
            cell["acc_raw"] = bootstrap_mean([float(r["correct"]) for r in results[arm]], n_boot=n_boot, seed=seed)
            cell["acc_char_norm"] = bootstrap_mean([float(r["correct_norm"]) for r in results[arm]],
                                                   n_boot=n_boot, seed=seed)
        per_arm[arm] = cell
    report = {
        "task": build.name,
        "n": len(build.requests),
        "scoring": build.scoring,
        "headline": "acc_char_norm" if build.norm == "char" else "acc",
        "chat_template": build.chat_template,
        "floor_random_guess": GUESS_FLOOR.get(build.name),
        "arms": per_arm,
        "meta": build.meta,
    }
    if "base" in results and "adapted" in results:
        report["paired_adapted_minus_base"] = paired_bootstrap(
            [float(r[key]) for r in results["adapted"]], [float(r[key]) for r in results["base"]],
            n_boot=n_boot, seed=seed)
    report["per_question"] = [
        {"id": r.id, "group": r.group, **{arm: int(results[arm][i][key]) for arm in arms},
         **({"gold": r.gold, **{f"pred_{arm}": results[arm][i].get("pred") for arm in arms}}
            if r.kind == "gen" else {})}
        for i, r in enumerate(build.requests)]
    report["per_group"] = _per_group(build, results, key, arms)
    return report


def _per_group(build: TaskBuild, results: dict[str, list[dict]], key: str, arms: list[str]) -> dict:
    """No bare mean over cells that are different problems (CLAUDE.md): MMLU's 57 subjects are
    57 problems. The pool is above; this is the cell-by-cell reading under it."""
    groups: dict[str, list[int]] = {}
    for i, r in enumerate(build.requests):
        groups.setdefault(r.group, []).append(i)
    return {g: {"n": len(rows),
                **{arm: round(float(np.mean([results[arm][i][key] for i in rows])), 4) for arm in arms}}
            for g, rows in sorted(groups.items())}


# --------------------------------------------------------------------------------------
# Artefacts
# --------------------------------------------------------------------------------------

def write_json(path, obj) -> None:
    """Whole-file through a temporary name, so a run killed mid-write leaves the last complete
    artefact -- which is what makes rewriting it after every task-arm pair worth doing."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def git_head() -> str | None:
    try:
        got = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=10)
        return got.stdout.strip() or None
    except Exception:  # noqa: BLE001  a checkout without git is not a reason to lose the run
        return None


def sha256_file(path) -> str | None:
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fmt_ci(cell, digits: int = 3) -> str:
    if not cell or cell.get("value") is None:
        return "-"
    return f"{cell['value']:.{digits}f} [{cell['lo']:.{digits}f}, {cell['hi']:.{digits}f}]"


def render_markdown(report: dict) -> str:
    cfg, lines = report["config"], []
    lines.append(f"# General ability, base vs adapted — {cfg['model_id']}")
    lines.append("")
    lines.append(f"`{cfg['checkpoint']}` at git `{(report.get('git_head') or '?')[:12]}`, "
                 f"{cfg['device']}, seed {cfg['seed']}, {report.get('seconds_total', 0):.0f}s total.")
    lines.append("")
    lines.append("**base** is the published instruct model (`ReaderModel.adapters_off()`, every LoRA delta off). "
                 "**adapted** is the same weights with both adapters live and no memory entry — which in this "
                 "codebase is the same forward pass as \"adapters on with an empty memory\", so there is no third "
                 "arm. Prompts are built once and both arms read the same list.")
    lines.append("")
    lines.append("Read the last column first: it is the paired difference over the same questions.")
    lines.append("")
    lines.append("| task | n | guess floor | base | adapted | adapted − base (paired) | won/lost/tied | McNemar p |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for name in TASKS:
        t = report["tasks"].get(name)
        if not t:
            continue
        d = t.get("paired_adapted_minus_base") or {}
        lines.append(f"| {name} | {t['n']} | {t['floor_random_guess']:.2f} | "
                     f"{fmt_ci(t['arms'].get('base'))} | {fmt_ci(t['arms'].get('adapted'))} | "
                     f"{fmt_ci(d)} | {d.get('adapted_won', '-')}/{d.get('base_won', '-')}/{d.get('tied', '-')} | "
                     f"{d.get('mcnemar_p', float('nan')):.3f} |")
    lines.append("")
    lines.append("Scoring, and what each task's prompt was:")
    lines.append("")
    for name in TASKS:
        t = report["tasks"].get(name)
        if not t:
            continue
        lines.append(f"- **{name}** — {t['scoring']}; {t['meta'].get('shots', 0)}-shot; "
                     f"chat template: {'yes' if t['chat_template'] else 'no'}.")
    lines.append("")
    live = report.get("adapter_liveness", {})
    lines.append(f"The control: the two arms are different models — one probe through both changed the logits by "
                 f"{live.get('max_abs_logit_delta', float('nan')):.4f} over {live.get('lora_layers', '?')} adapted "
                 "layers. A zero there would have stopped the run.")
    lines.append("")
    lines.append("Per-cell accuracies (MMLU's subjects, HellaSwag's sources) are in the JSON beside this file, "
                 "with every question's outcome under both arms.")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------

def build_tasks(names, *, sizes: dict, shots: dict, seed: int) -> list[TaskBuild]:
    """Download and build every requested task's prompts, once, before any model runs."""
    builds = []
    for name in names:
        if name == "mmlu":
            builds.append(build_mmlu(load_hf("cais/mmlu", "all", "test"), load_hf("cais/mmlu", "all", "dev"),
                                     n=sizes["mmlu"], shots=shots["mmlu"], seed=seed))
        elif name == "arc":
            builds.append(build_arc(load_hf("allenai/ai2_arc", "ARC-Challenge", "test"),
                                    load_hf("allenai/ai2_arc", "ARC-Challenge", "train"),
                                    n=sizes["arc"], shots=shots["arc"], seed=seed))
        elif name == "gsm8k":
            builds.append(build_gsm8k(load_hf("openai/gsm8k", "main", "test"), load_hf("openai/gsm8k", "main", "train"),
                                      n=sizes["gsm8k"], shots=shots["gsm8k"], seed=seed))
        elif name == "hellaswag":
            builds.append(build_hellaswag(load_hf("Rowan/hellaswag", None, "validation"),
                                          n=sizes["hellaswag"], seed=seed))
        else:
            raise ValueError(f"unknown task {name!r}; known: {TASKS}")
    return builds


def versions() -> dict:
    out = {"python": sys.version.split()[0], "numpy": np.__version__}
    for mod in ("torch", "transformers", "datasets"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001
            out[mod] = None
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt", required=True, help="a reader checkpoint; both arms are this one file")
    ap.add_argument("--json", required=True)
    ap.add_argument("--md", default=None)
    ap.add_argument("--tasks", type=csv_list(str, choices=TASKS), nargs="+", default=[])
    ap.add_argument("--mmlu-n", type=int, default=300)
    ap.add_argument("--arc-n", type=int, default=300)
    ap.add_argument("--gsm8k-n", type=int, default=100)
    ap.add_argument("--hellaswag-n", type=int, default=300)
    ap.add_argument("--mmlu-shots", type=int, default=5)
    ap.add_argument("--arc-shots", type=int, default=5)
    ap.add_argument("--gsm8k-shots", type=int, default=8)
    ap.add_argument("--batch", type=int, default=4,
                    help="log-likelihood scoring batch, counted in questions (each is four sequences)")
    ap.add_argument("--gen-batch", type=int, default=4, help="GSM8K generation batch")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--max-len", type=int, default=3072, help="prompt truncation, from the left")
    ap.add_argument("--adapter-gain", type=float, default=1.0,
                    help="row A20's dial (decision 30): the read adapter's delta multiplied by this, in the "
                         "'adapted' arm only. 1.0 is the trained setting and what every earlier run used; 0.0 is "
                         "the published model, which is what the 'base' arm already is, so a sweep's endpoints "
                         "are a control on each other. The 'base' arm never moves")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    import torch

    from jepa.encoder import pick_device
    from jepa.mind.reader import load_reader

    names = [t for t in TASKS if t in set(flatten(args.tasks) or TASKS)]
    sizes = {"mmlu": args.mmlu_n, "arc": args.arc_n, "gsm8k": args.gsm8k_n, "hellaswag": args.hellaswag_n}
    shots = {"mmlu": args.mmlu_shots, "arc": args.arc_shots, "gsm8k": args.gsm8k_shots}
    t_start = time.time()

    builds = build_tasks(names, sizes=sizes, shots=shots, seed=args.seed)
    device = pick_device(args.device)
    reader = load_reader(args.ckpt, device, merge=False)
    if reader.model.lora_merged:
        raise SystemExit(f"{args.ckpt} was loaded merged; the base arm needs the adapters separable (merge=False)")

    report = {
        "script": "scripts/bench_general.py",
        "question": "did the two memory-QA LoRA adapters change what the base instruct model can do in general?",
        "git_head": git_head(),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config": {
            "checkpoint": str(args.ckpt), "checkpoint_sha256": sha256_file(args.ckpt),
            "checkpoint_bytes": Path(args.ckpt).stat().st_size if Path(args.ckpt).is_file() else None,
            "model_id": reader.model.cfg.lm, "backbone": reader.model.cfg.backbone,
            "encoder_form": reader.model.cfg.encoder_form, "memory_injection": reader.model.cfg.memory_injection,
            "device": str(device), "dtype": str(next(reader.model.lm.parameters()).dtype),
            "seed": args.seed, "boot": args.boot, "tasks": names, "sizes": sizes, "shots": shots,
            "batch": args.batch, "gen_batch": args.gen_batch, "max_new_tokens": args.max_new_tokens,
            "max_len": args.max_len, "adapter_gain": args.adapter_gain,
        },
        "arms": {
            "base": "ReaderModel.adapters_off(): every LoRALinear contributes nothing, so this is the published "
                    "instruct model weight for weight (decision 20).",
            "adapted": ("both adapters live under the 'read' adapter, no memory entry."
                        if args.adapter_gain == 1.0 else
                        f"the 'read' adapter with its delta multiplied by {args.adapter_gain:g} "
                        f"(row A20's dial, decision 30), no memory entry. At this gain the arm is NOT the "
                        f"checkpoint as trained: it is a point between the published model (0.0) and the trained "
                        f"reader (1.0), and the memory numbers it is paired with have to be read at the same gain."),
            "adapted_empty_memory": "not run: in this codebase it is the same forward pass as 'adapted'. "
                                    "ReaderModel.assemble emits one soft token / KV slot per entry, so zero entries "
                                    "emits none and _prefix returns no cache; nothing else reads the memory.",
        },
        "versions": versions(),
        "prompt_formats": {
            "mmlu": MMLU_HEADER + MC_BLOCK + " {letter}\\n\\n ... " + MC_BLOCK,
            "arc": ARC_HEADER + MC_BLOCK + " {letter}\\n\\n ... " + MC_BLOCK,
            "gsm8k": GSM8K_HEADER + GSM8K_BLOCK + " {rationale}\\n#### {n}\\n\\n ... " + GSM8K_BLOCK,
            "hellaswag": "{activity_label}: {ctx_a} {Ctx_b}  ->  each ending, scored as a continuation",
        },
        "example_prompts": {b.name: b.requests[0].prompt[:1500] for b in builds if b.requests},
        "tasks": {},
    }
    report["adapter_liveness"] = adapter_liveness(reader)
    write_json(args.json, report)

    for build in builds:
        if not args.quiet:
            print(f"[{build.name}] {len(build.requests)} questions, {build.meta.get('shots', 0)}-shot", flush=True)
        report["tasks"][build.name] = run_task(
            reader, build, batch_size=args.batch, gen_batch=args.gen_batch, max_new_tokens=args.max_new_tokens,
            max_len=args.max_len, n_boot=args.boot, seed=args.seed, quiet=args.quiet,
            gain=args.adapter_gain)
        report["seconds_total"] = round(time.time() - t_start, 2)
        if device.type == "cuda":
            report["peak_gpu_mb"] = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
        write_json(args.json, report)

    report["seconds_total"] = round(time.time() - t_start, 2)
    report["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    write_json(args.json, report)
    if args.md:
        Path(args.md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md).write_text(render_markdown(report), encoding="utf-8")
    if not args.quiet:
        print(render_markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
