#!/usr/bin/env python3
"""Row A24: does any of the memory layer beat **prompting the same model with the same facts
as text**? The published instruct model, adapters off, on the suite's own questions.

    .venv/bin/python scripts/bench_nomemory.py --ckpt checkpoints/mind-reader-qwen.pt \\
        --worth checkpoints/mind-worth.npz --episodes data/mind/episodes_test.jsonl \\
        --json docs/log/bench-nomemory-qwen.json --md docs/log/bench-nomemory-qwen.md --device cuda

`scripts/bench_general.py` asked whether the two LoRA adapters cost the base model its general
ability (row A15: yes, on free generation). That is half of the user's question. The other half
has never been measured, and the acceptance suite disguises it: ``ceiling_text_oracle`` is
`checkpoints/mind-reader-pilot-text.pt`, a **trained SmolLM2-360M twin**, so the 1.5B reader's
"text ceiling" is a different and four-times-smaller model that we also trained. No arm anywhere
in this repository has been the *published base model, adapters off, handed facts as text*.

**Which questions.** The **episode** questions of `data/mind/episodes_test.jsonl`, not the tasks
of `data/mind/test.jsonl`. A24's bar is the suite's A1 = 0.803, and A1, A2, A3 and the two-hop
cell are all scored on the episodes (`scripts/eval_mind.py`: the episode block's ``by_kind``
cells are ``single``/``update``/``twohop``/``idk``). The tasks file is read by the suite only to
build the A4 SQuAD memory, whose questions are a different row with a different bar. The
never-told cell -- ``idk``, gold "I don't know" -- exists **only** in the episodes, and this row
cannot be read without it.

**Four arms over one memory and one loaded checkpoint.** A second copy of a 1.5B model does not
fit on the laptop's 6 GB card beside the first, and none is needed:

    system_latent   the shipped system, unchanged: told, gated, slept, recalled, and read out of
                    *latents* by the adapted reader. Not a baseline -- it is the thing A24
                    compares against, measured **in this run over this memory**, so the
                    comparison is paired question by question instead of across two runs. Its
                    ``single`` cell is also the reproduction control: it must land on the shipped
                    suite's A1 (0.803 at k = 4, `docs/log/mind-eval-qwen.json`).
    gold_text       the question's own support **lines**, verbatim, in the prompt. The upper
                    bound for any memory system with perfect retrieval and no compression.
    recalled_text   the lines behind the entries the memory **actually recalled** for that
                    question, in their original words and in the recalled order. The arm the row
                    is judged on: same retrieval as ``system_latent``, different readout, so
                    what separates them is the latent readout and nothing else.
    no_facts        closed book. Nothing in the prompt but the question.

The three text arms all run inside `ReaderModel.adapters_off()`, so every LoRA delta contributes
nothing and the forward pass is the published instruct model's, weight for weight (decision 20),
with the memory inert. The checkpoint is therefore loaded ``merge=False``: a merged reader's base
weights are base+read and switching the adapters off would not give the published model back.

**The recall is not reconstructed from an old artefact and not approximated by the task's fact
list.** Every episode is told into a fresh memory through `Mind.tell`, slept once and asked
exactly as `scripts/eval_mind.py` asks it, and each recalled entry is mapped back to the line
that wrote it (`TellResult.entry_ids`, the same mapping the suite's ``support_entries`` uses).
``recall_reproduction`` compares this run's recalled ids, question by question, against a
suite records file when one is given (``--suite-records``), so "the same recall" is a checked
claim and not a described one.

**The prompt is the confound.** A baseline weakened by a carelessly written prompt is a result in
our own favour and worth nothing. So: the model's own chat template; an instruction that says to
answer from the given facts, to prefer the most recent of two disagreeing facts, and to say it
does not know when the facts do not hold the answer; **at least two variants**, every one of them
written verbatim into the artefact, the better reported as the headline and the other kept beside
it. ``headline`` picks by the ``single`` cell's F1 -- A1's own cell, the row's bar -- and says so;
when a variant wins there and loses on the never-told cell, ``variants_disagree`` is true and
both are reported, because choosing silently is the thing this row exists to avoid.

Every arm is scored by **the suite's own scorer** -- `jepa.mind.data`'s normalisation, token F1,
exact match, whole-token containment and abstention detection, through `eval_mind.breakdown`, the
same function that produces the suite's cells -- and reported per source and per kind. The
**answerable cells and the never-told cells are always reported together**: a prompted base model
invents where ours refuses, and quoting one without the other flatters whichever side you prefer.

**Two controls, both able to fail.** `adapter_liveness` (`scripts/bench_general.py`'s, imported)
refuses to run if switching the adapters off changes no logit, because then the "published model"
would be the adapted reader under another name. `arm_liveness` refuses to run if the ``gold_text``
and ``no_facts`` prompts for one fixed probe are the same string or produce the same logits,
because then "the baseline scored low" would be a wiring failure -- facts never reaching the
prompt -- reported as a finding.

Written incrementally: the JSON is rewritten after the memory pass and after every arm-variant
pair, so a run killed in the last one still carries everything before it.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import bench_general as BG  # noqa: E402  the arms' plumbing: write_json, git_head, liveness, chat_prompt
import eval_mind as EM  # noqa: E402  the suite's units, cells and scorers, imported rather than copied
import eval_reader as ER  # noqa: E402
from jepa.cliutil import csv_list, flatten  # noqa: E402

ARMS = ("gold_text", "recalled_text", "no_facts")
SYSTEM_ARM = "system_latent"
IDK = "I don't know"

# What each arm is, in the artefact, so a number can be read without this file.
ARM_WHAT = {
    SYSTEM_ARM: "the shipped system over this run's own memory: told, gated, slept, recalled, and read out of "
                "latents by the adapted reader (scripts/eval_mind.py's 'true' arm). Not a baseline -- the thing "
                "A24 compares against, paired question by question with the three arms below.",
    "gold_text": "the question's own support lines, verbatim and in the order they were told, in the prompt of the "
                 "published model (ReaderModel.adapters_off()). The upper bound for a memory system with perfect "
                 "retrieval and no compression. On a never-told question there is no support line, so this arm IS "
                 "'no_facts' there, by construction.",
    "recalled_text": "the lines behind the entries this run's memory actually recalled for that question, in their "
                     "original words and in the recalled order, in the prompt of the same published model. The arm "
                     "the row is judged on: the same retrieval as system_latent with a different readout.",
    "no_facts": "closed book: the same prompt frame with an empty fact list. What the published model says from its "
                "own weights, which on a told world of invented names is mostly what it invents.",
}


# --------------------------------------------------------------------------------------
# The prompts. Data, not code paths, so the artefact can carry them verbatim.
# --------------------------------------------------------------------------------------

SYSTEM_TURN = ("You answer questions about things the user has told you earlier. You use the facts you are given "
               "and nothing else, and you never guess.")

RULES_SPAN = (
    "Rules:\n"
    "- Answer from the facts above and from nothing else.\n"
    "- Give the shortest answer that is correct: the name, number or phrase itself, with no sentence around it "
    "and no explanation.\n"
    "- If two facts disagree, the later one is the current one.\n"
    f"- If the facts above do not answer the question, reply with exactly: {IDK}"
)
RULES_SENTENCE = (
    "Rules:\n"
    "- Answer from the facts above and from nothing else.\n"
    "- Answer in one short sentence that contains the answer.\n"
    "- If two facts disagree, the later one is the current one.\n"
    f"- If the facts above do not answer the question, reply with exactly: {IDK}"
)
FRAME = "Facts I have told you, oldest first:\n{facts}\n\nQuestion: {question}\n\n{rules}"
NO_FACTS_LINE = "(none)"

# Two worked turns for the few-shot variant. **Invented content, nowhere in the data**: the
# generator's pools are checked against them at startup (`exemplar_leak`) and a collision is a
# crash, because a baseline that has seen a test answer in its own prompt is not a baseline.
EXEMPLAR_FACTS = ("My colleague Perrin's favourite sandwich is smoked aubergine.",
                  "The spare key is under the blue plant pot.",
                  "My bicycle is a Tremont Kestrel.")
EXEMPLARS = (
    (EXEMPLAR_FACTS, "Where is the spare key?", "under the blue plant pot"),
    (EXEMPLAR_FACTS[:2], "What colour is my bicycle?", IDK),
)


@dataclass(frozen=True)
class Variant:
    """One way of asking. ``rules`` is the instruction block; ``examples`` are chat turns that
    go before the real one, and are empty for a zero-shot variant."""

    name: str
    rules: str
    examples: tuple = ()
    what: str = ""


VARIANTS = {
    "span": Variant("span", RULES_SPAN, (),
                    "zero-shot; asks for the shortest answer, which is the form the suite's gold answers take "
                    "and so the strongest variant under token F1"),
    "fewshot": Variant("fewshot", RULES_SPAN, EXEMPLARS,
                       "the same rules with two worked turns in front of them, one answerable and one not, on "
                       "invented facts that appear nowhere in the data. Fixes the output format and shows the "
                       "abstention being used, which is the usual reason a zero-shot baseline under-reads"),
    "sentence": Variant("sentence", RULES_SENTENCE, (),
                        "the same frame asking for one short sentence instead of a span. Reads low under token F1 "
                        "and normally under containment, which is why every cell carries both"),
}
DEFAULT_VARIANTS = ("span", "fewshot")

ANSWER_POSTPROCESS = ("remove a <think>...</think> block if present (an unclosed one removes everything after it, "
                      "since a budget that ran out mid-thought concluded nothing); strip; drop a leading 'Answer:' "
                      "/ 'A:' label; take the first non-empty line; strip wrapping quotes. Applied identically to "
                      "every arm and every variant, and to nothing else -- any answer-shaped trimming beyond this "
                      "would be scoring help given to one side. The think-strip is a no-op on output that has no "
                      "block, so every non-thinking arm is scored exactly as before it existed (2026-09-22).")


def render_facts(facts) -> str:
    """The fact block of a prompt: one line each, in the order given, or ``(none)``.

    The frame is the **same** for an arm with no facts as for an arm with five, so the only
    difference between the arms is the facts themselves. An arm that said "you were told
    nothing" would be a different instruction, and the never-told cell would move for a reason
    that is not the memory's.
    """
    lines = [str(f).strip() for f in (facts or []) if str(f).strip()]
    return "\n".join(f"- {line}" for line in lines) if lines else NO_FACTS_LINE


def user_turn(variant: Variant, facts, question: str) -> str:
    return FRAME.format(facts=render_facts(facts), question=str(question).strip(), rules=variant.rules)


def messages_for(variant: Variant, facts, question: str) -> list[dict]:
    """The chat turns of one question: a system turn, the variant's worked examples, the ask."""
    out = [{"role": "system", "content": SYSTEM_TURN}]
    for ex_facts, ex_question, ex_answer in variant.examples:
        out.append({"role": "user", "content": user_turn(variant, ex_facts, ex_question)})
        out.append({"role": "assistant", "content": ex_answer})
    out.append({"role": "user", "content": user_turn(variant, facts, question)})
    return out


def chat_text(tok, messages: list[dict], *, thinking: bool = False) -> str:
    """The turns through the model's **own** chat template, which is the whole point of the row:
    an instruct model asked in the form it was tuned for. A tokenizer with no template (a test
    stand-in) falls back to a plain transcript, and the artefact records which was used.

    ``thinking`` is passed to the template as ``enable_thinking`` **explicitly, both ways**
    (2026-09-22). Qwen3's template defaults its reasoning monologue on and Qwen2.5's has no such
    variable, so a call that omits the argument means "think" on one family and nothing on the
    other — which is how the thirty-turn transcript lost twelve turns before the flag was found.
    Off is the default here because every other number in this repository is off. On is the arm
    that asks whether a model that reasons in text can reason *over recalled memories*, which
    nothing here has ever measured: the one run with thinking on was confounded by a 64-token
    budget the monologue consumed. A thinking run needs a budget to think in; the config says so.
    """
    if not getattr(tok, "chat_template", None):
        return "\n\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\n\nassistant:"
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                   enable_thinking=bool(thinking))


THINK_OPEN, THINK_CLOSE = "<think>", "</think>"


def strip_thinking(text: str) -> str:
    """What the model *concludes*, with what it *mutters* removed (row A30, 2026-09-22).

    A reasoning model's output is ``<think>…</think>`` and then the answer. Scoring the whole
    string scores the monologue, which contains the right answer far more often than the
    conclusion does and would flatter a thinking arm for the wrong reason — the thirty-turn
    transcript's turn 13 said "Paris" twice inside its think block and never to the user, and
    the rubric rightly scored that turn as not answered. So the block goes, closed or not: an
    **unclosed** block means the budget ran out mid-thought and nothing was concluded, which is
    scored as the empty answer it is rather than as whatever the monologue was mid-sentence on.
    A string with no block is returned unchanged, so every non-thinking arm is untouched.
    """
    s = str(text)
    start = s.find(THINK_OPEN)
    if start < 0:
        return s
    end = s.find(THINK_CLOSE, start)
    if end < 0:
        return s[:start]
    return s[:start] + s[end + len(THINK_CLOSE):]


def clean_answer(text: str) -> str:
    """The model's words, trimmed the same way for every arm (``ANSWER_POSTPROCESS``)."""
    out = strip_thinking(str(text)).strip()
    for label in ("answer:", "a:"):
        if out.lower().startswith(label):
            out = out[len(label):]
            break
    out = out.strip()
    for line in out.split("\n"):
        if line.strip():
            out = line.strip()
            break
    else:
        out = ""
    return out.strip('"').strip("'").strip()


def exemplar_leak(units) -> dict:
    """The few-shot prompt may not contain a test answer or a test line. Checked, not asserted:
    a baseline whose prompt holds an answer to a question it is about to be asked is not a
    baseline, and this is the cheapest place to find out.

    The abstention is excluded on purpose -- it is the gold answer of every never-told question
    and showing the model *how to refuse* is the instruction, not a leak.
    """
    answers = {ER.normalize_answer(a) for u in units for q in u.questions for a in q["answers"]}
    lines = {ln["text"].strip() for u in units for ln in u.lines}
    said = [a for _f, _q, a in EXEMPLARS if not ER.is_abstention(a)]
    facts = {f.strip() for ex_facts, _q, _a in EXEMPLARS for f in ex_facts}
    bad_answers = sorted({a for a in said if ER.normalize_answer(a) in answers})
    bad_facts = sorted(facts & lines)
    if bad_answers or bad_facts:
        raise SystemExit(
            f"the few-shot prompt leaks: answers {bad_answers}, lines {bad_facts}. Change EXEMPLARS in "
            "scripts/bench_nomemory.py; a baseline that was shown a test answer is not a baseline.")
    return {"exemplar_answers_checked": said, "exemplar_facts_checked": sorted(facts),
            "gold_answers_in_split": len(answers), "lines_in_split": len(lines), "leaked": False,
            "note": "the abstention is excluded: it is every never-told question's gold answer, and showing the "
                    "model how to refuse is the instruction and not a leak"}


# --------------------------------------------------------------------------------------
# Controls
# --------------------------------------------------------------------------------------

PROBE_FACTS = ("My neighbour Vasterby's cat is called Wembley.",)
PROBE_QUESTION = "What is my neighbour Vasterby's cat called?"


def arm_liveness(reader, variant: Variant, *, max_len: int, thinking: bool = False) -> dict:
    """The mutant check for the arms: on one fixed probe, ``gold_text`` and ``no_facts`` must be
    **different prompts** and must give the published model **different logits**.

    If the facts never reached the prompt -- a frame that drops them, a renderer that returns the
    empty string, an arm that builds its own list -- every text arm would be the closed-book arm
    and this run would report "prompting the base model with the facts does not help" for a
    reason that has nothing to do with prompting. Refused rather than recorded, because a low
    baseline is the answer a reader of this artefact would believe.
    """
    import torch

    tok = reader.model.tok
    with_facts = chat_text(tok, messages_for(variant, PROBE_FACTS, PROBE_QUESTION), thinking=thinking)
    without = chat_text(tok, messages_for(variant, [], PROBE_QUESTION), thinking=thinking)
    if with_facts == without:
        raise SystemExit(
            "the gold_text and no_facts prompts for the probe are the same string: the facts are not reaching the "
            f"prompt. Probe fact {PROBE_FACTS[0]!r}; check render_facts/user_turn in {Path(__file__).name}.")
    body, head = BG.body_and_head(reader.model.lm)
    logits = []
    with torch.inference_mode(), reader.model.adapters_off():
        for text in (with_facts, without):
            ids = tok(text, return_tensors="pt", truncation=True, max_length=max_len,
                      add_special_tokens=not getattr(tok, "chat_template", None)).to(reader.model.device)
            logits.append(head(body(**ids).last_hidden_state[:, -1]).float())
    delta = float((logits[0] - logits[1]).abs().max())
    if not delta > 0.0:
        raise SystemExit(
            "the gold_text and no_facts prompts gave the published model identical logits on the probe: the arms "
            "are one arm, and every number below would be the closed-book number under three names.")
    return {"probe_question": PROBE_QUESTION, "probe_fact": PROBE_FACTS[0], "variant": variant.name,
            "prompts_differ": True, "max_abs_logit_delta": delta, "arms_differ": True,
            "greedy_first_token": [int(x.argmax()) for x in logits],
            "prompt_with_facts": with_facts, "prompt_without_facts": without}


def recall_reproduction(records_path, questions) -> dict:
    """Did this run recall what the suite recalled? Question by question, against a suite records
    file (``--suite-records``, the ``true`` arm of `scripts/eval_mind.py --records`).

    A reproduced recall is what makes ``recalled_text`` "the entries our memory actually
    returned" rather than "entries a second memory returned". Reported and not enforced: the two
    runs differ in one known way -- this one loads the checkpoint ``merge=False`` so the base arm
    is separable -- and an id set that agrees on nearly every question is the evidence the arm
    needs, while a disagreement is a finding to read rather than a crash.
    """
    want = {q.qid: q for q in questions}
    seen, same, n = 0, 0, 0
    examples = []
    for line in Path(records_path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("arm") != "true" or row.get("id") not in want:
            continue
        q = want[row["id"]]
        seen += 1
        n += len(row.get("recalled_ids") or [])
        if list(row.get("recalled_ids") or []) == list(q.recalled_ids):
            same += 1
        elif len(examples) < 5:
            examples.append({"id": q.qid, "suite": row.get("recalled_ids"), "here": q.recalled_ids})
    return {"records": str(records_path), "questions_matched": seen,
            "identical_recalled_ids": same,
            "rate": None if not seen else round(same / seen, 4),
            "suite_mean_recalled": None if not seen else round(n / seen, 3),
            "first_disagreements": examples,
            "note": "the suite's 'true' arm, by question id. Not a pass bar: this run loads the checkpoint "
                    "merge=False so the adapters stay separable for the base arm, which is a different (equal) "
                    "arithmetic and can move a cosine in the last decimal."}


# --------------------------------------------------------------------------------------
# The questions, and what each arm hands the model
# --------------------------------------------------------------------------------------

@dataclass
class Question:
    """One episode question, with the facts each arm will show and what the system itself said."""

    qid: str
    unit: str
    source: str
    kind: str
    question: str
    answers: list[str]
    stale_answers: list[str] = field(default_factory=list)
    gold_facts: list[str] = field(default_factory=list)
    recalled_facts: list[str] = field(default_factory=list)
    recalled_ids: list[int] = field(default_factory=list)
    n_unmapped: int = 0
    support_recalled: float | None = None
    system_pred: str = ""

    def facts_for(self, arm: str) -> list[str]:
        if arm == "gold_text":
            return self.gold_facts
        if arm == "recalled_text":
            return self.recalled_facts
        if arm == "no_facts":
            return []
        raise ValueError(f"arm must be one of {ARMS}, got {arm!r}")


def record_for(q: Question, pred: str, arm: str) -> dict:
    """One record, in **exactly** the shape `eval_mind.score` builds, so `eval_mind.breakdown`
    summarises this arm's cells with the same function and the same scorers the suite uses.

    `jepa.mind.data` through `eval_reader` for the span scorers and abstention, and
    `eval_mind.CONTAINS` for row A14's whole-token containment -- one implementation, so a
    baseline's number is comparable with the system's digit for digit.
    """
    stale = q.stale_answers
    return {"unit": q.unit, "id": q.qid, "arm": arm, "source": q.source, "kind": q.kind, "pred": pred,
            "em": ER.exact_match(pred, q.answers), "f1": ER.token_f1(pred, q.answers),
            "contains": EM.CONTAINS(pred, q.answers),
            "abstained": float(ER.is_abstention(pred)),
            "stale": float(bool(stale) and ER.exact_match(pred, stale) == 1.0),
            "stale_contains": float(bool(stale) and EM.CONTAINS(pred, stale) == 1.0
                                    and EM.CONTAINS(pred, q.answers) == 0.0),
            "n_facts": len(q.facts_for(arm)) if arm in ARMS else len(q.recalled_facts),
            "n_recalled": len(q.recalled_ids)}


def entry_texts(tells) -> dict[int, str]:
    """``entry id -> the sentence that was written into it``, over one episode's tells.

    `TellResult.sentences` and `TellResult.writes` are aligned, so this is the exact string the
    encoder saw -- not a paraphrase, not a reconstruction. When a line is written twice (a fact
    restated, or an update landing on the same address) the later sentence wins, which is what
    the entry now holds.
    """
    out: dict[int, str] = {}
    for tell in tells:
        said = list(tell.sentences) or [tell.text]
        for j, write in enumerate(tell.writes):
            if write.entry_id is not None:
                out[int(write.entry_id)] = said[j] if j < len(said) else tell.text
    return out


def recalled_texts(recalls, entry_text: dict[int, str]) -> tuple[list[str], int]:
    """``(the recalled entries' own words, how many had none)``, in the recalled order.

    The memory stores vectors and no text (`jepa.mind.types`: "the unit of memory is the vector,
    not the text pre-image"), so the words come back the way the suite's ``support_entries`` go
    out: through the entry ids `Mind.tell` handed each sentence. An entry with no sentence behind
    it is a composite written at sleep (row A11) and has no original words at all; it is
    **counted**, not silently dropped, because an arm quietly missing entries is an arm handed
    less than the system read.
    """
    out, missing = [], 0
    for r in recalls:
        text = entry_text.get(int(r.entry_id))
        if text is None:
            missing += 1
        else:
            out.append(text)
    return out, missing


def memory_pass(mind, units, *, k: int, max_new_tokens: int, ask_chunk: int, log=None) -> tuple[list[Question], dict]:
    """Tell every episode into a fresh memory, sleep once, ask -- `scripts/eval_mind.run_unit`'s
    own sequence -- and keep what each question recalled and what the system answered.

    This is the system arm and the source of ``recalled_text`` in one pass: the recall a baseline
    is handed is the recall the reader read, on the same memory, in the same order.
    """
    questions: list[Question] = []
    t0 = time.time()
    unmapped_total = 0
    for n, unit in enumerate(units, 1):
        mind.reset_memory()
        tells = mind.tell_many(unit.texts)
        entry_text = entry_texts(tells)
        mind.sleep()
        asked = [q["question"] for q in unit.questions]
        answers = []
        for s in range(0, len(asked), ask_chunk):
            answers.extend(mind.ask_many(asked[s:s + ask_chunk], k=k, max_new_tokens=max_new_tokens))
        for q, answer in zip(unit.questions, answers):
            support = unit.lines_of(q["support"])
            want = {e for i in support for e in tells[i].entry_ids}
            got, missing = recalled_texts(answer.recalled, entry_text)
            unmapped_total += missing
            questions.append(Question(
                qid=q["qid"], unit=unit.uid, source=unit.source, kind=q["kind"], question=q["question"],
                answers=list(q["answers"]), stale_answers=list(q.get("stale_answers") or []),
                gold_facts=[unit.texts[i] for i in support],
                recalled_facts=got, n_unmapped=missing,
                recalled_ids=[int(r.entry_id) for r in answer.recalled],
                support_recalled=None if not want else float(bool(want & {int(r.entry_id)
                                                                          for r in answer.recalled})),
                system_pred=answer.text))
        if log and (n % 10 == 0 or n == len(units)):
            log(f"  [memory] {n}/{len(units)} episodes, {len(questions)} questions, {time.time() - t0:.0f}s")
    hit = [q.support_recalled for q in questions if q.support_recalled is not None]
    stats = {
        "units": len(units), "questions": len(questions), "seconds": round(time.time() - t0, 2),
        "mean_recalled": round(float(np.mean([len(q.recalled_ids) for q in questions])), 3) if questions else None,
        "mean_recalled_texts": round(float(np.mean([len(q.recalled_facts) for q in questions])), 3)
        if questions else None,
        "support_recall_at_k": round(float(np.mean(hit)), 4) if hit else None,
        "recalled_entries_with_no_line": unmapped_total,
        "questions_with_no_recall": sum(1 for q in questions if not q.recalled_ids),
        "note": "one fresh memory per episode, told in order, one sleep, then asked -- scripts/eval_mind.run_unit's "
                "sequence. support_recall_at_k here is over the questions that name a support fact, as the suite's "
                "is. recalled_entries_with_no_line counts composites (row A11), which have no original words.",
    }
    return questions, stats


# --------------------------------------------------------------------------------------
# Generation
# --------------------------------------------------------------------------------------

def end_ids(lm, tok) -> set[int]:
    """Every token id that ends a generation: the model's generation config's end-of-sequence
    id(s) -- Qwen3 names two -- and the tokenizer's own."""
    ids = getattr(getattr(lm, "generation_config", None), "eos_token_id", None)
    ids = [] if ids is None else ([ids] if isinstance(ids, int) else list(ids))
    if tok.eos_token_id is not None:
        ids.append(tok.eos_token_id)
    return {int(i) for i in ids}


def generate_texts(lm, tok, prompts: list[str], *, batch_size: int, device, max_new_tokens: int,
                   max_len: int, templated: bool, progress=None, detail: list | None = None) -> list[str]:
    """Greedy generation over already-built prompt strings.

    **Left**-padded and left-truncated, so every row's last position is a real token (``generate``
    derives the positions from the mask) and a prompt too long loses its oldest fact rather than
    the question it is about. Batched shortest-first so a batch's padding is its own.

    ``detail`` (row A53 J0), when a list is passed, is extended with one dict per prompt in the
    caller's order: ``raw``, the decoded text before `clean_answer`; ``new_tokens``, the tokens
    generated up to and including the first end-of-sequence token (`end_ids`); ``hit_budget``,
    True when none came within ``max_new_tokens``. That is what a cost per answer and a count of
    answers the budget cut are read from. With the default None nothing extra is computed.
    """
    import torch

    was_side, was_trunc = tok.padding_side, tok.truncation_side
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = tok.truncation_side = "left"
    out = [""] * len(prompts)
    stops = None if detail is None else end_ids(lm, tok)
    info: list[dict | None] = [None] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    done, t0 = 0, time.time()
    try:
        with torch.inference_mode():
            for s in range(0, len(order), batch_size):
                idx = order[s:s + batch_size]
                enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True, truncation=True,
                          max_length=max_len, add_special_tokens=not templated).to(device)
                got = lm.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                  pad_token_id=tok.pad_token_id)
                new = got[:, enc["input_ids"].shape[1]:]
                for row, i in enumerate(idx):
                    raw = tok.decode(new[row], skip_special_tokens=True)
                    out[i] = clean_answer(raw)
                    if stops is not None:
                        ids = [int(t) for t in new[row].tolist()]
                        end = next((j for j, t in enumerate(ids) if t in stops), None)
                        info[i] = {"raw": raw, "new_tokens": len(ids) if end is None else end + 1,
                                   "hit_budget": end is None}
                done += len(idx)
                if progress is not None and (done % 200 < len(idx) or done == len(order)):
                    progress(done, len(order), time.time() - t0)
    finally:
        tok.padding_side, tok.truncation_side = was_side, was_trunc
    if detail is not None:
        detail.extend(info)
    return out


def run_arm(reader, questions: list[Question], variant: Variant, arm: str, *, batch_size: int,
            max_new_tokens: int, max_len: int, n_boot: int, seed: int, log=None,
            thinking: bool = False) -> dict:
    """One arm, one variant, every question: the published model's answers and their cells.

    The whole pass is inside `ReaderModel.adapters_off()`, so the weights are the published
    instruct model's and the memory is inert -- nothing assembles a soft token or a KV prefix,
    and the prompt is plain text through the base model's own chat template.
    """
    tok = reader.model.tok
    templated = bool(getattr(tok, "chat_template", None))
    prompts = [chat_text(tok, messages_for(variant, q.facts_for(arm), q.question), thinking=thinking)
               for q in questions]
    t0 = time.time()

    def say(done, total, seconds):
        if log:
            log(f"  [{variant.name}/{arm}] {done}/{total} in {seconds:6.1f}s")

    with reader.model.adapters_off():
        preds = generate_texts(reader.model.lm, tok, prompts, batch_size=batch_size,
                               device=reader.model.device, max_new_tokens=max_new_tokens,
                               max_len=max_len, templated=templated, progress=say)
    records = [record_for(q, p, arm) for q, p in zip(questions, preds)]
    return {
        "arm": arm, "variant": variant.name, "what": ARM_WHAT[arm], "n": len(records),
        "seconds": round(time.time() - t0, 2),
        "chat_template": templated,
        "mean_facts_in_prompt": round(float(np.mean([r["n_facts"] for r in records])), 3) if records else None,
        "questions_with_no_facts": sum(1 for r in records if r["n_facts"] == 0),
        "example_prompt": prompts[0][:4000] if prompts else None,
        "metrics": EM.breakdown(records, n_boot=n_boot, seed=seed),
        "records": records,
    }


def system_block(questions: list[Question], *, n_boot: int, seed: int) -> dict:
    """The shipped system's own cells over this run's memory: the comparison, not a baseline."""
    records = [record_for(q, q.system_pred, SYSTEM_ARM) for q in questions]
    return {"arm": SYSTEM_ARM, "what": ARM_WHAT[SYSTEM_ARM], "n": len(records),
            "metrics": EM.breakdown(records, n_boot=n_boot, seed=seed), "records": records}


# --------------------------------------------------------------------------------------
# Reading the result
# --------------------------------------------------------------------------------------

def cell(block: dict, kind: str | None, field_name: str):
    """One number out of a block's cells: ``kind`` None is the pool, otherwise ``by_kind``."""
    metrics = (block or {}).get("metrics") or {}
    got = metrics.get("overall") if kind is None else (metrics.get("by_kind") or {}).get(kind)
    return ((got or {}).get(field_name) or {}).get("value")


def paired_diff(a: list[float], b: list[float], *, n_boot: int, seed: int, labels=("a", "b")) -> dict:
    """``mean(a) - mean(b)`` over the **same** questions, with a bootstrap interval over them,
    the win/loss counts and the exact two-sided sign test. The arms answer one question list, so
    the difference is paired and does not have to be read off two runs' confidence intervals."""
    x, y = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if x.shape != y.shape:
        raise ValueError(f"the arms answered different question counts: {x.shape} and {y.shape}")
    if x.size == 0:
        return {"value": None, "lo": None, "hi": None, "n": 0}
    value = float(x.mean() - y.mean())
    out = {"value": value, "lo": value, "hi": value, "n": int(x.size), "labels": list(labels)}
    if x.size > 1 and n_boot > 0:
        rng = np.random.default_rng(seed)
        draws = np.empty(n_boot, dtype=np.float64)
        chunk = max(1, min(n_boot, 2_000_000 // x.size))
        for s in range(0, n_boot, chunk):
            stop = min(n_boot, s + chunk)
            idx = rng.integers(0, x.size, size=(stop - s, x.size))
            draws[s:stop] = x[idx].mean(axis=1) - y[idx].mean(axis=1)
        lo, hi = np.quantile(draws, [0.025, 0.975])
        out["lo"], out["hi"] = float(lo), float(hi)
    won, lost = int(np.sum(x > y)), int(np.sum(x < y))
    out.update({f"{labels[0]}_won": won, f"{labels[1]}_won": lost, "tied": int(x.size - won - lost),
                "sign_test_p": BG.mcnemar_exact(won, lost)})
    return out


def pick_headline(results: dict, *, arm: str = "recalled_text") -> dict:
    """The better prompt variant, and whether the two ways of being better disagree.

    The row's bar is A1 -- the ``single`` cell's token F1 -- so that is what the headline is
    picked on, and it is named rather than implied. The never-told cell is read beside it
    (``idk``'s abstain recall), because a variant that answers more also refuses less, and a
    headline chosen on one of those alone is the flattery this row was written to prevent.
    """
    scored = []
    for name, arms in results.items():
        block = (arms or {}).get(arm)
        if not block:
            continue
        scored.append({"variant": name,
                       "f1_single": cell(block, "single", "f1"),
                       "f1_answerable": cell(block, None, "f1_answerable"),
                       "abstain_recall_idk": cell(block, "idk", "abstain_recall")})
    if not scored:
        return {"arm": arm, "variants": [], "headline": None}
    def key(row, name):
        return -1.0 if row[name] is None else row[name]
    by_f1 = max(scored, key=lambda r: key(r, "f1_single"))
    by_idk = max(scored, key=lambda r: key(r, "abstain_recall_idk"))
    return {"arm": arm, "variants": scored, "headline": by_f1["variant"],
            "chosen_on": "the single-fact cell's token F1, which is row A1's own number and A24's bar",
            "best_on_never_told": by_idk["variant"],
            "variants_disagree": by_f1["variant"] != by_idk["variant"],
            "note": "both variants are in `results` whichever way this went; a disagreement means the better "
                    "prompt on answerable questions is the worse one on questions about things never told, and "
                    "the pair is the result."}


def a24(report: dict, questions: list[Question], *, n_boot: int, seed: int, published_a1: float) -> dict:
    """The row, with its bar, its floor, its ceiling and the paired difference it is about."""
    head = (report.get("headline") or {}).get("headline")
    arms = (report.get("results") or {}).get(head) or {}
    system = report.get(SYSTEM_ARM) or {}
    text = arms.get("recalled_text") or {}
    gold = arms.get("gold_text") or {}
    none = arms.get("no_facts") or {}
    single = [i for i, q in enumerate(questions) if q.kind == "single"]
    by_arm = {}
    for name, block in (("system_latent", system), ("recalled_text", text), ("gold_text", gold),
                        ("no_facts", none)):
        if block:
            by_arm[name] = [float(block["records"][i]["f1"]) for i in single]
    diff = (paired_diff(by_arm["system_latent"], by_arm["recalled_text"], n_boot=n_boot, seed=seed,
                        labels=("system_latent", "recalled_text"))
            if {"system_latent", "recalled_text"} <= set(by_arm) else None)
    value = cell(text, "single", "f1")
    return {
        "what": "the latent readout against naive prompting of the published model with the same retrieval, on "
                "A1's own cell (told facts among noise, one sleep, paraphrased questions; kind 'single')",
        "headline_variant": head,
        "bar": {"value": published_a1, "direction": "ge",
                "what": "the shipped system's A1 as published in docs/plan/endgame.md; the recalled_text arm must "
                        "not be above it"},
        "system_A1_f1_this_run": cell(system, "single", "f1"),
        "recalled_text_f1_single": value,
        "floor_no_facts_f1_single": cell(none, "single", "f1"),
        "ceiling_gold_text_f1_single": cell(gold, "single", "f1"),
        "passes": None if value is None else bool(published_a1 >= value),
        "paired_system_minus_recalled_text": diff,
        "difference": None if value is None or cell(system, "single", "f1") is None else
        round(cell(system, "single", "f1") - value, 4),
        "difference_means": "positive: the latent readout reads the same recall better than the published model "
                            "reads it as text, and is worth that much. Negative: the latent readout is COSTING "
                            "that much against naive prompting, and this number belongs beside every other one "
                            "in the acceptance table.",
        "never_told": {name: {"abstain_recall": cell(block, "idk", "abstain_recall"),
                              "f1_idk": cell(block, "idk", "f1")}
                       for name, block in (("system_latent", system), ("recalled_text", text),
                                           ("gold_text", gold), ("no_facts", none)) if block},
        "answerable": {name: {"f1_answerable": cell(block, None, "f1_answerable"),
                              "contains_answerable": cell(block, None, "contains_answerable"),
                              "answer_rate_answerable": cell(block, None, "answer_rate_answerable")}
                       for name, block in (("system_latent", system), ("recalled_text", text),
                                           ("gold_text", gold), ("no_facts", none)) if block},
        "read_together": "the answerable and never-told rows above are one result. A prompted base model invents "
                         "where ours refuses, so an answerable cell quoted without its never-told twin is an "
                         "argument and not a measurement.",
        "confounds": [
            "system_latent and recalled_text differ in TWO things, not one: the representation (the reader reads "
            "the entries' latents, the baseline reads their original words) and the training (the reader's two "
            "adapters were trained on memory question-answering, the published model was not). A gap either way "
            "is the two together, and neither reading -- 'the latent readout costs accuracy' or 'the training is "
            "worth more than the compression loses' -- can be separated off this run alone. What would separate "
            "them is a published model reading the RECONSTRUCTIONS of the same entries (the A14 bridge's arm) "
            "beside this one.",
            "on a never-told question there is no support line, so gold_text IS no_facts there and is not a "
            "ceiling on that cell -- only on the answerable ones.",
            "the checkpoint is loaded merge=False so the adapters stay separable for the base arm. That is the "
            "same arithmetic as the merged load the suite uses, but not bit for bit, so system_latent may differ "
            "from the shipped run in the last decimal.",
        ],
    }


# --------------------------------------------------------------------------------------
# Artefacts
# --------------------------------------------------------------------------------------

def strip_records(report: dict) -> dict:
    """The report as written to JSON: per-question records go to ``--records``, not into it.

    1,710 questions x 3 arms x 2 variants is 10,000 records, and a 20 MB artefact nobody opens
    is not an artefact. Every cell above them is computed from exactly these records.
    """
    out = json.loads(json.dumps(report, default=str))
    for block in list((out.get("results") or {}).values()):
        for arm in block.values():
            arm.pop("records", None)
    if SYSTEM_ARM in out:
        out[SYSTEM_ARM].pop("records", None)
    return out


def write_records(path, report: dict) -> int:
    rows = []
    for variant, arms in (report.get("results") or {}).items():
        for block in arms.values():
            rows.extend({**r, "variant": variant} for r in block.get("records") or [])
    rows.extend({**r, "variant": None} for r in (report.get(SYSTEM_ARM) or {}).get("records") or [])
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(json.dumps(r, default=str) + "\n" for r in rows), encoding="utf-8")
    return len(rows)


def render_markdown(report: dict) -> str:
    cfg = report["config"]
    row = report.get("A24") or {}
    lines = ["# A24 — the memory layer against prompting the same model with the facts as text",
             "",
             f"`{cfg['checkpoint']}` ({cfg['model_id']}) at git `{(report.get('git_head') or '?')[:12]}`, "
             f"{cfg['device']}, seed {cfg['seed']}, {report.get('seconds_total', 0):.0f}s total.",
             "",
             "The three text arms are the **published instruct model**, weight for weight "
             "(`ReaderModel.adapters_off()`, decision 20), prompted through its own chat template. "
             "`system_latent` is the shipped system over the same memory, in the same run, so every "
             "difference below is paired question by question.",
             ""]
    head = row.get("headline_variant")
    lines += [f"Headline prompt variant: **{head}** — {(report.get('headline') or {}).get('chosen_on', '')}. "
              f"Variants disagree on the never-told cell: "
              f"**{(report.get('headline') or {}).get('variants_disagree')}**.", ""]
    lines += ["| arm | A1 cell (single) F1 | F1 answerable | contains answerable | abstain recall (never told) |",
              "|---|---|---|---|---|"]
    arms = (report.get("results") or {}).get(head) or {}
    for name, block in [(SYSTEM_ARM, report.get(SYSTEM_ARM))] + [(a, arms.get(a)) for a in ARMS]:
        if not block:
            continue
        lines.append(f"| {name} | {_v(cell(block, 'single', 'f1'))} | {_v(cell(block, None, 'f1_answerable'))} | "
                     f"{_v(cell(block, None, 'contains_answerable'))} | "
                     f"{_v(cell(block, 'idk', 'abstain_recall'))} |")
    lines += ["", f"**The row.** The shipped system's published A1 is {row.get('bar', {}).get('value')}; "
                  f"this run's own A1 is {_v(row.get('system_A1_f1_this_run'))} (the reproduction control). "
                  f"The recalled-text arm reads {_v(row.get('recalled_text_f1_single'))}, between the "
                  f"closed-book floor {_v(row.get('floor_no_facts_f1_single'))} and the gold-text ceiling "
                  f"{_v(row.get('ceiling_gold_text_f1_single'))}.", ""]
    diff = row.get("paired_system_minus_recalled_text") or {}
    if diff.get("value") is not None:
        lines += [f"**What the latent readout is worth**, paired over the {diff.get('n')} single-fact questions: "
                  f"{diff['value']:+.3f} [{diff['lo']:.3f}, {diff['hi']:.3f}] F1, "
                  f"{diff.get('system_latent_won')} won / {diff.get('recalled_text_won')} lost / "
                  f"{diff.get('tied')} tied, sign test p = {diff.get('sign_test_p', float('nan')):.4f}. "
                  + row.get("difference_means", ""), ""]
    lines += ["Every variant's every arm is in the JSON with its per-source and per-kind cells, both scorers "
              "(span F1/EM and containment) and every prompt verbatim.", ""]
    controls = report.get("controls") or {}
    live = controls.get("arm_liveness") or {}
    adapters = controls.get("adapter_liveness") or {}
    lines += [f"Controls: switching the adapters off moved the logits by "
              f"{adapters.get('max_abs_logit_delta', float('nan')):.4f} over "
              f"{adapters.get('lora_layers', '?')} adapted layers, so the base arm is a different model; the "
              f"gold-text and no-facts prompts for a fixed probe moved them by "
              f"{live.get('max_abs_logit_delta', float('nan')):.4f}, so the facts reach the prompt. "
              "A zero in either would have stopped the run.", ""]
    repro = controls.get("recall_reproduction")
    if repro:
        lines.append(f"Recall reproduction against `{repro.get('records')}`: "
                     f"{repro.get('identical_recalled_ids')}/{repro.get('questions_matched')} questions recalled "
                     f"exactly the same entry ids (rate {repro.get('rate')}).")
    return "\n".join(lines) + "\n"


def _v(x, digits: int = 3) -> str:
    return "-" if x is None else f"{x:.{digits}f}"


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt", required=True, help="a reader checkpoint; its base model and tokenizer are the "
                                                  "baseline, and its compressor drives the memory")
    ap.add_argument("--worth", default=None, help="checkpoints/mind-worth.npz, the trained write gate the suite uses")
    ap.add_argument("--episodes", default="data/mind/episodes_test.jsonl",
                    help="the suite's episode file: A1, A2, A3 and the never-told cell are all scored here")
    ap.add_argument("--json", required=True)
    ap.add_argument("--md", default=None)
    ap.add_argument("--records", default=None, help="optional JSONL of every arm's per-question predictions")
    ap.add_argument("--suite-records", default=None,
                    help="a suite --records file to check this run's recall against (the control that makes "
                         "'the same recall the suite performs' a checked claim)")
    ap.add_argument("--variants", type=csv_list(str, choices=sorted(VARIANTS)), nargs="+", default=[],
                    help=f"prompt variants, at least two; default {','.join(DEFAULT_VARIANTS)}")
    ap.add_argument("--arms", type=csv_list(str, choices=ARMS), nargs="+", default=[])
    ap.add_argument("--limit", type=int, default=None, help="episodes; the suite runs 150")
    ap.add_argument("--limit-questions", type=int, default=None, help="questions per episode")
    ap.add_argument("--k", type=int, default=4, help="entries recalled per question; the suite's default is 4")
    ap.add_argument("--second-look", action="store_true",
                    help="the suite's setting (configs/e2e-qwen.json passes it): a refused question is asked again")
    ap.add_argument("--sleep-every", type=int, default=0)
    ap.add_argument("--batch", type=int, default=8, help="baseline generation batch; small, this is a 6 GB card")
    ap.add_argument("--reader-batch", type=int, default=16, help="the system arm's reader batch")
    ap.add_argument("--ask-chunk", type=int, default=64)
    ap.add_argument("--max-new-tokens", type=int, default=32, help="the baseline's answer length")
    ap.add_argument("--thinking", action="store_true",
                    help="pass enable_thinking=True to the chat template, so a reasoning model reasons in text "
                         "before answering from the recalled entries. Off by default, like every other number "
                         "here. A thinking run needs --max-new-tokens large enough to hold the monologue AND "
                         "the answer -- the one earlier run with it on had 64 and lost twelve turns to that")
    ap.add_argument("--system-max-new-tokens", type=int, default=24, help="the suite's own value for the reader")
    ap.add_argument("--max-len", type=int, default=1024, help="prompt truncation, from the left")
    ap.add_argument("--published-a1", type=float, default=0.803,
                    help="the shipped system's A1 from docs/plan/endgame.md, which is A24's bar")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    def log(message):
        if not args.quiet:
            print(message, flush=True)

    # Before the model is loaded, so a config that asks for one prompt fails in a second and not
    # after five minutes of weights.
    names = []
    for name in (flatten(args.variants) or list(DEFAULT_VARIANTS)):  # the order asked for, deduped
        if name not in names:
            names.append(name)
    if len(names) < 2:
        raise SystemExit(f"row A24 asks for at least two prompt variants and got {names}: a single prompt is the "
                         "confound this row was written to remove")
    variants = [VARIANTS[v] for v in names]
    arms = [a for a in ARMS if a in set(flatten(args.arms) or ARMS)]
    t_start = time.time()

    units = EM.read_episodes(args.episodes, limit=args.limit, limit_questions=args.limit_questions, seed=args.seed)
    if not units:
        raise SystemExit(f"{args.episodes} holds no episodes")
    leak = exemplar_leak(units)

    import torch

    from jepa.encoder import pick_device
    from jepa.mind.system import Mind

    device = pick_device(args.device)
    mind = Mind.load(args.ckpt, device=str(device), worth_path=args.worth, merge=False, k=args.k,
                     second_look=args.second_look, sleep_every=args.sleep_every or None,
                     max_new_tokens=args.system_max_new_tokens, batch_size=args.reader_batch)
    reader = mind.reader
    if reader.model.lora_merged:
        raise SystemExit(f"{args.ckpt} was loaded merged; the baseline arms need the adapters separable "
                         "(Mind.load(merge=False)) or 'adapters off' is not the published model")

    report = {
        "script": "scripts/bench_nomemory.py",
        "row": "A24",
        "question": "does prompting the published base model with the same facts as text beat the memory layer?",
        "git_head": BG.git_head(),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config": {
            "checkpoint": str(args.ckpt), "checkpoint_sha256": BG.sha256_file(args.ckpt),
            "worth": args.worth, "episodes": str(args.episodes),
            "episodes_sha256": ER.sha256_file(args.episodes),
            "model_id": reader.model.cfg.lm, "backbone": reader.model.cfg.backbone,
            "encoder_form": reader.model.cfg.encoder_form, "memory_injection": reader.model.cfg.memory_injection,
            "device": str(device), "dtype": str(next(reader.model.lm.parameters()).dtype),
            "merge": False, "k": args.k, "second_look": bool(args.second_look),
            "sleep_every": args.sleep_every or None,
            "limit": args.limit, "limit_questions": args.limit_questions,
            "variants": names, "arms": arms, "batch": args.batch, "reader_batch": args.reader_batch,
            "max_new_tokens": args.max_new_tokens, "system_max_new_tokens": args.system_max_new_tokens,
            "thinking": bool(args.thinking),
            "max_len": args.max_len, "boot": args.boot, "seed": args.seed,
            "published_a1": args.published_a1,
        },
        "questions_from": "the episode questions of the suite's own episode file. A24's bar is A1, and A1, A2, A3 "
                          "and the two-hop cell are all scored there; data/mind/test.jsonl is read by the suite "
                          "only to build the A4 SQuAD memory, and the never-told cell exists only in the episodes.",
        "arms": {name: ARM_WHAT[name] for name in (SYSTEM_ARM, *arms)},
        "scoring": f"jepa.mind.data through eval_reader ({ER.SCORING}) and eval_mind.CONTAINS, summarised by "
                   "eval_mind.breakdown -- the suite's own cells, per source and per kind, with both scorers",
        "versions": BG.versions(),
        "prompts": {v.name: {"what": v.what, "system_turn": SYSTEM_TURN, "frame": FRAME, "rules": v.rules,
                             "no_facts_line": NO_FACTS_LINE,
                             "examples": [{"facts": list(f), "question": q, "answer": a} for f, q, a in v.examples],
                             "rendered": chat_text(reader.model.tok,
                                                   messages_for(v, PROBE_FACTS, PROBE_QUESTION),
                                                   thinking=args.thinking)}
                    for v in variants},
        "answer_postprocess": ANSWER_POSTPROCESS,
        "controls": {"exemplar_leak": leak},
        "results": {},
    }
    report["controls"]["adapter_liveness"] = BG.adapter_liveness(reader)
    report["controls"]["arm_liveness"] = arm_liveness(reader, variants[0], max_len=args.max_len,
                                                      thinking=args.thinking)
    BG.write_json(args.json, strip_records(report))

    log(f"[memory] {len(units)} episodes through the whole system (k={args.k}, "
        f"second_look={bool(args.second_look)})")
    questions, stats = memory_pass(mind, units, k=args.k, max_new_tokens=args.system_max_new_tokens,
                                   ask_chunk=args.ask_chunk, log=log)
    report["memory"] = stats
    report["questions"] = {"n": len(questions),
                           "by_kind": {k: sum(1 for q in questions if q.kind == k)
                                       for k in EM.KINDS if any(q.kind == k for q in questions)},
                           "by_source": {s: sum(1 for q in questions if q.source == s)
                                         for s in sorted({q.source for q in questions})}}
    report[SYSTEM_ARM] = system_block(questions, n_boot=args.boot, seed=args.seed)
    if args.suite_records:
        report["controls"]["recall_reproduction"] = recall_reproduction(args.suite_records, questions)
    BG.write_json(args.json, strip_records(report))

    for variant in variants:
        report["results"].setdefault(variant.name, {})
        for arm in arms:
            log(f"[{variant.name}/{arm}] {len(questions)} questions through the published model")
            report["results"][variant.name][arm] = run_arm(
                reader, questions, variant, arm, batch_size=args.batch, max_new_tokens=args.max_new_tokens,
                max_len=args.max_len, n_boot=args.boot, seed=args.seed, log=log, thinking=args.thinking)
            report["seconds_total"] = round(time.time() - t_start, 2)
            if device.type == "cuda":
                report["peak_gpu_mb"] = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
            report["headline"] = pick_headline(report["results"])
            report["A24"] = a24(report, questions, n_boot=args.boot, seed=args.seed,
                                published_a1=args.published_a1)
            BG.write_json(args.json, strip_records(report))

    report["seconds_total"] = round(time.time() - t_start, 2)
    report["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    if args.records:
        report["records_file"] = {"path": str(args.records), "rows": write_records(args.records, report)}
    BG.write_json(args.json, strip_records(report))
    text = render_markdown(strip_records(report))
    if args.md:
        Path(args.md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md).write_text(text, encoding="utf-8")
    log(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
