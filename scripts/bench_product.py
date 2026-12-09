#!/usr/bin/env python3
"""Row A38 step 2: what a user gets on standard benchmarks when the question goes through the
assistant -- `Mind.turn_detail` with the shipped flags, routing included -- against the plain
Qwen3-1.7B underneath it.

    .venv/bin/python scripts/bench_product.py --mode run --tasks gsm8k \\
        --arms base,product-today,product-v2,mutant,product-v2-think \\
        --json docs/log/a38-product-gsm8k.json --records docs/log/a38-product-gsm8k-records.jsonl --resume
    python3 scripts/bench_product.py --mode score --json docs/log/a38-product.json \\
        --md docs/log/a38-product.md --runs docs/log/a38-product-gsm8k.json,docs/log/a38-product-mc.json

Pre-registered 2026-10-01 before any code (`docs/plan/endgame.md`, "A38 step 2"); decision 34 put it
second in phase 6, after A39 v2's chat cap and loop stop.

**Why not `bench_general.py`.** Step 1 scored the language model directly: the log-likelihood of a
letter after a few-shot prompt, adapters on or off. A user does none of that. A user types the
question into the assistant, which splits it into sentences, routes each one (tell, ask or chat),
writes what reads like a fact into the memory, and answers the rest under the chat route's caps.
So every arm here is scored on what it **generates**, greedy, 0-shot, one user turn:

    mmlu, arc   the question, its options on lines "A. .." to "D. ..", then "Answer with the letter.";
                scored on the first option letter the reply gives (`first_letter`). Floor 0.25.
    hellaswag   the same, with "What is the most likely continuation of this text?" and the context
                as the question.
    gsm8k       the problem as written; scored on the final number (`final_number`). Floor 0.
    humaneval   "Complete the following Python function. ..." and the prompt in a code block; pass@1,
                the reply's code run against the problem's own tests in a subprocess with a timeout,
                no network and a temporary directory (`run_sandboxed`). Floor 0.

The items are A38 step 1's where they overlap: `bench_general`'s own selection functions and seed,
checked against its builders and against step 1's artefact before any model loads.

**The arms**, all on one loaded checkpoint, each question asked of each arm in the same words:

    base              Qwen3-1.7B as published: the reader's adapters off, its own chat template with
                      thinking off, no system message, no memory, 2,048 new tokens. The reference.
    product-today     `turn_detail` with the README's shipped line: chat replies capped at 64 tokens
                      and 1.8 s and trimmed to a sentence when cut. The floor.
    product-v2        `turn_detail` with A39 v2's chat settings: 2,048 new tokens, the loop stop and no
                      clock on the chat route. The product takes the clock off a chat turn by
                      streaming it (`bridge.TextBridge.chat_many`), exactly as the relay's chat verb
                      runs it, so the ask route's phrasing keeps its 1.8 s. And A41 v1's routing
                      (``Mind.whole_turn``): a question shaped like a task is read whole and sent to
                      the chat route as one message. The mutant and product-v2-think inherit both.
    product-v2-think  product-v2 with Qwen3's thinking on in the chat route, thinking and answer
                      sharing the 2,048 tokens, and the loop stop off (amended 2026-10-01 before step
                      3; step 2's think arm ran with it on). The think block is removed before
                      scoring and an unclosed one leaves nothing (row A30's rule).
    mutant            product-v2 with the reader's adapters forced on in the chat route. It must lose
                      GSM8K by more than 0.10 against product-v2 (step 1 measured -0.39 for the same
                      adapters), or this bench cannot see adapter damage and its "within 0.03" bar
                      means nothing.

**Routing is part of the product, so it is part of the score.** Every question is a new user's first
turn: the memory is reset, there is no history, and ``assistant=True``. On product-today
`turn_detail` splits the text at every line and sentence and routes each piece on its own, so a
pasted question is several turns and not one; the v2 arms read it whole first (row A41 v1,
``whole_turn`` per arm in ``arm_settings``). A question any piece of which went to *tell* or *ask*
is a product failure and is scored 0 (``correct``), as pre-registered; what the reply itself scored
is kept beside it (``reply_correct``), so what the routing costs and what the caps cost can be read
apart.

**Row A38 step 3** (pre-registered 2026-10-01, "why the chat route loses on GSM8K") adds one arm and
one slice. ``product-v2-plain`` is product-v2 with `TextBridge.plain_when_empty` on: a chat turn that
recalled nothing is asked with the identity line alone as its system message, where product-v2 asks
it under the memory framing and rules base never sees. ``--gsm8k-slice fresh`` asks the next 100
GSM8K problems in `bench_general`'s own seeded order instead of step 1's and step 2's 100, checked
against bench_general's builder and asserted disjoint from step 2's artefact (`fresh_slice_check`).
The rule is read there (`plain_rule`): plain - product-v2 >= +0.05 with the interval above 0 makes
plain the product setting, confirmed once on step 2's 100 against base (within 0.03):

    .venv/bin/python scripts/bench_product.py --mode run --tasks gsm8k --gsm8k-slice fresh \\
        --arms base,product-v2,product-v2-plain,product-v2-think \\
        --json docs/log/a38-step3.json --md docs/log/a38-step3.md --records docs/log/a38-step3-records.jsonl --resume

**Row A41 v2** (``--whole-turn v2``; v1 by default): the arms that read a question whole
(product-v2, product-v2-think, the mutant, product-v2-plain) read it with A41 v2's rule
(``Mind(whole_turn="v2")``, casual writing) instead of v1's. The arm's spec records it
(``whole_turn: "v2"`` where v1 is ``true``), so a resume across the two is refused and ``--mode score``
lists an arm merged from both under ``whole_turn_mixed``. ``--whole-turn v3`` (row A41 v3) is the same
with v3's rule.

**Row A38 step 6** (pre-registered 2026-10-02) adds ``product-v2-think-budget``: thinking through the
product's own flag (`TextBridge.think`) with Qwen3's thinking budget (`TextBridge.think_budget`, 1,536
tokens, then the 2,048-token chat cap for the answer), the loop stop off, and no template override --
what `scripts/chat.py --think --think-budget 1536` runs; pre-registered with ``--whole-turn v1.1``.
Its records keep the reply as the model wrote it (``reply``, step 4's form, scored by the same rule;
`product_turn`'s ``as_written``), the answer the user was shown (``answer``), and whether the budget
closed the block (``think_forced``). `scripts/a38_step6.py` runs it against step 4's records.

**Row A38's reference arm** (``base-think-budget``, 2026-10-02, after step 6 passed; reported, never
gated): plain Qwen3 with thinking on and step 6's budget, the fair comparison for "the product beats
Qwen". It is the ``base`` arm with two changes and no others: the template rendered with
``enable_thinking=True``, and generation under the product's own budget (`base_think_generate`, which
calls the bridge's `TextBridge._think_budget_setup`: 1,536 thinking tokens, a block still open then closed
in the same generation with `bridge.THINK_EARLY_STOP`, and the 2,048-token answer allowance after it).
Scored by the same scorer, think blocks removed. Each record keeps the thinking length
(``think_tokens``), whether the budget closed the block (``think_forced``) and whether the answer ran out
of its allowance (``cut``). Before any question, `ref_think_liveness` must see the template think and a
tiny budget close a block. ``--mode ref-pair`` pairs it item by item with step 6's arm and with ``base``
(`ref_pair`); the artefact says it is reported only and holds no gate:

    .venv/bin/python scripts/bench_product.py --mode run --arms base-think-budget --base-batch 2 \\
        --json docs/log/a38-ref-base-think-run.json --records docs/log/a38-ref-base-think-records.jsonl --resume
    python3 scripts/bench_product.py --mode ref-pair --runs docs/log/a38-ref-base-think-run.json \\
        --records docs/log/a38-ref-base-think-records.jsonl --json docs/log/a38-ref-base-think.json \\
        --md docs/log/a38-ref-base-think.md

**A second multiple-choice extractor** (`mc_alt_rule`, 2026-10-03, post hoc; reported beside the official
score, never in its place). The reference's MC replies reason through the options before they conclude,
and the official `first_letter` reads the first option they discuss. ``--mode ref-pair --mc-alt`` re-reads
every MC reply of the reference, step 6's arm (as step 6 merged it) and base with it, from their committed
records (`ref_rescore`), beside the official numbers; ``--mode mc-blind`` draws 40 replies per arm, stratified
over the MC tasks, for a reader who sees neither gold nor arm (`blind_sample`), and ``--mode mc-validate``
reads that reader's letters against both extractors into the same artefact (`validate_labels`):

    python3 scripts/bench_product.py --mode ref-pair --mc-alt --runs docs/log/a38-ref-base-think-run.json \\
        --records docs/log/a38-ref-base-think-records.jsonl --json docs/log/a38-ref-base-think-alt.json \\
        --md docs/log/a38-ref-base-think-alt.md
    python3 scripts/bench_product.py --mode mc-blind --runs docs/log/a38-ref-base-think-run.json \\
        --records docs/log/a38-ref-base-think-records.jsonl --judge-file ../jepa-scratch/a38-mc-judge.jsonl \\
        --key ../jepa-scratch/a38-mc-key.json
    python3 scripts/bench_product.py --mode mc-validate --key ../jepa-scratch/a38-mc-key.json \\
        --labels <labels.jsonl> --json docs/log/a38-ref-base-think-alt.json --md docs/log/a38-ref-base-think-alt.md

**Row A38 step 7** (``product-v2-think-budget-plain``, pre-registered 2026-10-03, "the plain prompt on the thinking
line"): step 6's arm with exactly one change, `TextBridge.plain_when_empty` on, so a chat turn that recalls nothing
to show is asked with the identity line alone (`bridge.plain_chat_system`). It runs alone, on the chat verb's
routing (A41 v1.2, ``--whole-turn v1.2``; any other rule is refused), on step 6's 1,164 items, unbatched as step 6
ran. Before the model loads, A41 v1.2's gate artefact must record every benchmark item to chat under today's rule
(`a41_gate`) and v1.2's plan must route every item as step 6 recorded it (`step7_route_plan`). At run time every
item's recorded routes must equal step 6's and its chat prompt must have been the plain one, or the run stops
(`step7_assertion`). ``--mode step7-pair`` pairs it item by item with step 6's arm (rebuilt as ``ref-pair`` rebuilds
it) and with the reference, scores every arm by the official scorer and by `mc_alt`, and writes the registered bars
as fields, read on `mc_alt` (`step7_pair`):

    .venv/bin/python scripts/bench_product.py --mode run --arms product-v2-think-budget-plain --whole-turn v1.2 \\
        --save-every 2 --json docs/log/a38-step7-run.json --records docs/log/a38-step7-records.jsonl --resume
    python3 scripts/bench_product.py --mode step7-pair --runs docs/log/a38-step7-run.json \\
        --records docs/log/a38-step7-records.jsonl --json docs/log/a38-step7.json --md docs/log/a38-step7.md

**Row A38 step 8** (``product-v2-think-budget-nosys``, pre-registered 2026-10-04, "no system message on a task turn
that recalls nothing"): step 6's arm with exactly one change, ``Mind.no_system_on_tasks`` on, so a task turn that
recalls nothing (`system.task_turn`) is asked with no system message at all, as the reference is. It runs alone, on
A41 v1.2, unbatched, with step 7's refusals: A41 v1.2's gate, every item routed by v1.2's plan as step 6 recorded it,
and -- new -- every item put through the stub product with the flag on, which must read it as a task and hand the
model exactly the reference arm's message list (`step8_task_plan`). At run time every record must be routed as step 6
recorded and asked with no system message (`step8_assertion`). ``--mode step8-pair`` pairs it as step7-pair pairs
step 7's arm and writes step 8's bars, read on `mc_alt` (`step8_pair`):

    .venv/bin/python scripts/bench_product.py --mode run --arms product-v2-think-budget-nosys --whole-turn v1.2 \\
        --save-every 2 --json docs/log/a38-step8-run.json --records docs/log/a38-step8-records.jsonl --resume
    python3 scripts/bench_product.py --mode step8-pair --runs docs/log/a38-step8-run.json \\
        --records docs/log/a38-step8-records.jsonl --json docs/log/a38-step8.json --md docs/log/a38-step8.md

**Row A38 step 9** (``product-v2-think-budget-nosys-impersonal``, pre-registered 2026-10-04, "no system message on
an impersonal task turn that recalls nothing"): step 6's arm with ``Mind.no_system_on_tasks="impersonal"``, step 8's
setting except that a task turn about the user (`system.about_the_user`) keeps step 6's prompt. Its outcome is fixed
by construction, so it is measured without a run. ``--mode step9-plan`` (CPU) puts each of step 6's 1,164 items
through the stub product: every one must be a task turn, and each is ``bare`` (not about the user, handed exactly the
reference arm's message list) or ``kept`` (about the user, handed exactly step 6's), or the plan is refused
(`step9_plan`). ``--mode step9-sample`` (GPU) asks a seeded sample through the arm -- 8 bare items per task against
the reference's records, up to 24 kept items against step 6's, seed 0 -- and each reply must be the record's byte for
byte, allowing only the " [cut]" the product appends at the token limit, where the record itself hit it
(`step9_sample`). Its verdict is held, void (an asked reply differs: the 1,164-item run is required instead) or
unfinished (resubmitted, it resumes). ``--mode step9-splice`` (CPU) draws the sample again, refuses any other draw or
a sample that did not hold, then takes each bare item's reference record and each kept item's step 6 record and
reads step 8's bars on the splice (`step9_splice`). ``--mode step9-replay`` (CPU) is guard (c)'s replay: the pinned
A1-A3 episodes through the stub product with the setting off and on, A43's protocol (`step9_replay`):

    python3 scripts/bench_product.py --mode step9-plan --json docs/log/a38-step9-plan.json
    .venv/bin/python scripts/bench_product.py --mode step9-sample --plan docs/log/a38-step9-plan.json \\
        --json docs/log/a38-step9-sample.json --resume
    python3 scripts/bench_product.py --mode step9-splice --plan docs/log/a38-step9-plan.json \\
        --sample docs/log/a38-step9-sample.json --json docs/log/a38-step9.json --md docs/log/a38-step9.md
    python3 scripts/bench_product.py --mode step9-replay --json docs/log/a38-step9-replay.json

Bars, floors, the ceiling, the mutant check and the thinking rule are fields of the artefact
(`summarise`). A run writes its JSON every few questions and after every task-arm pair, so a run
killed at hour five leaves hours one to four; ``--resume`` continues an interrupted run, or adds
arms to one, and refuses when the items, the prompts or the scorer have changed under it. ``--mode
score`` merges several runs into the one artefact the row cites.

Needs `datasets` and, the first time, the network: downloads happen on the laptop. The VPS tests
this file against fixture rows and stub models (`tests/test_bench_product.py`).
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import hashlib
import inspect
import json
import math
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
import uuid
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import bench_general as BG  # noqa: E402  datasets, item selection, statistics, artefact helpers
from jepa.cliutil import csv_list, flatten  # noqa: E402
from jepa.mind.system import (NO_SYSTEM_IMPERSONAL, NO_SYSTEM_IMPERSONAL_WIDE, NO_SYSTEM_SETTINGS,  # noqa: E402
                              WHOLE_TURN_RULES, WHOLE_TURN_V1,
                              WHOLE_TURN_V2, WHOLE_TURN_V3, WHOLE_TURN_V11, WHOLE_TURN_V12)  # strings only

# Run order, decision-relevant first: GSM8K carries the mutant check and the thinking rule, and
# HumanEval is the other task the pre-registration compares product-v2 with product-today on.
TASKS = ("gsm8k", "humaneval", "arc", "mmlu", "hellaswag")
MC_TASKS = ("mmlu", "arc", "hellaswag")
STEP1_TASKS = ("mmlu", "arc", "gsm8k", "hellaswag")
SIZES = {"mmlu": 300, "arc": 300, "gsm8k": 100, "hellaswag": 300, "humaneval": 164}
GUESS_FLOOR = {"mmlu": 0.25, "arc": 0.25, "hellaswag": 0.25, "gsm8k": 0.0, "humaneval": 0.0}
LETTERS = BG.LETTERS
HUMANEVAL_SOURCE = ("openai/openai_humaneval", None, "test")

BASE, TODAY, V2, THINK, MUTANT = "base", "product-today", "product-v2", "product-v2-think", "mutant"
PLAIN = "product-v2-plain"  # row A38 step 3
BUDGETED = "product-v2-think-budget"  # row A38 step 6
ARMS = (BASE, TODAY, V2, THINK, MUTANT, PLAIN, BUDGETED)
# Row A38's reference arm: plain Qwen3, thinking with step 6's budget. Reported only, and kept out of
# ``ARMS`` (the step 2-6 arms a run of "every arm" asks), so it runs only when named, alone or beside base.
REF_THINK = "base-think-budget"
# Row A38 step 7 (pre-registered 2026-10-03): step 6's arm and one change, the plain chat prompt of a turn that
# recalls nothing. Kept out of ``ARMS`` as the reference is, so it runs only when named, and alone.
PLAIN_BUDGETED = "product-v2-think-budget-plain"
# Row A38 step 8 (pre-registered 2026-10-04): step 6's arm and one change, no system message on a task turn that
# recalls nothing. Kept out of ``ARMS`` as step 7's is, so it runs only when named, and alone.
NOSYS_BUDGETED = "product-v2-think-budget-nosys"
ALL_ARMS = ARMS + (REF_THINK, PLAIN_BUDGETED, NOSYS_BUDGETED)
# Row A38 step 9 (pre-registered 2026-10-04): step 6's arm with step 8's setting at "impersonal". Measured without a
# run (its outcome is fixed by construction), so it is in neither ``ALL_ARMS`` nor ``ARM_SPECS``: no ``--mode run``
# asks it, and every check that reads the arms a run can ask reads what it read before. Its spec is `STEP9_SPEC`.
NOSYS_IMPERSONAL = "product-v2-think-budget-nosys-impersonal"
# Row A38 step 9c (pre-registered 2026-10-05): step 9's arm with the setting at "impersonal-wide", measured as step 9's
# is, off the splice, and kept out of ``ALL_ARMS`` and ``ARM_SPECS`` for the same reason. Its spec is `STEP9C_SPEC`.
NOSYS_WIDE = "product-v2-think-budget-nosys-wide"
REF_ROW = "A38 reference"
# Row A38 step 6's thinking budget, chosen before any run and not tuned (Qwen: above 1,024 for real
# gains; step 4's median GSM8K thinking reply was 537 tokens).
THINK_BUDGET_TOKENS = 1536
# The reference arm's liveness control (`ref_think_liveness`): a question any thinking model thinks
# about for more than a few tokens, at a budget it cannot finish in.
REF_LIVENESS_PROBE = "What is 17 * 23?"
REF_LIVENESS_BUDGET = 8
REF_LIVENESS_ANSWER = 32
# What step 6's arm and base are read from in ``--mode ref-pair``.
STEP6_JSON = "docs/log/a38-step6.json"
# Row A38 step 7: the routing it is registered on (the chat verb's since 2026-10-03), A41 v1.2's gate artefact,
# and the reference's committed run and records, which ``--mode step7-pair`` pairs it with.
STEP7_ROW = "A38 step 7"
STEP7_RULE = WHOLE_TURN_V12
A41_V12_GATE = "docs/log/a41v12-routing.json"
REF_RUN = "docs/log/a38-ref-base-think-run.json"
REF_RECORDS = "docs/log/a38-ref-base-think-records.jsonl"

# Row A38 step 3's arms are chosen on a **fresh** GSM8K slice -- the next 100 problems in
# `bench_general`'s own seeded order, after the 100 that steps 1 and 2 asked -- and the winner is
# confirmed once on those 100. The fresh slice is asserted disjoint from step 2's artefact.
STEP2_SLICE, FRESH_SLICE = "step2", "fresh"
GSM8K_SLICES = (STEP2_SLICE, FRESH_SLICE)
STEP2_GSM8K = "docs/log/a38-product-gsm8k.json"
STEP2_ROW, STEP3_ROW = "A38 step 2", "A38 step 3"

# The prompts, as a user would type them, recorded verbatim in the artefact.
MC_PROMPT = "{question}\nA. {a}\nB. {b}\nC. {c}\nD. {d}\nAnswer with the letter."
HELLASWAG_QUESTION = "What is the most likely continuation of this text?\n{context}"
GSM8K_PROMPT = "{question}"
HUMANEVAL_PROMPT = ("Complete the following Python function. Reply with the whole function in one Python "
                    "code block.\n\n```python\n{prompt}\n```")
SCORING = {
    "mc": "the first option letter A-D standing alone in the reply (markdown removed, think blocks removed); "
          "a capital 'A' followed by a lower-case word is the article unless an answer cue ('answer', 'option', "
          "'is', ':', '(' ...) stands right before it. No letter is wrong, not skipped.",
    "gsm8k": "the last \\boxed{...} holding a number, else the last '#### n', else the last number in the reply "
             "(bench_general.final_number, think blocks removed), normalised as the gold is.",
    "gsm8k_alt": "REPORTED, NOT THE BAR (amended 2026-10-01 before step 3): the last \\boxed{...} holding a number, "
                 "else the first number after the last 'answer', 'total' or '=' in the reply's last sentence, else "
                 "the last number (final_number_alt); fields pred_alt, reply_correct_alt and correct_alt (route "
                 "failures scored 0, as for the official score).",
    "humaneval": "pass@1 of the greedy reply: the first fenced code block that defines the entry point (else the "
                 "first Python block, else an unfenced 'def <entry_point>' to the end), with a trailing "
                 "'if __name__ == \"__main__\":' block removed; run after the problem's own prompt (its imports and "
                 "helpers) and before its tests and check(<entry_point>), in a subprocess: a fresh temporary "
                 "directory, a wall-clock timeout with the process group killed on overrun, no network, 1 GiB of "
                 "address space, 16 MB of output, and destructive os/shutil/subprocess calls refused. Passed means "
                 "exit 0 and a per-run random line printed after check() returned.",
    "routes": "product arms: a question any of whose pieces turn_detail routed to tell or ask is scored 0 "
              "('correct'); the reply's own score is 'reply_correct'. The base arm has no routing.",
}

# The README's shipped assistant (row A14, 2026-09-28) as `scripts/chat.py` builds it, minus
# --memory (a benchmark question is a new user's first turn) and --script. `shipped_mind_kwargs`
# is chat.py's `Mind.load` call for exactly this line, field by field.
SHIPPED_LINE = ("--checkpoint checkpoints/mind-reader-qwen3-call.pt --worth checkpoints/mind-worth.npz "
                "--answerer reader --assistant --bridge-lm self --phrase --correct snap --history 6 --k 4 "
                "--max-new-tokens 24 --hops learned --hop-k 2 --hop-min-sim 0.1 --hop-when during "
                "--hop-fire call:@docs/log/a31-call-tau.json --hop-place rebuild --hop-max 1 "
                "--bridge-max-seconds 1.8 --bind-check --attr-check --attr-path checkpoints/mind-attr.npz "
                "--attr-tau @docs/log/a14-attr-tau-prime.json --device cuda --no-tools")
SHIPPED_CHECKPOINT = "checkpoints/mind-reader-qwen3-call.pt"
SHIPPED_WORTH = "checkpoints/mind-worth.npz"
SHIPPED_HOP_FIRE = "call:@docs/log/a31-call-tau.json"
SHIPPED_ATTR_TAU = "@docs/log/a14-attr-tau-prime.json"
SHIPPED_MAX_SECONDS = 1.8
# A39 v2, decided 2026-10-01 (`docs/plan/endgame.md`, "A39 v2 step 1"): 2,048 new tokens on the
# chat route, and A39's 1,536-token history window (inert here: no question has a history).
V2_CHAT_MAX_NEW_TOKENS = 2048
V2_HISTORY_TOKENS = 1536
# The base arm's budget is product-v2's, so a reply the reference finishes is never one the
# product could only have finished by being given more room.
BASE_MAX_NEW_TOKENS = V2_CHAT_MAX_NEW_TOKENS

# TODO(A39 v2): A39 v2's repetition loop stop, `TextBridge.loop_stop` (a bool, off unless set, the
# chat route's alone; `scripts/chat.py --loop-stop` sets it), was being landed in
# `src/jepa/mind/bridge.py` by another builder when this was written and was not yet committed.
# Read by name, so a rename is these two lines. Until a checkout carries the attribute, every arm
# with the loop stop refuses to start (`loop_stop_problem`) rather than run a product-v2 that is
# not product-v2, and its test is skipped.
LOOP_STOP_ATTR = "loop_stop"
LOOP_STOP_ON = True

ARM_WHAT = {
    BASE: "Qwen3-1.7B as published: the reader's own weights with every adapter off "
          "(ReaderModel.adapters_off), its chat template with enable_thinking=False, one user turn, no system "
          "message, no memory, greedy, 2,048 new tokens. The reference (the ceiling in decision 34's words).",
    TODAY: "Mind.turn_detail(assistant=True) with the README's shipped line: chat replies capped at 64 new "
           "tokens and 1.8 s and trimmed back to a sentence when cut; memory reset and no history per question. "
           "The floor.",
    V2: "turn_detail with A39 v2's chat settings: 2,048 new tokens on the chat route, the loop stop on, and no "
        "clock on a chat turn -- the product's own way, a streamed chat turn (the relay chat verb's), so the ask "
        "route's phrasing keeps the shipped 1.8 s -- and A41 v1's routing (Mind.whole_turn): a message shaped "
        "like a task goes to the chat route whole. Thinking off.",
    THINK: "product-v2 (A41 v1's routing included) with Qwen3's thinking on in the chat route only (thinking and "
           "answer share the 2,048 tokens) and the loop stop OFF (amended 2026-10-01 before step 3: a reasoning "
           "trace repeats itself legitimately, and in step 2, which ran it on, the stop cut 5 of thinking's 7 "
           "unclosed think blocks). The bridge has no setting for thinking, so the arm overrides "
           "bridge.template_kwargs for the length of each chat-route call. Think blocks are removed before "
           "scoring; an unclosed one leaves nothing (row A30).",
    MUTANT: "product-v2 (A41 v1's routing included) with the reader's 'read' adapter forced on in the chat route "
            "(A38 step 1's adapted arm, "
            "bench_general.arm_context): TextBridge._context, the reader's adapters_off on a self bridge, is "
            "swapped for the length of each chat-route call. The control: it must lose GSM8K by > 0.10.",
    PLAIN: "product-v2 (A41 v1's routing included) with TextBridge.plain_when_empty on (row A38 step 3; "
           "scripts/chat.py --plain-when-empty): a chat turn that recalled no entry is asked with the identity line "
           "alone as its system message (bridge.plain_chat_system), with no memory framing, no rules and no "
           "'Memories: none.'; a turn that recalled something is asked exactly as product-v2 asks it. Thinking off.",
    BUDGETED: "Row A38 step 6: product-v2's chat settings with thinking through the product's own flag, "
              "TextBridge.think on and TextBridge.think_budget 1,536 (scripts/chat.py --think --think-budget 1536), "
              "the loop stop OFF and no template override. A think block still open after 1,536 new tokens is "
              "closed in the same generation with the Qwen docs' early-stop sentence and '</think>' "
              "(bridge.THINK_EARLY_STOP), and the answer keeps the whole 2,048-token chat cap. The bridge splits the "
              "answer off itself; the record keeps the reply as the model wrote it (step 4's form, scored by the "
              "same rule), the answer beside it, and whether the budget closed the block (think_forced). "
              "Pre-registered with A41 v1.1's routing (--whole-turn v1.1).",
    REF_THINK: "Row A38's reference, REPORTED ONLY: base (Qwen3-1.7B as published, ReaderModel.adapters_off, one user "
               "turn, no system message, no memory, greedy, left-padded batches) with exactly two changes: the chat "
               "template rendered with enable_thinking=True, and the product's thinking budget "
               "(TextBridge._think_budget_setup, the bridge's own processor and limit): a think block still open "
               "after 1,536 new tokens is closed in the same generation with the Qwen docs' early-stop sentence and "
               "'</think>' (bridge.THINK_EARLY_STOP), then up to 2,048 tokens of answer. Think blocks are removed "
               "before scoring, as for the product's think arms. Records keep think_tokens (the block's length as "
               "generated, '</think>' included), think_forced, and cut (the answer ran out of its allowance). The "
               "fair comparison for 'the product beats Qwen'; no bar reads it.",
    PLAIN_BUDGETED: "Row A38 step 7: step 6's arm (product-v2-think-budget: thinking through TextBridge.think, the "
                    "1,536-token budget, then the 2,048-token chat cap for the answer, greedy, loop stop off, no tools) "
                    "with exactly one change, TextBridge.plain_when_empty on (scripts/chat.py --plain-when-empty): a "
                    "chat turn that recalls nothing to show is asked with the identity line alone as its system message "
                    "(bridge.plain_chat_system), with no memory framing, no rules and no 'Memories: none.'; a turn that "
                    "shows an entry is asked byte for byte as step 6's arm asks it. On a benchmark item, a fresh memory, "
                    "nothing is recalled, so the arm differs from step 6 by the system message alone: every item's "
                    "routes are asserted equal to step 6's, and its prompt plain, as the run goes (step7_assertion).",
    NOSYS_BUDGETED: "Row A38 step 8: step 6's arm (product-v2-think-budget: thinking through TextBridge.think, the "
                    "1,536-token budget, then the 2,048-token chat cap for the answer, greedy, loop stop off, no tools) "
                    "with exactly one change, Mind.no_system_on_tasks on (scripts/chat.py --no-system-on-tasks): a task "
                    "turn -- one A41 v1.2's plan reads whole, or a one-sentence request, and not about the assistant "
                    "itself (system.task_turn) -- that recalls nothing to show is asked with no system message at all, "
                    "the user's turn alone, exactly as the reference arm asks it; every other turn is asked byte for "
                    "byte as step 6's arm asks it. Every benchmark item is such a turn on a fresh memory "
                    "(step8_task_plan, before the model loads), so the arm differs from step 6 by the system message "
                    "alone: every item's routes are asserted equal to step 6's, and its prompt free of any system "
                    "message, as the run goes (step8_assertion).",
    NOSYS_IMPERSONAL: "Row A38 step 9: step 6's arm (product-v2-think-budget: thinking through TextBridge.think, the "
                      "1,536-token budget, then the 2,048-token chat cap for the answer, greedy, loop stop off, no tools) "
                      "with exactly one change, Mind.no_system_on_tasks='impersonal' (scripts/chat.py "
                      "--no-system-on-impersonal-tasks): a task turn that recalls nothing and is not about the user "
                      "(system.task_turn, system.about_the_user) is asked with no system message at all, the user's "
                      "turn alone, exactly as the reference arm asks it; a task turn about the user, and every other "
                      "turn, is asked byte for byte as step 6's arm asks it. On step 6's items each is one or the other "
                      "(step9_plan), so the arm is read off the two arms' records (step9_splice) once a seeded sample "
                      "asked through it reproduces them byte for byte (step9_sample).",
    NOSYS_WIDE: "Row A38 step 9c: step 9's arm with its setting widened, Mind.no_system_on_tasks='impersonal-wide': a "
                "task turn the whole-turn plan reads no handed-over shape in (options, code, maths, lines) and that "
                "names the user's own people, pets or home without a first-person word (system.about_the_users_people) "
                "keeps step 6's prompt too; every other turn is asked byte for byte as step 9's arm asks it. Read off "
                "the two arms' records as step 9's is, once every item it moves from bare to kept reproduces step 6's "
                "record through it on the GPU (scripts/a38_step9c.py).",
}


@dataclass(frozen=True)
class ArmSpec:
    """What one arm sets on the bridge, and on the `Mind` (``whole_turn``, row A41). Every product
    arm sets every field, so no arm inherits the one before it."""
    name: str
    product: bool
    chat_max_new_tokens: int | None = None
    history_tokens: int | None = None
    stream: bool = False
    loop_stop: bool = False
    thinking: bool = False
    adapters_in_chat: bool = False
    # Row A41: False, True (v1, every run before v2), "v2" or "v3" (`arm_specs`).
    whole_turn: bool | str = False
    plain_when_empty: bool = False
    # Row A38 step 6: thinking through the product's own flag (`TextBridge.think`) with this budget
    # (`TextBridge.think_budget`); None leaves the flag off. ``thinking`` is step 4's template override,
    # which an arm with a budget does not use.
    think_budget: int | None = None
    # Row A38 step 8: `Mind.no_system_on_tasks`, a task turn that recalls nothing asked with no system message;
    # row A38 step 9's "impersonal" (`NO_SYSTEM_IMPERSONAL`) keeps a task turn about the user out of it.
    no_system_on_tasks: bool | str = False


# Row A41 v1 (`Mind.whole_turn`, decided 2026-10-01, `docs/plan/endgame.md`, "A41 v1 measured"): the v2
# arms read a pasted question whole, as pre-registered ("A38 step 2's full configs run with whole_turn
# on as product-v2"); product-today is the README's line and keeps the routing it shipped with.
ARM_SPECS = {
    BASE: ArmSpec(BASE, product=False),
    TODAY: ArmSpec(TODAY, product=True),
    V2: ArmSpec(V2, True, V2_CHAT_MAX_NEW_TOKENS, V2_HISTORY_TOKENS, stream=True, loop_stop=True, whole_turn=True),
    # The loop stop is OFF for thinking (amended 2026-10-01 before step 3, from step 2's verifier): a
    # reasoning trace repeats itself legitimately, and in step 2 the stop cut 5 of thinking's 7
    # unclosed think blocks, every one of them a lost answer. Step 2's think arm ran with it on.
    THINK: ArmSpec(THINK, True, V2_CHAT_MAX_NEW_TOKENS, V2_HISTORY_TOKENS, stream=True, loop_stop=False,
                   thinking=True, whole_turn=True),
    MUTANT: ArmSpec(MUTANT, True, V2_CHAT_MAX_NEW_TOKENS, V2_HISTORY_TOKENS, stream=True, loop_stop=True,
                    adapters_in_chat=True, whole_turn=True),
    # Row A38 step 3: product-v2 and one difference, the chat prompt of a turn that recalled nothing.
    PLAIN: ArmSpec(PLAIN, True, V2_CHAT_MAX_NEW_TOKENS, V2_HISTORY_TOKENS, stream=True, loop_stop=True,
                   whole_turn=True, plain_when_empty=True),
    # Row A38 step 6: the loop stop off, as for thinking since step 3; the bridge refuses the two together.
    BUDGETED: ArmSpec(BUDGETED, True, V2_CHAT_MAX_NEW_TOKENS, V2_HISTORY_TOKENS, stream=True, loop_stop=False,
                      whole_turn=True, think_budget=THINK_BUDGET_TOKENS),
    # Row A38's reference: not a product arm, so no bridge setting applies; ``thinking`` records the
    # template it renders (`base_chat_text`) and ``think_budget`` the budget it generates under.
    REF_THINK: ArmSpec(REF_THINK, product=False, thinking=True, think_budget=THINK_BUDGET_TOKENS),
}
# Row A38 step 7: step 6's arm with exactly one change, made by construction so the two cannot drift apart.
ARM_SPECS[PLAIN_BUDGETED] = replace(ARM_SPECS[BUDGETED], name=PLAIN_BUDGETED, plain_when_empty=True)
# Row A38 step 8, by the same construction.
ARM_SPECS[NOSYS_BUDGETED] = replace(ARM_SPECS[BUDGETED], name=NOSYS_BUDGETED, no_system_on_tasks=True)
# Row A38 step 9, by the same construction, and kept out of ``ARM_SPECS`` (see ``NOSYS_IMPERSONAL``): `step9_specs`.
STEP9_SPEC = replace(ARM_SPECS[BUDGETED], name=NOSYS_IMPERSONAL, no_system_on_tasks=NO_SYSTEM_IMPERSONAL)
# Row A38 step 9c, by the same construction from step 9's.
STEP9C_SPEC = replace(STEP9_SPEC, name=NOSYS_WIDE, no_system_on_tasks=NO_SYSTEM_IMPERSONAL_WIDE)
# Fields an ArmSpec gained after artefacts were written, with the value every earlier run had: a
# resume compares specs with these filled in, so an old product-today still matches and an old
# product-v2, which routed piece by piece, does not.
SPEC_ADDED = {"whole_turn": False, "plain_when_empty": False, "think_budget": None, "no_system_on_tasks": False}
A41_V2_WHAT = (" Run with A41 v2's routing (--whole-turn v2, Mind(whole_turn='v2'): casual writing read whole) in "
               "place of v1's.")
A41_V3_WHAT = (" Run with A41 v3's routing (--whole-turn v3, Mind(whole_turn='v3'): v2's casual reading without its "
               "A1-A3 regressions) in place of v1's.")
A41_V11_WHAT = (" Run with A41 v1.1's routing (--whole-turn v1.1, Mind(whole_turn='v1.1'): v1 and the formal requests "
                "v1 would tell or ask read whole) in place of v1's.")
A41_V12_WHAT = (" Run with A41 v1.2's routing (--whole-turn v1.2, Mind(whole_turn='v1.2'): v1.1 and a task continued "
                "by a cue or set by an imperative v1.1 misses read whole) in place of v1's.")
A41_WHAT = {WHOLE_TURN_V2: A41_V2_WHAT, WHOLE_TURN_V3: A41_V3_WHAT, WHOLE_TURN_V11: A41_V11_WHAT,
            WHOLE_TURN_V12: A41_V12_WHAT}


def arm_specs(rule: str = WHOLE_TURN_V1) -> dict:
    """`ARM_SPECS` with the rule the arms that read a question whole read it by: v1 (``True``, every
    run before A41 v2, and the default), ``"v2"``, ``"v3"``, ``"v1.1"`` or ``"v1.2"``. Every other
    field is the arm's own."""
    if rule not in WHOLE_TURN_RULES:
        raise ValueError(f"whole_turn rules are {WHOLE_TURN_RULES}, got {rule!r}")
    if rule == WHOLE_TURN_V1:
        return ARM_SPECS
    return {arm: replace(spec, whole_turn=rule) if spec.whole_turn else spec for arm, spec in ARM_SPECS.items()}


def step9_specs(rule: str = WHOLE_TURN_V12) -> dict:
    """`arm_specs` at ``rule`` with row A38 step 9's arm beside them (`STEP9_SPEC`), read by the same rule as every
    arm that reads a question whole. A38 step 9 is registered on the chat verb's routing, v1.2."""
    specs = dict(arm_specs(rule))
    specs[NOSYS_IMPERSONAL] = STEP9_SPEC if rule == WHOLE_TURN_V1 else replace(STEP9_SPEC, whole_turn=rule)
    # Row A38 step 9c's arm beside it, on the same rule.
    specs[NOSYS_WIDE] = STEP9C_SPEC if rule == WHOLE_TURN_V1 else replace(STEP9C_SPEC, whole_turn=rule)
    return specs


def whole_turn_setting(mind) -> bool | str:
    """What a `Mind` reads a question with, written as an arm's spec writes it: False, True (v1),
    "v2", "v3", "v1.1" or "v1.2"."""
    if not getattr(mind, "whole_turn", False):
        return False
    rule = getattr(mind, "whole_turn_rule", WHOLE_TURN_V1)
    return True if rule == WHOLE_TURN_V1 else rule

# The bars, as pre-registered.
BAR_WITHIN = 0.03          # product-v2 within 0.03 of base on every task
THINK_GAIN = 0.05          # thinking beats base on GSM8K by >= 0.05 with the interval excluding 0
MUTANT_LOSS = 0.10         # the mutant loses GSM8K by more than 0.10
PLAIN_GAIN = 0.05          # step 3: plain - product-v2 on the fresh GSM8K slice >= +0.05 with lo > 0
STEP7_GAIN = 0.03          # step 7 bar 1: GSM8K and HumanEval together, plain - step 6 >= +0.03 with lo > 0
STEP7_REF_MARGIN = 0.01    # step 7 bar 2: pooled over all five, plain >= the reference - 0.01
STEP7_TASK_LOSS = 0.03     # step 7 bar 3: no task below step 6 by more than 0.03, on the point

LEAK = {
    "trained_on_any_of_these": False,
    "what": "none of MMLU, ARC-Challenge, GSM8K, HellaSwag or HumanEval is in the reader's training data, which is "
            "memory question-answering only (SQuAD, HotpotQA dev, bAbI and the generated told world; "
            "docs/log/mind-data-conv-manifest.json, sources read below), and nothing in this script trains. What "
            "Qwen3-1.7B saw in pre-training is not knowable, and it is the same for every arm, so it moves no "
            "paired difference.",
}


def say(text: str = "") -> None:
    print(text, flush=True)


# --------------------------------------------------------------------------------------
# Items: bench_general's selection, this script's prompts
# --------------------------------------------------------------------------------------

@dataclass
class Item:
    """One question, built once and asked of every arm in exactly these words."""
    id: str
    task: str
    group: str
    prompt: str
    gold: object = None
    problem: dict | None = None      # humaneval: task_id, prompt, test, entry_point, canonical_solution


def mc_prompt(question: str, options) -> str:
    a, b, c, d = (str(x).strip() for x in options)
    return MC_PROMPT.format(question=str(question).strip(), a=a, b=b, c=c, d=d)


def items_mmlu(rows: list[dict], *, n: int, seed: int) -> list[Item]:
    idx = BG.stratified_subset([r["subject"] for r in rows], n, seed)
    return [Item(id=f"mmlu:{rows[i]['subject']}:{i}", task="mmlu", group=str(rows[i]["subject"]),
                 prompt=mc_prompt(rows[i]["question"], rows[i]["choices"]), gold=int(rows[i]["answer"]))
            for i in idx]


def items_arc(rows: list[dict], *, n: int, seed: int) -> list[Item]:
    usable = [(i, r) for i, r in enumerate(rows) if BG._arc_four_choice(r) is not None]
    out = []
    for j in BG.seeded_subset(len(usable), n, seed):
        i, row = usable[j]
        texts, gold = BG._arc_four_choice(row)
        out.append(Item(id=f"arc:{row.get('id', i)}", task="arc", group="ARC-Challenge",
                        prompt=mc_prompt(row["question"], texts), gold=gold))
    return out


def seeded_after(n_rows: int, n: int, seed: int, skip: int) -> list[int]:
    """Row indices ``skip`` to ``skip + n`` of `bench_general.seeded_subset`'s own seeded order,
    sorted as it sorts them: the next ``n`` problems after the first ``skip``.

    Read off the subset function itself and not a copy of its permutation, so the two cannot
    drift: one stratum draws a prefix of one seeded permutation, so the subset of ``skip + n``
    holds the subset of ``skip``, and what is left is the next ``n`` (fewer where the rows run out).
    Disjoint from the first ``skip`` by construction, and `fresh_slice_check` asserts it anyway."""
    if skip <= 0:
        return BG.seeded_subset(n_rows, n, seed)
    first = set(BG.seeded_subset(n_rows, skip, seed))
    return [i for i in BG.seeded_subset(n_rows, skip + n, seed) if i not in first]


def items_gsm8k(rows: list[dict], *, n: int, seed: int, skip: int = 0) -> list[Item]:
    """``skip`` is row A38 step 3's fresh slice: the next ``n`` after the first ``skip``."""
    return [Item(id=f"gsm8k:{i}", task="gsm8k", group="main",
                 prompt=GSM8K_PROMPT.format(question=str(rows[i]["question"]).strip()),
                 gold=BG.gsm8k_gold(rows[i]["answer"]))
            for i in seeded_after(len(rows), n, seed, skip)]


def hellaswag_context(row: dict) -> str:
    """Step 1's context string, with step 1's preprocessing (`bench_general.hellaswag_text`)."""
    return BG.hellaswag_text(f"{row['activity_label']}: {row['ctx_a']} {str(row['ctx_b']).capitalize()}")


def items_hellaswag(rows: list[dict], *, n: int, seed: int) -> list[Item]:
    out = []
    for i in BG.seeded_subset(len(rows), n, seed):
        row = rows[i]
        out.append(Item(id=f"hellaswag:{row.get('ind', i)}", task="hellaswag",
                        group=str(row.get("source_id", "")).split("~")[0],
                        prompt=mc_prompt(HELLASWAG_QUESTION.format(context=hellaswag_context(row)),
                                         [BG.hellaswag_text(e) for e in row["endings"]]),
                        gold=int(row["label"])))
    return out


def items_humaneval(rows: list[dict]) -> list[Item]:
    keys = ("task_id", "prompt", "test", "entry_point", "canonical_solution")
    return [Item(id=f"humaneval:{r['task_id']}", task="humaneval", group="HumanEval",
                 prompt=HUMANEVAL_PROMPT.format(prompt=str(r["prompt"]).rstrip("\n")),
                 problem={k: r[k] for k in keys}) for r in rows]


def bench_general_pairs(task: str, rows: list[dict], *, n: int, seed: int) -> list[tuple]:
    """``(id, gold)`` of every item `bench_general` itself draws for this task -- its builders, the
    same rows, the same seed, zero shots -- so "the same items as step 1" is checked, not described."""
    if task == "mmlu":
        build = BG.build_mmlu(rows, [], n=n, shots=0, seed=seed)
    elif task == "arc":
        build = BG.build_arc(rows, [], n=n, shots=0, seed=seed)
    elif task == "gsm8k":
        build = BG.build_gsm8k(rows, [], n=n, shots=0, seed=seed)
    elif task == "hellaswag":
        build = BG.build_hellaswag(rows, n=n, seed=seed)
    else:
        raise ValueError(f"bench_general has no task {task!r}")
    return [(r.id, r.gold) for r in build.requests]


def limited(items: list[Item], limit: int | None) -> list[Item]:
    """``limit`` items spread evenly over the fixed list (a pilot), or all of them. Spread and not
    the first few, because the first five MMLU items are all one subject."""
    if not limit or limit >= len(items):
        return list(items)
    return [items[(i * len(items)) // limit] for i in range(limit)]


def build_items(tasks, *, seed: int, limit: int | None = None,
                gsm8k_slice: str = STEP2_SLICE) -> dict[str, list[Item]]:
    """Download and build every task's items before any model loads, and refuse a task whose
    selection is not `bench_general`'s. ``gsm8k_slice`` `FRESH_SLICE` (row A38 step 3) asks GSM8K's
    next 100 instead, and refuses them unless they are bench_general's 200 less its first 100."""
    if gsm8k_slice not in GSM8K_SLICES:
        raise ValueError(f"unknown GSM8K slice {gsm8k_slice!r}; known: {GSM8K_SLICES}")
    out: dict[str, list[Item]] = {}
    for task in tasks:
        if task == "humaneval":
            out[task] = limited(items_humaneval(BG.load_hf(*HUMANEVAL_SOURCE)), limit)
            continue
        skip = SIZES[task] if task == "gsm8k" and gsm8k_slice == FRESH_SLICE else 0
        if task == "mmlu":
            rows = BG.load_hf("cais/mmlu", "all", "test")
            items = items_mmlu(rows, n=SIZES[task], seed=seed)
        elif task == "arc":
            rows = BG.load_hf("allenai/ai2_arc", "ARC-Challenge", "test")
            items = items_arc(rows, n=SIZES[task], seed=seed)
        elif task == "gsm8k":
            rows = BG.load_hf("openai/gsm8k", "main", "test")
            items = items_gsm8k(rows, n=SIZES[task], seed=seed, skip=skip)
        elif task == "hellaswag":
            rows = BG.load_hf("Rowan/hellaswag", None, "validation")
            items = items_hellaswag(rows, n=SIZES[task], seed=seed)
        else:
            raise ValueError(f"unknown task {task!r}; known: {TASKS}")
        want = bench_general_pairs(task, rows, n=SIZES[task] + skip, seed=seed)
        if skip:
            first = {i for i, _ in bench_general_pairs(task, rows, n=skip, seed=seed)}
            want = [pair for pair in want if pair[0] not in first]
            if not items:
                raise SystemExit(f"{task}: the fresh slice is empty ({len(rows)} rows, the first {skip} already "
                                 "asked); a slice of nothing is disjoint from anything and measures nothing")
        if [(it.id, it.gold) for it in items] != want:
            raise SystemExit(f"{task}: this script's items are not bench_general's (same rows, same seed); the "
                             "pre-registration asks for step 1's items where the tasks overlap"
                             + (", and step 3's fresh slice for the next 100 in the same order" if skip else ""))
        out[task] = limited(items, limit)
    return out


def step2_ids(path) -> set[str] | None:
    """Every GSM8K id step 2's artefact holds: its item list and every per-question record of every
    arm. None when the file is not there."""
    p = Path(path) if path else None
    if p is None or not p.is_file():
        return None
    run = json.loads(p.read_text(encoding="utf-8"))
    ids = set(((run.get("items") or {}).get("gsm8k") or {}).get("ids") or [])
    for by_task in (run.get("results") or {}).values():
        ids |= {str(q["id"]) for q in ((by_task or {}).get("gsm8k") or {}).get("per_question") or []}
    return ids


def fresh_slice_check(items: list[Item], path) -> dict:
    """Row A38 step 3's guard: the fresh slice shares no id with step 2's GSM8K artefact. ``ok`` is
    False, with ``why``, when it shares one, and also when the artefact is missing or holds no GSM8K
    id at all -- a disjointness check against nothing cannot fail, so it is not a check."""
    theirs = step2_ids(path)
    mine = [it.id for it in items]
    out = {"path": None if path is None else str(path), "n_fresh": len(mine),
           "n_step2": None if theirs is None else len(theirs)}
    if theirs is None:
        return {**out, "ok": False, "why": f"step 2's GSM8K artefact is not at {path}: the fresh slice cannot be "
                                          "shown disjoint from it"}
    out["sha256"] = BG.sha256_file(path)
    if not theirs:
        return {**out, "ok": False, "why": f"{path} holds no GSM8K id: a disjointness check against nothing "
                                          "cannot fail"}
    shared = sorted(set(mine) & theirs)
    out.update({"shared": shared, "disjoint": not shared, "ok": not shared})
    if shared:
        out["why"] = (f"{len(shared)} of the fresh slice's {len(mine)} problems are step 2's "
                      f"({', '.join(shared[:5])}): it is not fresh")
    return out


def step1_check(items: dict[str, list[Item]], path) -> dict:
    """Are these step 1's questions? Against the ids in step 1's own artefact, task by task:
    identical for a full run, a subset for a ``--limit`` pilot."""
    p = Path(path) if path else None
    if p is None or not p.is_file():
        return {"path": None if path is None else str(path), "checked": False,
                "why": "no step 1 artefact at this path, so only bench_general's builders were checked"}
    tasks = json.loads(p.read_text(encoding="utf-8")).get("tasks") or {}
    out = {"path": str(path), "checked": True, "sha256": BG.sha256_file(p), "tasks": {}}
    for task, its in items.items():
        if task not in STEP1_TASKS:
            continue
        theirs = [q["id"] for q in (tasks.get(task) or {}).get("per_question") or []]
        mine = [it.id for it in its]
        out["tasks"][task] = {"n": len(mine), "n_step1": len(theirs), "identical": mine == theirs,
                              "subset": bool(theirs) and set(mine) <= set(theirs)}
    return out


def step1_problems(check: dict, *, limited_run: bool) -> list[str]:
    """Why a run may not start, from `step1_check`; empty when it may."""
    bad = []
    for task, row in (check.get("tasks") or {}).items():
        if not row["n_step1"]:
            continue  # step 1 did not run this task; bench_general's builders were still checked
        if not row["subset"] or (not limited_run and not row["identical"]):
            bad.append(f"{task}: {row['n']} items here, {row['n_step1']} in step 1, identical={row['identical']}, "
                       f"subset={row['subset']}")
    return bad


def items_meta(items: dict[str, list[Item]], *, limit: int | None, gsm8k_slice: str | None = None) -> dict:
    """What the artefact records of each task's items: enough to pair arms and to refuse a resume
    whose items or prompts changed. GSM8K's slice (row A38 step 3) is recorded when it is given."""
    out = {}
    for task, its in items.items():
        ids = [it.id for it in its]
        out[task] = {"n": len(its), "n_pre_registered": SIZES[task], "limited": bool(limit) and len(its) < SIZES[task],
                     "ids": ids, "ids_sha256": _sha("\n".join(ids)),
                     "prompts_sha256": _sha("\n\x00".join(it.prompt for it in its)),
                     "example_prompt": its[0].prompt if its else None,
                     **({"slice": gsm8k_slice} if task == "gsm8k" and gsm8k_slice else {})}
    return out


def _sha(text: str) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------------------
# Scoring: what the reply says
# --------------------------------------------------------------------------------------

THINK_OPEN, THINK_CLOSE = "<think>", "</think>"


def strip_thinking_all(text: str) -> str:
    """The reply with every think block removed: what the model concluded, not what it muttered.

    `bench_nomemory.strip_thinking` removes one block; a product reply is several chat replies
    joined, and each may carry its own. An unclosed block removes everything after it, because the
    budget ran out mid-thought and nothing was concluded (row A30). A close with no open before it
    is a block the template opened in the prompt, and what precedes it is monologue too. A string
    with no block comes back stripped and otherwise unchanged, so a non-thinking arm is untouched.
    """
    s = str(text)
    first_close, first_open = s.find(THINK_CLOSE), s.find(THINK_OPEN)
    if first_close >= 0 and (first_open < 0 or first_close < first_open):
        s = s[first_close + len(THINK_CLOSE):]
    out, pos = [], 0
    while True:
        start = s.find(THINK_OPEN, pos)
        if start < 0:
            out.append(s[pos:])
            break
        out.append(s[pos:start])
        end = s.find(THINK_CLOSE, start)
        if end < 0:
            break
        pos = end + len(THINK_CLOSE)
    return "".join(out).strip()


def think_unclosed(text: str) -> bool:
    """A think block the budget cut: opened and never closed."""
    s = str(text)
    start = s.rfind(THINK_OPEN)
    return start >= 0 and s.find(THINK_CLOSE, start) < 0


_MARKUP = re.compile(r"[*_`#]")
_LETTER = re.compile(r"(?<![A-Za-z0-9])([ABCD])(?![A-Za-z0-9'’-])")
_LOWER_WORD_NEXT = re.compile(r"[ \t]+[a-z]")
_ANSWER_CUE = re.compile(r"(?:\b(?:answer|option|choice|letter|is|was|be|it['’]?s|that['’]?s|pick|choose|select"
                         r"|with)|[:(\[])\s*$", re.I)


def first_letter(text: str) -> str | None:
    """The first option letter the reply gives, or None.

    A capital A-D standing alone ("B", "B.", "(C)", "**D**", "Answer: A"). The one word that looks
    like an option is the article: "A good place to start is C" gives C, not A -- an "A" followed by
    a lower-case word is skipped unless an answer cue stands right before it ("option A is", "it's A
    because"). The same rule reads every arm."""
    s = _MARKUP.sub("", strip_thinking_all(text))
    for m in _LETTER.finditer(s):
        if (m.group(1) == "A" and _LOWER_WORD_NEXT.match(s, m.end())
                and not _ANSWER_CUE.search(s[max(0, m.start() - 16):m.start()])):
            continue
        return m.group(1)
    return None


_BOXED = re.compile(r"\\boxed\s*\{((?:[^{}]|\{[^{}]*\})*)\}")


def final_number(text: str) -> str | None:
    """The answer a GSM8K reply ends on: the last ``\\boxed{}`` that holds a number -- Qwen3 writes
    its result that way unprompted -- else `bench_general.final_number` (the last ``#### n``, else
    the last number), normalised exactly as the gold is. Nothing found is wrong, not skipped."""
    s = strip_thinking_all(text)
    for inner in reversed(_BOXED.findall(s)):
        got = BG.final_number(inner)
        if got is not None:
            return got
    return BG.final_number(s)


_ALT_CUE = re.compile(r"\banswers?\b|\btotals?\b|=", re.I)
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+")


def final_number_alt(text: str) -> str | None:
    """GSM8K's **second** extractor (amended 2026-10-01 before step 3, from step 2's verifier):
    reported beside the official `final_number` and never the bar, which stays as registered.

    Base writes ``\\boxed{}`` in 82 of step 2's 100 replies and product-v2 in 3, so where the
    official rule falls back to the reply's last number it reads v2's closing remark ("Steve has
    **104 games** after 3 years." gives 3). This reads, in order: the last ``\\boxed{}`` holding a
    number; else, in the reply's last sentence (split after ``.``, ``!`` or ``?`` and white space,
    so "Final Answer:" on the line before stays in it), the first number after the last "answer",
    "total" or "=" that has one; else the last number in the reply. Think blocks are removed first,
    and every number is normalised as the gold is (`bench_general.normalise_number`)."""
    s = strip_thinking_all(text)
    for inner in reversed(_BOXED.findall(s)):
        got = BG.final_number(inner)
        if got is not None:
            return got
    sentences = [p for p in _SENTENCE_BREAK.split(s) if p.strip()]
    last = sentences[-1] if sentences else ""
    for cue in reversed(list(_ALT_CUE.finditer(last))):
        found = BG._NUMBER.search(last, cue.end())
        got = BG.normalise_number(found.group(0)) if found else None
        if got is not None:
            return got
    found = BG._NUMBER.findall(s)
    return BG.normalise_number(found[-1]) if found else None


# Row A38's reference (2026-10-03): a **second** multiple-choice extractor, written after the official
# one (`first_letter`) was seen to read a long reasoned reply by the first option it discusses. Post
# hoc, so it is reported beside the official score and never in its place (`ref_rescore`).
MC_OPTIONS = 4  # every MC item here: MC_PROMPT has four option lines, and `mc_prompt` unpacks exactly four
OPTION_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
MC_ALT_RULES = ("boxed", "cue", "last_line", "official")
_ALT_MARKUP = re.compile(r"[*_`#$]")  # markdown, and LaTeX's math delimiters
_ALT_TEX_WRAP = re.compile(r"\\(?:text|textbf|textit|textrm|mathrm|mathbf|mathit|emph)\s*\{([^{}]*)\}")
_ALT_TEX_DELIM = re.compile(r"\\[()\[\]]")
_ALT_COPULA = r"(?:is|are|was|would\s+be|will\s+be|should\s+be|must\s+be|seems\s+to\s+be|appears\s+to\s+be)"
_ALT_ADVERB = r"(?:therefore|thus|clearly|definitely|indeed|likely|probably)"
_ALT_MOST = (r"most\s+(?:likely|probable|plausible|appropriate|logical|reasonable|accurate|suitable|fitting|coherent"
             r"|sensible|natural)")
_ALT_NOUN = r"(?:answer|option|choice|letter|continuation|ending|response)s?"
_ALT_LABEL = r"(?:option|choice|letter)"
# {L} is the item's letter range ("A-D"). A cue before the letter: a qualified answer noun ("the correct
# answer is", "best option:", "the most likely continuation is"), a bare "answer" with a copula, a colon or
# an option word after it ("answer is", "Answer:", "answer choice"), or a first-person choice ("I choose").
_ALT_CUE_BEFORE = (r"(?i:\b(?:final|correct|right|best|true|{most})\s+{noun}\b(?:\s+{cop}\b)?"
                   r"|\banswers?\b(?=\s*(?:{cop}\b|[:=]|{label}\b))(?:\s+{cop}\b)?"
                   r"|\b(?:I|we)(?:\s+would|\s+will|['’]d|['’]ll)?\s+(?:choose|chose|pick|select|go\s+with)\b)"
                   r"(?:\s+(?i:{adv})\b)?[\s:=\-–—]*(?:(?i:{label})\s*)?[(\[{{]?(?P<letter>[{L}])(?![A-Za-z0-9'’-])")
# A cue after the letter: "option B is correct", "C is the correct answer", "D is the most likely ending".
_ALT_CUE_AFTER = (r"(?<![A-Za-z0-9'’])(?:(?i:option|choice|answer)\s*)?[(\[]?(?P<letter>[{L}])[)\]]?"
                  r"\s+(?i:{cop})\s+(?i:(?:the\s+)?(?:correct|right|best|{most}|answer)\b)")
_ALT_BOXED_LETTER = r"\s*(?:(?i:option|choice|answer)\s*:?\s*)?[(\[{{]?([{L}])(?![A-Za-z0-9'’-])"
_ALT_LINE_ALONE = r"\s*[(\[]?([{L}])[)\]]?[.:]?\s*$"
_ALT_LINE_LABEL = r"\s*(?:\(([{L}])\)|([{L}])[.)])(?:\s|$)"
_ALT_COMPILED: dict = {}


def _alt_patterns(n_options: int) -> tuple:
    """The second extractor's regular expressions for letters A to the ``n_options``-th, compiled once."""
    n = int(n_options)
    if not 2 <= n <= len(OPTION_LETTERS):
        raise ValueError(f"an item has 2 to {len(OPTION_LETTERS)} options, not {n_options!r}")
    if n not in _ALT_COMPILED:
        fill = {"L": f"A-{OPTION_LETTERS[n - 1]}", "most": _ALT_MOST, "noun": _ALT_NOUN, "cop": _ALT_COPULA,
                "adv": _ALT_ADVERB, "label": _ALT_LABEL}
        _ALT_COMPILED[n] = tuple(re.compile(p.format(**fill)) for p in (
            _ALT_BOXED_LETTER, _ALT_CUE_BEFORE, _ALT_CUE_AFTER, _ALT_LINE_ALONE, _ALT_LINE_LABEL))
    return _ALT_COMPILED[n]


def _alt_plain(text: str) -> str:
    """Text as the second extractor reads it: ``\\text{C}`` as C, LaTeX's ``\\( \\)`` and ``\\[ \\]`` gone,
    and markdown and ``$`` removed."""
    return _ALT_MARKUP.sub("", _ALT_TEX_DELIM.sub(" ", _ALT_TEX_WRAP.sub(r"\1", str(text))))


def mc_alt_rule(reply: str, n_options: int) -> tuple[str | None, str]:
    """The letter a multiple-choice reply finally commits to, and the rule that read it
    (`MC_ALT_RULES`). REPORTED beside the official `first_letter`, never in its place: written on
    2026-10-03 after the official rule was seen to read a long reasoned reply, which walks through
    the options before it concludes, by the first option it discusses.

    Think blocks are removed first (`strip_thinking_all`), then, in order:
    1. ``boxed``: the last ``\\boxed{...}`` that holds a letter ("C", "(C)", "C. energy", "\\text{C}");
    2. ``cue``: the letter after the last explicit answer cue -- "answer is", "Answer:", "final answer",
       "correct answer", "correct option", "the answer would be", "the most likely continuation is",
       "I choose" -- or before one ("option B is correct", "C is the correct answer"), markdown and ``$``
       removed. A word between cue and letter ("the answer is not A") is no cue;
    3. ``last_line``: the last non-empty line, when it is a letter alone ("C", "(C)", "C.") or starts
       with one as an option label ("C. energy", "C) energy", "(C) energy");
    4. ``official``: else the official extractor's letter, as it reads (`first_letter`).
    A letter is A to the ``n_options``-th, capital and standing alone (not "Carbon", "B-cell", "C2");
    the fallback is the official's own reading, A to D."""
    boxed, before, after, alone, label = _alt_patterns(n_options)
    s = strip_thinking_all(reply)
    for inner in reversed(_BOXED.findall(s)):
        m = boxed.match(_alt_plain(inner))
        if m:
            return m.group(1), "boxed"
    plain = _alt_plain(s)
    cues = [m for rx in (before, after) for m in rx.finditer(plain)]
    if cues:
        return max(cues, key=lambda m: m.start("letter")).group("letter"), "cue"
    lines = [line for line in plain.splitlines() if line.strip()]
    if lines:
        m = alone.match(lines[-1]) or label.match(lines[-1])
        if m:
            return next(g for g in m.groups() if g), "last_line"
    return first_letter(reply), "official"


def mc_alt(reply: str, n_options: int) -> str | None:
    """The second extractor's letter (`mc_alt_rule`), or None."""
    return mc_alt_rule(reply, n_options)[0]


def mc_alt_fingerprint() -> str | None:
    """The second MC extractor's own hash: its code, its patterns and the official reading it falls
    back to. Kept out of `scorer_fingerprint`, which it does not change."""
    try:
        parts = [inspect.getsource(f) for f in (mc_alt_rule, mc_alt, _alt_patterns, _alt_plain, strip_thinking_all,
                                                first_letter)]
    except (OSError, TypeError):
        return None
    patterns = [_BOXED.pattern, _ALT_MARKUP.pattern, _ALT_TEX_WRAP.pattern, _ALT_TEX_DELIM.pattern, _ALT_COPULA,
                _ALT_ADVERB, _ALT_MOST, _ALT_NOUN, _ALT_LABEL, _ALT_CUE_BEFORE, _ALT_CUE_AFTER, _ALT_BOXED_LETTER,
                _ALT_LINE_ALONE, _ALT_LINE_LABEL, _MARKUP.pattern, _LETTER.pattern, _LOWER_WORD_NEXT.pattern,
                _ANSWER_CUE.pattern, OPTION_LETTERS]
    return _sha("\n\x00".join(parts + patterns))


# A block closes at a fence that starts a line or ends one. ``` with code on both sides of it on a line, a string
# literal such as '```' or a doctest showing one, is the code's own: FreshFn/49 counts the lines inside Markdown
# fences, so its docstring and every correct solution hold '```' mid-line, and closing at the first ``` anywhere cut
# each reply there, for the extractor and for the answer stop alike (`answer_anatomy.blocks_of`), so the task could
# pass in no arm (`docs/plan/reviews/fresh-fn-claim-audit.md`, item 6). A fence at a line's start closes whatever
# follows it, as before: a stricter Markdown rule would read a nested "```markdown\n```python" wrapper differently, and
# that wrapper is a registered format failure of the standard read (granite, 2026-10-30), which must not move. The
# fence's trailing spaces are looked at, not taken, so a closed block's match still ends in its backticks.
_FENCE = re.compile(r"```[ \t]*([A-Za-z0-9_+.-]*)[^\n]*\n(.*?)(?:\n`{3,}|(?<=\n)`{3,}|`{3,}(?=[ \t]*(?:\n|\Z))|\Z)",
                    re.S)
_TAG_LINE = re.compile(r"[ \t]*(python3?|py)[ \t]*\n", re.I)
_MAIN_GUARD = re.compile(r"^if\s+__name__\s*==\s*['\"]__main__['\"]\s*:.*\Z", re.S | re.M)


def defines(code: str, entry_point: str) -> bool:
    return re.search(rf"^[ \t]*def\s+{re.escape(entry_point)}\s*\(", str(code), re.M) is not None


def without_main(code: str) -> str:
    """The code with a trailing ``if __name__ == "__main__":`` block removed: a demo there reads
    stdin or prints, and the tests are what run it."""
    return _MAIN_GUARD.sub("", str(code)).rstrip() + "\n"


def extract_code(text: str, entry_point: str) -> str | None:
    """The code a reply offers for ``entry_point``, or None.

    The first fenced block that defines it; else the first Python (or unlabelled) block; else an
    unfenced ``def <entry_point>`` to the end of the reply. A fence the budget cut runs to the end of
    the reply, so a truncated function is still run and fails on its own merits.

    A bare fence whose first line is only a language tag is read as that language, the tag dropped:
    Qwen2.5-Coder 0.5B and 3B open every block that way (decision 73's baselines), and left in, the
    stray ``python`` line fails each program on a NameError. EvalPlus never meets the case, since it
    writes the opening fence into the answer itself, and its sanitizer would drop the stray name."""
    s = strip_thinking_all(text)
    blocks = []
    for lang, body in _FENCE.findall(s):
        tag = None if lang else _TAG_LINE.match(body)
        blocks.append((tag.group(1).lower(), body[tag.end():]) if tag else (lang.lower(), body))
    python = [body for lang, body in blocks if lang in ("python", "py", "python3", "")]
    for body in python + [body for _, body in blocks]:
        if defines(body, entry_point):
            return without_main(body)
    if python:
        return without_main(python[0])
    m = re.search(rf"^def\s+{re.escape(entry_point)}\s*\(", s, re.M)
    return without_main(s[m.start():]) if m else None


def _compiles(source: str) -> bool:
    try:
        compile(source, "<prompt>", "exec")
    except SyntaxError:
        return False
    return True


def split_future(code: str) -> tuple[str, str]:
    """A whole module's ``from __future__`` imports, and the module without them.

    Python accepts a future import only at a file's start, after at most a docstring. Placed after the prompt it is a
    SyntaxError, which scored a reply that runs alone as wrong: 73 of FreshFn's 200 thinking replies opened with a
    docstring and ``from __future__ import annotations`` (`docs/plan/reviews/fresh-fn-claim-audit.md`). Only
    module-level imports are taken, whole lines, from code that parses. Code with none comes back unchanged, as
    ``("", code)``."""
    if "__future__" not in code:
        return "", code
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return "", code
    spans = [(n.lineno, n.end_lineno) for n in tree.body if isinstance(n, ast.ImportFrom) and n.module == "__future__"]
    if not spans:
        return "", code
    lines = code.splitlines(keepends=True)
    taken = {i for a, b in spans for i in range(a, b + 1)}
    head = "".join(lines[i - 1] for i in sorted(taken))
    return (head if head.endswith("\n") else head + "\n"), "".join(x for i, x in enumerate(lines, 1) if i not in taken)


def humaneval_program(problem: dict, code: str) -> str:
    """The program the tests run against.

    The problem's own prompt comes first, so its imports and helper functions exist (HumanEval/10's
    ``make_palindrome`` calls the prompt's ``is_palindrome``). Code that defines the entry point
    replaces the prompt's stub by coming after it; its own ``from __future__`` imports go before the prompt, the only
    place Python takes them (`split_future`). Code that does not define it is read as HumanEval reads a completion, the
    body that continues the prompt."""
    prompt = str(problem["prompt"])
    if defines(code, problem["entry_point"]):
        stub = prompt if _compiles(prompt) else prompt.rstrip("\n") + "\n    pass\n"
        future, rest = split_future(textwrap.dedent(str(code)))
        return f"{future}{stub.rstrip()}\n\n\n{rest}"
    return prompt + str(code)


def with_tests(program: str, problem: dict) -> str:
    return f"{program}\n\n{problem['test']}\n\ncheck({problem['entry_point']})\n"


# The sandbox. The threat is careless code rather than an attacker -- a loop that never ends, a
# test that writes a file, a demo that opens a socket -- and these limits are the ones HumanEval's
# own harness sets (`reliability_guard`), plus a network namespace where the machine allows one.
SANDBOX_MEMORY = 1 << 30
SANDBOX_FILE_BYTES = 1 << 24
SANDBOX_GUARD = """\
import builtins as _b, os as _o, resource as _r, shutil as _s, socket as _k, subprocess as _p, sys as _y
_r.setrlimit(_r.RLIMIT_AS, ({memory}, {memory}))
_r.setrlimit(_r.RLIMIT_FSIZE, ({fsize}, {fsize}))
_r.setrlimit(_r.RLIMIT_CPU, ({cpu}, {cpu}))
def _refused(*_a, **_kw):
    raise PermissionError("refused by the benchmark sandbox")
class _NoSocket(_k.socket):
    def __init__(self, *_a, **_kw):
        _refused()
_k.socket = _k.SocketType = _NoSocket
for _n in ("create_connection", "create_server", "socketpair", "fromfd", "getaddrinfo"):
    setattr(_k, _n, _refused)
for _n in ("system", "popen", "kill", "killpg", "fork", "forkpty", "_exit", "remove", "unlink", "rmdir",
           "removedirs", "rename", "renames", "replace", "truncate", "chmod", "chown", "lchown", "putenv",
           "unsetenv", "setuid", "setgid", "execv", "execve", "execvp", "execvpe", "spawnv", "spawnve"):
    if hasattr(_o, _n):
        setattr(_o, _n, _refused)
for _n in ("rmtree", "move", "chown"):
    setattr(_s, _n, _refused)
for _n in ("Popen", "run", "call", "check_call", "check_output", "getoutput", "getstatusoutput"):
    setattr(_p, _n, _refused)
_b.exit = _b.quit = _y.exit = _refused
del _n
"""
_NETNS: list[str] | None = None


def netns_prefix() -> list[str]:
    """``unshare -rn`` when this machine lets an unprivileged user make a network namespace -- the
    child then has no network at all -- else nothing, and the guard's socket refusal is the only
    wall. Probed once per process."""
    global _NETNS
    if _NETNS is None:
        _NETNS = []
        exe = shutil.which("unshare")
        if exe:
            try:
                ok = subprocess.run([exe, "-rn", "true"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL, timeout=10).returncode == 0
            except (OSError, subprocess.SubprocessError):
                ok = False
            if ok:
                _NETNS = [exe, "-rn"]
    return list(_NETNS)


def sandbox_network() -> str:
    return "network namespace (unshare -rn) and socket refusal" if netns_prefix() else "socket refusal only"


def _kill_group(proc: subprocess.Popen) -> None:
    """The whole process group, at once: the program was started in a session of its own."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def run_sandboxed(program: str, *, timeout: float, python: str | None = None, preload: tuple = ()) -> dict:
    """Run ``program`` in a fresh temporary directory and say how it ended.

    ``passed`` is exit 0 **and** a random line printed after the program's last statement, so a
    program that leaves early with status 0 cannot pass. ``timeout`` is wall-clock seconds; on
    overrun the process group is killed and the status is ``timeout``. Output goes to files in the
    directory (capped by RLIMIT_FSIZE) rather than pipes, so a program that prints forever cannot
    fill this process's memory. The directory is removed whatever happened.

    ``preload`` names modules imported before the guard, where they are installed: the guard refuses
    the os calls numpy's import makes, and EvalPlus's checker has numpy loaded already, so a
    candidate's ``import numpy`` works there (`scripts/codebars.py`)."""
    sentinel = f"bench-product-ok-{uuid.uuid4().hex}"
    guard = SANDBOX_GUARD.format(memory=SANDBOX_MEMORY, fsize=SANDBOX_FILE_BYTES, cpu=int(math.ceil(timeout)) + 1)
    early = "".join(f"try:\n    import {m}\nexcept ImportError:\n    pass\n" for m in preload)
    source = f"{early}{guard}\n{program}\n\nprint({sentinel!r})\n"
    t0 = time.monotonic()
    status, code = None, None
    with tempfile.TemporaryDirectory(prefix="bench-product-") as tmp:
        path = Path(tmp) / "program.py"
        path.write_text(source, encoding="utf-8")
        out_path, err_path = Path(tmp) / "stdout.txt", Path(tmp) / "stderr.txt"
        env = {"PATH": os.defpath, "HOME": tmp, "TMPDIR": tmp, "LANG": "C.UTF-8", "PYTHONHASHSEED": "0",
               "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}           # one thread, as EvalPlus's guard sets
        argv = netns_prefix() + [python or sys.executable, "-I", "-B", str(path)]
        with open(out_path, "wb") as out, open(err_path, "wb") as err:
            try:
                proc = subprocess.Popen(argv, cwd=tmp, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                                        start_new_session=True)
            except OSError as exc:
                return {"status": "error", "returncode": None, "seconds": round(time.monotonic() - t0, 3),
                        "stderr_tail": f"could not start: {exc}"}
            try:
                code = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                _kill_group(proc)
                status = "timeout"
        stdout = out_path.read_bytes()[-65536:].decode("utf-8", "replace")
        stderr = err_path.read_bytes()[-4096:].decode("utf-8", "replace")
    if status is None:
        status = "passed" if code == 0 and sentinel in stdout else "failed"
    # stdout's tail (sentinel removed) for a caller that reads what the program printed: codeagent's test feedback
    return {"status": status, "returncode": code, "seconds": round(time.monotonic() - t0, 3),
            "stderr_tail": stderr[-600:], "stdout_tail": stdout.replace(sentinel, "")[-8000:]}


def score_humaneval(problem: dict, code: str | None, *, timeout: float) -> dict:
    if code is None:
        return {"pred": "no-code", "correct": 0, "code": None, "sandbox": None}
    result = run_sandboxed(with_tests(humaneval_program(problem, code), problem), timeout=timeout)
    return {"pred": result["status"], "correct": int(result["status"] == "passed"), "code": code,
            "sandbox": result}


def score_reply(item: Item, reply: str, *, exec_timeout: float) -> dict:
    """``{"pred", "correct", ...}`` for one reply to one item, by the task's rule (`SCORING`)."""
    if item.task in MC_TASKS:
        pred = first_letter(reply)
        return {"pred": pred, "correct": int(pred is not None and LETTERS.index(pred) == int(item.gold))}
    if item.task == "gsm8k":
        pred = final_number(reply)
        return {"pred": pred, "correct": int(pred is not None and pred == item.gold)}
    if item.task == "humaneval":
        return score_humaneval(item.problem, extract_code(reply, item.problem["entry_point"]), timeout=exec_timeout)
    raise ValueError(f"unknown task {item.task!r}")


def humaneval_harness(items: list[Item], *, timeout: float) -> dict:
    """The control on the harness, before any model runs: every problem's canonical solution must
    pass and a ``return None`` stub must fail, through the same assembly and the same sandbox the
    replies go through. A harness that cannot run a correct solution would score every arm 0 for a
    reason that has nothing to do with the arms; one whose tests never run would pass the stub."""
    canonical_failed, stub_passed = [], []
    for it in items:
        p = it.problem
        if score_humaneval(p, p["canonical_solution"], timeout=timeout)["pred"] != "passed":
            canonical_failed.append(p["task_id"])
        if score_humaneval(p, "    return None\n", timeout=timeout)["pred"] == "passed":
            stub_passed.append(p["task_id"])
    n = max(1, len(items))
    out = {"n": len(items), "canonical_pass_rate": round(1 - len(canonical_failed) / n, 4),
           "canonical_failed": canonical_failed, "stub_pass_rate": round(len(stub_passed) / n, 4),
           "stub_passed": stub_passed, "network": sandbox_network(), "timeout_s": timeout}
    out["ok"] = out["canonical_pass_rate"] >= 0.98 and out["stub_pass_rate"] <= 0.10
    return out


def scorer_fingerprint() -> str | None:
    """A hash of every function and constant a score depends on. ``--resume`` refuses to add
    questions scored by one scorer to questions scored by another."""
    # the extraction's patterns as well as its functions: a pattern is a constant its source only names, and the
    # fence's change of 2026-11-17 would otherwise leave the hash as it was
    parts = [MC_PROMPT, HELLASWAG_QUESTION, GSM8K_PROMPT, HUMANEVAL_PROMPT, SANDBOX_GUARD, _FENCE.pattern,
             _TAG_LINE.pattern, _MAIN_GUARD.pattern]
    try:
        parts += [inspect.getsource(f) for f in (strip_thinking_all, first_letter, final_number, extract_code,
                                                 without_main, humaneval_program, with_tests, run_sandboxed,
                                                 score_humaneval, score_reply, BG.final_number,
                                                 BG.normalise_number)]
    except (OSError, TypeError):
        return None
    return _sha("\n\x00".join(parts))


def alt_scorer_fingerprint() -> str | None:
    """The second GSM8K extractor's own hash. Kept out of `scorer_fingerprint` on purpose: the
    official score is unchanged by it, so a run started before it (step 2's) still resumes; a resume
    across a change of the second extractor itself is refused (`resume_problems`)."""
    try:
        parts = [inspect.getsource(f) for f in (final_number_alt, strip_thinking_all, BG.final_number,
                                                BG.normalise_number)]
    except (OSError, TypeError):
        return None
    return _sha("\n\x00".join(parts + [_ALT_CUE.pattern, _SENTENCE_BREAK.pattern, BG._NUMBER.pattern]))


# --------------------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------------------

def route_summary(routes) -> dict:
    """One question's routes, read as the pre-registration reads them: ``ok`` only when every
    piece `turn_detail` made of it went to chat. ``route`` is the one route, "mixed" or "none"."""
    routes = [str(r) for r in (routes or [])]
    n = {kind: routes.count(kind) for kind in ("tell", "ask", "chat")}
    route = routes[0] if routes and len(set(routes)) == 1 else ("mixed" if routes else "none")
    return {"route": route, "ok": bool(routes) and n["chat"] == len(routes), "n_segments": len(routes),
            "n_tell": n["tell"], "n_ask": n["ask"], "n_chat": n["chat"]}


def route_counts(rows: list[dict]) -> dict:
    """An arm's routing over one task's questions: how many failed the rule and why. A question
    that raised is counted under ``errors`` in its cell, not here."""
    summaries = [route_summary(r.get("routes")) for r in rows]
    return {"failures": sum(1 for r, s in zip(rows, summaries) if not s["ok"] and not r.get("error")),
            "any_tell": sum(1 for s in summaries if s["n_tell"]),
            "any_ask": sum(1 for s in summaries if s["n_ask"]),
            "no_route": sum(1 for s in summaries if not s["n_segments"]),
            "split": sum(1 for s in summaries if s["n_segments"] > 1),
            "segments_mean": round(float(np.mean([s["n_segments"] for s in summaries])), 2) if summaries else None,
            "all_chat": sum(1 for s in summaries if s["ok"])}


# --------------------------------------------------------------------------------------
# Records
# --------------------------------------------------------------------------------------

REPLY_CAP = 16000
CODE_CAP = 8000


def record_form(text: str) -> str:
    """``text`` as a record keeps it (`make_record`): its first `REPLY_CAP` characters and a count of the rest."""
    return text[:REPLY_CAP] + ("" if len(text) <= REPLY_CAP else f" [... {len(text) - REPLY_CAP} chars]")


def make_record(item: Item, spec: ArmSpec, out: dict, scored: dict) -> dict:
    """The full record of one question under one arm (the JSONL line). `compact` is what the JSON
    keeps of it."""
    reply = str(out.get("reply") or "")
    rec = {"arm": spec.name, "task": item.task, "id": item.id, "group": item.group, "gold": item.gold,
           "pred": scored.get("pred"), "reply_correct": int(scored.get("correct") or 0),
           "seconds": round(float(out.get("seconds") or 0.0), 3), "error": out.get("error"),
           "think_unclosed": think_unclosed(reply), "prompt_sha256": _sha(item.prompt)}
    if spec.product:
        counters = out.get("bridge") or {}
        summary = route_summary(out.get("routes"))
        # Cut by anything that ends a generation early: the budget, the clock, the loop stop
        # (``n_hit_tokens``, ``n_hit_time``, ``n_hit_loop``).
        rec.update({"routes": list(out.get("routes") or []), "route": summary["route"],
                    "route_ok": bool(summary["ok"]) and not out.get("error"),
                    "n_segments": summary["n_segments"], "new_tokens": counters.get("n_new_tokens"),
                    "cut": any(v for k, v in counters.items() if k.startswith("n_hit_")),
                    "looped": bool(counters.get("n_hit_loop")), "bridge": counters,
                    # Row A38 step 3: chat prompts of this question built with the identity line
                    # alone (`TextBridge.n_plain`), so the plain arm can be shown to have done anything.
                    "plain": int(counters.get("n_plain") or 0)})
        if spec.think_budget is not None:
            # Row A38 step 6: whether the budget closed a think block on this question
            # (`TextBridge.n_think_forced`). A forced close is not a cut; ``cut`` stays the counters'.
            rec["think_forced"] = bool(counters.get("n_think_forced"))
        if spec.no_system_on_tasks:
            # Row A38 step 8, on its arm alone: chat prompts of this question asked with no system message
            # (`TextBridge.n_no_system`), so the arm can be shown to have done anything.
            rec["no_system"] = int(counters.get("n_no_system") or 0)
    else:
        rec.update({"routes": None, "route": None, "route_ok": True, "n_segments": None,
                    "new_tokens": out.get("new_tokens"), "cut": out.get("cut"), "looped": None, "plain": None})
        if spec.think_budget is not None:
            # Row A38's reference arm (`base_think_generate`): whether the budget closed the block, and its
            # length as generated (None when no block opened). ``cut`` is the answer running out of room.
            rec.update(think_forced=bool(out.get("think_forced")), think_tokens=out.get("think_tokens"))
    rec["correct"] = int(rec["reply_correct"] and rec["route_ok"])
    if item.task == "gsm8k":
        # The second extractor (amended 2026-10-01), reported beside the official score and never it.
        rec["pred_alt"] = final_number_alt(reply)
        rec["reply_correct_alt"] = int(rec["pred_alt"] is not None and rec["pred_alt"] == item.gold)
        rec["correct_alt"] = int(rec["reply_correct_alt"] and rec["route_ok"])
    rec["reply"] = record_form(reply)
    if "answer" in out:
        # Row A38 step 6: what the user was shown, where ``reply`` is what the model wrote (`product_turn`).
        rec["answer"] = record_form(str(out["answer"]))
    if item.task == "humaneval":
        code = scored.get("code")
        rec["code"] = None if code is None else str(code)[:CODE_CAP]
        rec["sandbox"] = scored.get("sandbox")
    return rec


COMPACT_KEYS = ("id", "group", "correct", "reply_correct", "route_ok", "routes", "pred", "gold", "seconds",
                "new_tokens", "cut", "looped", "think_unclosed", "error", "plain",
                "pred_alt", "reply_correct_alt", "correct_alt")


def compact(rec: dict) -> dict:
    """What the JSON keeps per question: enough to pair arms and count routes, and nothing of the
    reply's text, which is in the records file. Row A38 step 6's ``think_forced``, the reference
    arm's ``think_tokens`` and step 8's ``no_system`` only where the arm records them, so every other
    arm's rows are what they were."""
    return {**{k: rec.get(k) for k in COMPACT_KEYS},
            **{k: rec[k] for k in ("think_forced", "think_tokens", "no_system") if k in rec}}


# --------------------------------------------------------------------------------------
# Statistics and the row's fields
# --------------------------------------------------------------------------------------

def paired(a, b, *, labels: tuple[str, str], n_boot: int, seed: int) -> dict:
    """``mean(a) - mean(b)`` over the same questions, `bench_general.paired_bootstrap`'s interval
    and sign test, with the win counts named after the two arms."""
    got = BG.paired_bootstrap(list(a), list(b), n_boot=n_boot, seed=seed)
    if "adapted_won" in got:
        won, lost = got.pop("adapted_won"), got.pop("base_won")
        got[f"{labels[0]}_won"], got[f"{labels[1]}_won"] = won, lost
    got["labels"] = list(labels)
    return got


def _by_id(rows: list[dict]) -> dict[str, dict]:
    return {r["id"]: r for r in rows}


def paired_rows(a_rows: list[dict], b_rows: list[dict], order: list[str], *, field: str,
                labels: tuple[str, str], n_boot: int, seed: int) -> dict:
    """The paired difference over the questions both arms answered, in the items' order. A run
    killed half way pairs on what it has, and ``n`` says how much that is."""
    a, b = _by_id(a_rows), _by_id(b_rows)
    common = [i for i in order if i in a and i in b] + sorted((set(a) & set(b)) - set(order))
    return paired([float(a[i][field]) for i in common], [float(b[i][field]) for i in common],
                  labels=labels, n_boot=n_boot, seed=seed)


def has_alt(rows: list[dict]) -> bool:
    """Every row carries the second extractor's score: GSM8K rows written since it exists."""
    return bool(rows) and all(r.get("correct_alt") is not None for r in rows)


def arm_cell(rows: list[dict], *, product: bool, n_boot: int, seed: int) -> dict:
    secs = [float(r.get("seconds") or 0.0) for r in rows]
    toks = [int(r["new_tokens"]) for r in rows if r.get("new_tokens") is not None]
    cell = {"n": len(rows),
            "acc": BG.bootstrap_mean([float(r["correct"]) for r in rows], n_boot=n_boot, seed=seed),
            "acc_as_answered": BG.bootstrap_mean([float(r["reply_correct"]) for r in rows], n_boot=n_boot, seed=seed),
            "no_prediction": sum(1 for r in rows if r.get("pred") is None),
            "cut": sum(1 for r in rows if r.get("cut")),
            "looped": sum(1 for r in rows if r.get("looped")),
            "think_unclosed": sum(1 for r in rows if r.get("think_unclosed")),
            "errors": sum(1 for r in rows if r.get("error")),
            "seconds_total": round(sum(secs), 1),
            "seconds_per_question": round(float(np.mean(secs)), 2) if secs else None,
            "seconds_max": round(max(secs), 2) if secs else None,
            "new_tokens_median": float(np.median(toks)) if toks else None}
    if has_alt(rows):
        # GSM8K's second extractor, reported and never the bar (amended 2026-10-01).
        cell["acc_alt"] = BG.bootstrap_mean([float(r["correct_alt"]) for r in rows], n_boot=n_boot, seed=seed)
    if product:
        cell["routes"] = route_counts(rows)
        if any("plain" in r for r in rows):
            # Row A38 step 3, on runs that record it: questions whose chat prompt was the plain one.
            cell["questions_plain"] = sum(1 for r in rows if r.get("plain"))
        if any("think_forced" in r for r in rows):
            # Row A38 step 6, on the arm that records it: questions whose think block the budget closed.
            cell["think_forced"] = sum(1 for r in rows if r.get("think_forced"))
        if any("no_system" in r for r in rows):
            # Row A38 step 8, on the arm that records it: questions asked with no system message.
            cell["questions_no_system"] = sum(1 for r in rows if r.get("no_system"))
    elif any("think_tokens" in r for r in rows):
        cell.update(ref_think_cell(rows))
    return cell


def ref_think_cell(rows: list[dict]) -> dict:
    """Row A38's reference arm over some questions: how many opened a think block, how many the budget
    closed, and the median block length (`base_think_generate`'s ``think_tokens``) of those that opened.
    ``think_opened`` near zero on a full task says thinking was not on, whatever the flag said."""
    lengths = [int(r["think_tokens"]) for r in rows if r.get("think_tokens") is not None]
    return {"think_opened": len(lengths), "think_forced": sum(1 for r in rows if r.get("think_forced")),
            "think_tokens_median": float(np.median(lengths)) if lengths else None,
            "think_tokens_max": max(lengths) if lengths else None}


def per_group(rows_by_arm: dict[str, list[dict]]) -> dict:
    """Per cell before the pool (CLAUDE.md): MMLU's subjects, HellaSwag's sources."""
    groups: dict[str, dict[str, list[float]]] = {}
    for arm, rows in rows_by_arm.items():
        for r in rows:
            groups.setdefault(str(r.get("group")), {}).setdefault(arm, []).append(float(r["correct"]))
    return {g: {"n": max(len(v) for v in arms.values()),
                **{arm: round(float(np.mean(v)), 4) for arm, v in arms.items()}}
            for g, arms in sorted(groups.items())}


COMPARISONS = (  # (arm, against, why)
    (TODAY, BASE, "the floor against the reference"),
    (V2, BASE, "the bar: within 0.03 on every task"),
    (THINK, BASE, "the thinking rule (GSM8K)"),
    (MUTANT, BASE, "reported"),
    (V2, TODAY, "what A39 v2 buys; reported on GSM8K and HumanEval"),
    (THINK, V2, "what thinking adds to product-v2; reported"),
    (MUTANT, V2, "the mutant check (GSM8K)"),
    (PLAIN, V2, "step 3's rule (GSM8K, fresh slice): >= +0.05 with lo > 0"),
    (PLAIN, BASE, "step 3's confirmation on step 2's 100: within 0.03"),
    (BUDGETED, BASE, "step 6's references (with product-v2); its bars are scripts/a38_step6.py's"),
    (BUDGETED, V2, "step 6's references (with base); its bars are scripts/a38_step6.py's"),
    (REF_THINK, BASE, "reported only: what thinking with the budget adds to plain Qwen3; --mode ref-pair reads it "
                      "against step 6's arm"),
)


def summarise(results: dict, item_ids: dict, *, n_boot: int, seed: int, gsm8k_slice: str | None = None,
              gates: bool = True, bars_in: str | None = None) -> dict:
    """Every number the row reads, from the per-question records alone: each arm's accuracy per
    task with its interval, the paired differences, the pool, and the bars as fields.
    ``gsm8k_slice`` is which GSM8K problems these are (`items_meta`), which step 3's rule needs.
    ``gates`` False (the reference arm's run, reported only) leaves every bar, check and rule out, so
    the artefact holds no verdict a reader could take for one. ``bars_in`` (row A38 step 7's run) leaves
    them out too and says where that row's bars are read instead."""
    tasks = [t for t in TASKS if any(t in (results.get(a) or {}) for a in results)]
    out: dict = {"tasks": {}, "pooled": {}, "bars": {}, "mutant_check": None, "thinking_rule": None,
                 "floors": {}, "ceiling": {}}
    pooled_rows: dict[str, list[dict]] = {}
    for task in tasks:
        rows = {arm: list(((results.get(arm) or {}).get(task) or {}).get("per_question") or []) for arm in ALL_ARMS}
        rows = {arm: r for arm, r in rows.items() if r}
        order = list(item_ids.get(task) or [])
        cell = {"n_items": len(order) or None, "floor_random_guess": GUESS_FLOOR[task],
                "arms": {arm: arm_cell(r, product=ARM_SPECS[arm].product, n_boot=n_boot, seed=seed)
                         for arm, r in rows.items()},
                "paired": {}, "paired_as_answered": {}, "per_group": per_group(rows)}
        for arm, against, _why in COMPARISONS:
            if arm in rows and against in rows:
                key = f"{arm} - {against}"
                cell["paired"][key] = paired_rows(rows[arm], rows[against], order, field="correct",
                                                  labels=(arm, against), n_boot=n_boot, seed=seed)
                cell["paired_as_answered"][key] = paired_rows(rows[arm], rows[against], order,
                                                              field="reply_correct", labels=(arm, against),
                                                              n_boot=n_boot, seed=seed)
                if has_alt(rows[arm]) and has_alt(rows[against]):
                    # The second GSM8K extractor's differences: reported, never the bar.
                    cell.setdefault("paired_alt", {})[key] = paired_rows(rows[arm], rows[against], order,
                                                                         field="correct_alt", labels=(arm, against),
                                                                         n_boot=n_boot, seed=seed)
        out["tasks"][task] = cell
        out["floors"][task] = {"random_guess": GUESS_FLOOR[task],
                               TODAY: (cell["arms"].get(TODAY) or {}).get("acc", {}).get("value")}
        out["ceiling"][task] = {BASE: (cell["arms"].get(BASE) or {}).get("acc", {}).get("value")}
        for arm, r in rows.items():
            pooled_rows.setdefault(arm, []).extend({**q, "id": f"{task}/{q['id']}"} for q in r)
    pool_order = [f"{t}/{i}" for t in tasks for i in (item_ids.get(t) or [])]
    out["pooled"] = {"tasks": tasks,
                     "arms": {arm: arm_cell(r, product=ARM_SPECS[arm].product, n_boot=n_boot, seed=seed)
                              for arm, r in pooled_rows.items()},
                     "paired": {f"{arm} - {BASE}": paired_rows(r, pooled_rows[BASE], pool_order, field="correct",
                                                               labels=(arm, BASE), n_boot=n_boot, seed=seed)
                                for arm, r in pooled_rows.items() if arm != BASE and BASE in pooled_rows},
                     "note": "every question of every task weighted once; read the tasks first, they are different "
                             "problems"}
    comparisons = {f"{arm} - {against}": why for arm, against, why in COMPARISONS}
    if not gates or bars_in:
        for key in ("bars", "mutant_check", "thinking_rule"):
            del out[key]
        out.update(comparisons=comparisons, **({"bars_in": bars_in} if bars_in else {"reported_only": True}))
        return out
    out["bars"] = bars(out["tasks"])
    out["mutant_check"] = mutant_check(out["tasks"])
    out["thinking_rule"] = thinking_rule(out["tasks"])
    out["plain_rule"] = plain_rule(out["tasks"], gsm8k_slice=gsm8k_slice)
    out["comparisons"] = comparisons
    return out


def bars(tasks: dict) -> dict:
    """The pre-registered bars. product-v2 within 0.03 of base is read on the point estimate (the
    interval is reported); ``lower_bound_clears`` is the stricter reading, beside it."""
    within = {}
    for task, cell in tasks.items():
        d = cell["paired"].get(f"{V2} - {BASE}")
        if d and d.get("value") is not None:
            within[task] = {"value": d["value"], "lo": d["lo"], "hi": d["hi"], "n": d["n"],
                            "passes": abs(d["value"]) <= BAR_WITHIN, "lower_bound_clears": d["lo"] >= -BAR_WITHIN}
    every = all(t in within for t in TASKS)
    return {
        "product_v2_within_0.03_of_base": {
            "rule": f"|product-v2 - base| <= {BAR_WITHIN} on every task, paired over questions, 'correct' (route "
                    "failures scored 0); the 95% interval is reported",
            "per_task": within, "tasks_missing": [t for t in TASKS if t not in within],
            "passes": (all(r["passes"] for r in within.values()) if every else None)},
        "product_v2_minus_today": {
            "rule": "reported, not barred: GSM8K and HumanEval",
            "per_task": {t: tasks[t]["paired"].get(f"{V2} - {TODAY}") for t in ("gsm8k", "humaneval")
                         if t in tasks and tasks[t]["paired"].get(f"{V2} - {TODAY}")}},
    }


def mutant_check(tasks: dict) -> dict:
    """product-v2 with the adapters forced on must lose GSM8K by more than 0.10."""
    cell = tasks.get("gsm8k") or {}
    d = (cell.get("paired") or {}).get(f"{MUTANT} - {V2}")
    if not d or d.get("value") is None:
        return {"rule": f"mutant - product-v2 on GSM8K < -{MUTANT_LOSS}", "passes": None, "why": "not run"}
    as_answered = (cell.get("paired_as_answered") or {}).get(f"{MUTANT} - {V2}") or {}
    return {"rule": f"mutant - product-v2 on GSM8K < -{MUTANT_LOSS} ('correct', route failures scored 0)",
            "value": d["value"], "lo": d["lo"], "hi": d["hi"], "n": d["n"], "passes": d["value"] < -MUTANT_LOSS,
            "as_answered": {"value": as_answered.get("value"), "lo": as_answered.get("lo"),
                            "hi": as_answered.get("hi"),
                            "passes": None if as_answered.get("value") is None
                            else as_answered["value"] < -MUTANT_LOSS},
            "note": "if both arms' route failures floor GSM8K, 'correct' cannot move and the check fails for that "
                    "reason; the as-answered reading says whether the generation itself saw the adapters"}


def thinking_rule(tasks: dict) -> dict:
    """Thinking is a separate decision only if it beats base on GSM8K by >= 0.05, interval above 0."""
    d = ((tasks.get("gsm8k") or {}).get("paired") or {}).get(f"{THINK} - {BASE}")
    if not d or d.get("value") is None:
        return {"rule": f"think - base on GSM8K >= {THINK_GAIN} with lo > 0", "worth_a_decision": None,
                "why": "not run"}
    return {"rule": f"think - base on GSM8K >= {THINK_GAIN} with lo > 0", "value": d["value"], "lo": d["lo"],
            "hi": d["hi"], "n": d["n"], "worth_a_decision": d["value"] >= THINK_GAIN and d["lo"] > 0.0,
            "note": "a separate decision, weighed against latency (seconds_per_question of both arms)"}


def plain_rule(tasks: dict, *, gsm8k_slice: str | None) -> dict:
    """Row A38 step 3's decision rule, as pre-registered: on the **fresh** GSM8K slice, plain
    becomes the product setting if product-v2-plain - product-v2 >= +0.05 with the interval's lower
    bound above 0; it is then confirmed once on step 2's 100 against base, within 0.03.

    Beside the verdict, what it is read with: every arm's seconds per question (thinking becomes a
    setting only through a separate decision that weighs them), and how many of plain's questions
    were asked plainly at all. None would make it product-v2 under another name, so the verdict is
    then None and not False. On step 2's 100 there is no verdict, only the confirmation."""
    cell = tasks.get("gsm8k") or {}
    arms = cell.get("arms") or {}
    out: dict = {"rule": f"{PLAIN} - {V2} on GSM8K >= +{PLAIN_GAIN} with lo > 0, read on the {FRESH_SLICE} slice; "
                         f"then confirmed once on step 2's 100: |{PLAIN} - {BASE}| <= {BAR_WITHIN}",
                 "slice": gsm8k_slice,
                 "seconds_per_question": {arm: a.get("seconds_per_question") for arm, a in arms.items()},
                 "questions_plain": {arm: a.get("questions_plain") for arm, a in arms.items()
                                     if a.get("questions_plain") is not None},
                 "plain_minus_v2": None, "clears": None, "becomes_product_setting": None, "confirmation": None}
    d = (cell.get("paired") or {}).get(f"{PLAIN} - {V2}")
    live = bool((arms.get(PLAIN) or {}).get("questions_plain"))
    if not d or d.get("value") is None:
        out["why"] = f"{PLAIN} and {V2} were not both run on GSM8K"
    else:
        out["plain_minus_v2"] = d
        out["clears"] = bool(d["value"] >= PLAIN_GAIN and d["lo"] > 0.0)
        if not live:
            out["why"] = (f"no question of {PLAIN} was asked with the plain prompt: it is {V2} under another name, "
                          "so the rule has nothing to read")
        elif gsm8k_slice != FRESH_SLICE:
            out["why"] = f"the rule is read on the {FRESH_SLICE} slice only; these are the {gsm8k_slice} problems"
        else:
            out["becomes_product_setting"] = out["clears"]
    c = (cell.get("paired") or {}).get(f"{PLAIN} - {BASE}")
    if gsm8k_slice == STEP2_SLICE and c and c.get("value") is not None:
        out["confirmation"] = {"value": c["value"], "lo": c["lo"], "hi": c["hi"], "n": c["n"],
                               "passes": abs(c["value"]) <= BAR_WITHIN, "lower_bound_clears": c["lo"] >= -BAR_WITHIN}
    # The second GSM8K extractor (amended 2026-10-01): beside the verdict, which it never moves.
    out["second_extractor"] = {
        "note": "reported, not the bar: final_number_alt (SCORING['gsm8k_alt']); the verdict above reads the "
                "official score only",
        "acc": {arm: (a.get("acc_alt") or {}).get("value") for arm, a in arms.items() if a.get("acc_alt")},
        "plain_minus_v2": (cell.get("paired_alt") or {}).get(f"{PLAIN} - {V2}")}
    return out


# --------------------------------------------------------------------------------------
# The product: the shipped Mind, and each arm's settings on its bridge
# --------------------------------------------------------------------------------------

def shipped_mind_kwargs(worth: str, device: str) -> tuple[dict, dict]:
    """``Mind.load``'s keyword arguments for `SHIPPED_LINE`, as `scripts/chat.py` builds them
    (its ``Mind.load`` call, flag by flag, with chat.py's defaults for every flag the line leaves
    out), and where the two thresholds came from."""
    from eval_mind import resolve_hop_fire  # the file chat.py reads, read the way chat.py reads it

    from jepa.mind.attr import resolve_tau
    from jepa.mind.bridge import DEFAULT_MAX_NEW_TOKENS
    from jepa.mind.system import DEFAULT_BRIDGE_COLLAPSE, DEFAULT_BRIDGE_GATE, parse_hops

    hop_fire, hop_from = resolve_hop_fire(SHIPPED_HOP_FIRE)
    attr_tau, attr_from = resolve_tau(SHIPPED_ATTR_TAU)
    kwargs = dict(device=device, memory_path=None, worth_path=worth, k=4, hops=parse_hops("learned"),
                  expand_k=4, expand_decay=0.8, hop_k=2, hop_min_sim=0.1, hop_when="during", hop_fire=hop_fire,
                  hop_place="rebuild", hop_max=1, compose_slots=1, recall_min_sim=None, abstain_threshold=None,
                  second_look=True, sleep_every=50, max_new_tokens=24,
                  cpu_weights="float32" if device != "cpu" else "float16",
                  answerer="reader", bridge_gate=DEFAULT_BRIDGE_GATE, bridge_collapse=DEFAULT_BRIDGE_COLLAPSE,
                  bridge_lm="self", bridge_device=device, bridge_max_new_tokens=DEFAULT_MAX_NEW_TOKENS,
                  bridge_history=6, phrase=True, correct="snap", bind_check=True, attr_check=True,
                  attr_path="checkpoints/mind-attr.npz", attr_tau=attr_tau)
    return kwargs, {"hop_fire": hop_from, "attr_tau": attr_from}


def load_product_mind(checkpoint: str, worth: str, device: str):
    """The shipped assistant, with chat.py's after-load settings: grounding at its default, the
    1.8 s clock, and no A39 budget (each arm sets its own)."""
    from jepa.mind.bridge import DEFAULT_GROUNDING
    from jepa.mind.system import Mind

    kwargs, provenance = shipped_mind_kwargs(worth, device)
    mind = Mind.load(checkpoint, **kwargs)
    if mind.bridge is None or not getattr(mind.bridge, "is_reader_lm", False):
        raise SystemExit("the shipped assistant converses with the reader's own weights (--bridge-lm self); this "
                         "Mind has no such bridge")
    if mind.reader.model.lora_merged:
        raise SystemExit(f"{checkpoint} was loaded merged: the base arm needs the adapters separable")
    mind.bridge.grounding = DEFAULT_GROUNDING
    mind.bridge.max_seconds = SHIPPED_MAX_SECONDS
    mind.bridge.chat_max_new_tokens = None
    mind.bridge.history_tokens = None
    return mind, kwargs, provenance


_MISSING = object()


def loop_stop_problem(arms) -> str | None:
    """Why the arms asked for cannot run yet, checked on a bridge built with no model (no torch),
    before anything loads: product-v2 without the loop stop is not product-v2."""
    if not any(ARM_SPECS[a].loop_stop for a in arms):
        return None
    from jepa.mind.bridge import TextBridge

    if hasattr(TextBridge(generate_fn=lambda messages: ""), LOOP_STOP_ATTR):
        return None
    return (f"TODO(A39 v2): TextBridge has no {LOOP_STOP_ATTR!r} attribute, so the loop stop that product-v2, "
            f"product-v2-think and the mutant are pre-registered with cannot be switched on. Land A39 v2's loop "
            f"stop (or point LOOP_STOP_ATTR in scripts/bench_product.py at its name) and run again; base and "
            f"product-today need nothing.")


@contextlib.contextmanager
def chat_route(bridge, enter):
    """Hold ``enter()`` (a context manager) around every chat-route call of the bridge and nothing
    else: `chat_many` is wrapped on this instance for the length of the block, so the ask route's
    phrasing and every other generation run exactly as they were."""
    previous = vars(bridge).get("chat_many", _MISSING)
    inner = bridge.chat_many

    def wrapped(*args, **kwargs):
        with enter():
            return inner(*args, **kwargs)

    bridge.chat_many = wrapped
    try:
        yield
    finally:
        if previous is _MISSING:
            del bridge.chat_many
        else:
            bridge.chat_many = previous


@contextlib.contextmanager
def thinking_template():
    """Qwen3's thinking on wherever the bridge renders a chat template, for the length of the block.

    The bridge passes ``enable_thinking=False`` always (`bridge.template_kwargs`, 2026-09-22) and has
    no setting for it, so the arm overrides that one function in the module's namespace -- where
    `_generate_hf` and `_stream_hf` look it up at each call -- and puts it back after. Held only
    inside chat-route calls (`chat_route`)."""
    import jepa.mind.bridge as B

    original = B.template_kwargs

    def thinking(tools):
        return {**original(tools), "enable_thinking": True}

    B.template_kwargs = thinking
    try:
        yield
    finally:
        B.template_kwargs = original


@contextlib.contextmanager
def context_swapped(bridge, factory):
    """The bridge's generation context (`TextBridge._context`: the reader's `adapters_off` on a self
    bridge) replaced by ``factory`` for the length of the block."""
    previous = bridge._context
    bridge._context = factory
    try:
        yield
    finally:
        bridge._context = previous


def read_adapter_factory(model):
    """A context factory that switches the reader's ``read`` adapter on -- A38 step 1's adapted arm
    (`bench_general.arm_context`) -- and puts back whichever adapter was active."""

    @contextlib.contextmanager
    def read_adapter():
        from jepa.mind.reader import set_adapter

        previous = set_adapter(model.lm, "read")
        try:
            yield model.lm
        finally:
            set_adapter(model.lm, previous)

    return read_adapter


BRIDGE_FIELDS = ("chat_max_new_tokens", "history_tokens", "max_seconds", "plain_when_empty", "think", "think_budget")


@contextlib.contextmanager
def arm_settings(mind, spec: ArmSpec, *, adapters_factory=None):
    """One product arm's settings on the shipped bridge and `Mind`, for the length of the block, and
    both exactly as they were after. ``adapters_factory`` is the mutant's context (the reader's read
    adapter by default; a test passes a stand-in).

    ``whole_turn`` is set on the one loaded `Mind` rather than given to a second ``Mind.load``: the
    constructor's only work with it is that assignment (and the bridge check, which the shipped
    assistant always passes), so every arm still answers from the same weights."""
    bridge = mind.bridge
    saved = {name: getattr(bridge, name) for name in BRIDGE_FIELDS}
    loop_saved = getattr(bridge, LOOP_STOP_ATTR, _MISSING)
    whole_saved = getattr(mind, "whole_turn", False)
    rule_saved = getattr(mind, "whole_turn_rule", WHOLE_TURN_V1)
    nosys_saved = getattr(mind, "no_system_on_tasks", False)
    if spec.loop_stop and loop_saved is _MISSING:
        raise SystemExit(loop_stop_problem([spec.name]) or f"no {LOOP_STOP_ATTR!r} on this bridge")
    try:
        bridge.chat_max_new_tokens = spec.chat_max_new_tokens
        bridge.history_tokens = spec.history_tokens
        bridge.max_seconds = SHIPPED_MAX_SECONDS
        bridge.plain_when_empty = bool(spec.plain_when_empty)
        # Row A38 step 6: the product's own thinking flag and its budget, both off on every other arm.
        bridge.think = spec.think_budget is not None
        bridge.think_budget = spec.think_budget
        mind.whole_turn = bool(spec.whole_turn)
        # Row A41 v2 (v3, v1.1, v1.2): which rule reads, set as well as the switch, so no arm keeps the last one's.
        mind.whole_turn_rule = (spec.whole_turn if spec.whole_turn in (WHOLE_TURN_V2, WHOLE_TURN_V3, WHOLE_TURN_V11,
                                                                       WHOLE_TURN_V12)
                                else WHOLE_TURN_V1)
        # Row A38 step 8, off on every other arm, so none keeps the last one's; row A38 step 9's "impersonal" and step
        # 9c's "impersonal-wide" as themselves.
        mind.no_system_on_tasks = (spec.no_system_on_tasks if spec.no_system_on_tasks in NO_SYSTEM_SETTINGS
                                   else bool(spec.no_system_on_tasks))
        if loop_saved is not _MISSING:
            # Off as well as on, so an arm without the stop (product-today, product-v2-think) never
            # runs with one a bridge arrived with.
            setattr(bridge, LOOP_STOP_ATTR, LOOP_STOP_ON if spec.loop_stop else False)
        with contextlib.ExitStack() as stack:
            if spec.thinking:
                stack.enter_context(chat_route(bridge, thinking_template))
            if spec.adapters_in_chat:
                factory = adapters_factory or read_adapter_factory(mind.reader.model)
                stack.enter_context(chat_route(bridge, lambda: context_swapped(bridge, factory)))
            yield
    finally:
        for name, value in saved.items():
            setattr(bridge, name, value)
        if loop_saved is not _MISSING:
            setattr(bridge, LOOP_STOP_ATTR, loop_saved)
        mind.whole_turn = whole_saved
        mind.whole_turn_rule = rule_saved
        mind.no_system_on_tasks = nosys_saved


def effective_settings(mind, spec: ArmSpec) -> dict:
    """What the bridge and the `Mind` actually hold inside the arm, read back rather than assumed. Row A38
    step 8's setting only on the arm that sets it, so every other arm's reading is what it was; step 9's
    "impersonal" is read back as itself."""
    with arm_settings(mind, spec, adapters_factory=contextlib.nullcontext):
        bridge = mind.bridge
        held = getattr(mind, "no_system_on_tasks", False)
        return {**{name: getattr(bridge, name) for name in BRIDGE_FIELDS},
                LOOP_STOP_ATTR: getattr(bridge, LOOP_STOP_ATTR, None),
                "chat_route_wrapped": "chat_many" in vars(bridge),
                "whole_turn": whole_turn_setting(mind),
                **({"no_system_on_tasks": held if held in NO_SYSTEM_SETTINGS else bool(held)}
                   if spec.no_system_on_tasks else {})}


def loop_stop_per_arm(arm_settings: dict) -> dict:
    """Whether each arm ran with the loop stop, as read back inside the arm (``effective``), the
    spec's word where an arm has no reading; None for base, which generates outside the bridge. A
    field of its own because the arms differ by it since the 2026-10-01 amendment (thinking off)."""
    out = {}
    for arm, settings in arm_settings.items():
        spec = settings.get("spec") or {}
        if not spec.get("product", True):
            out[arm] = None
            continue
        value = (settings.get("effective") or {}).get(LOOP_STOP_ATTR, spec.get("loop_stop"))
        out[arm] = None if value is None else bool(value)
    return out


def bridge_counters(bridge) -> dict:
    """Every counter the bridge keeps (``n_*``), so a counter a later change adds -- a loop stop's,
    say -- is recorded per question without an edit here."""
    if bridge is None:
        return {}
    return {k: int(v) for k, v in vars(bridge).items()
            if k.startswith("n_") and isinstance(v, int) and not isinstance(v, bool)}


@contextlib.contextmanager
def chat_answers(bridge, into: list):
    """Every reply the bridge's chat route returns in the block (a `bridge.BridgeAnswer`, whose
    ``raw_text`` is what the model wrote), appended to ``into``. `chat_many` is wrapped on this
    instance, as `chat_route` wraps it, and its call and its result are untouched."""
    previous = vars(bridge).get("chat_many", _MISSING)
    inner = bridge.chat_many

    def wrapped(*args, **kwargs):
        got = inner(*args, **kwargs)
        into.extend(got)
        return got

    bridge.chat_many = wrapped
    try:
        yield
    finally:
        if previous is _MISSING:
            del bridge.chat_many
        else:
            bridge.chat_many = previous


def written_reply(reply: str, answers, chats) -> str:
    """A streamed turn's reply in A38 step 4's form: each chat reply as the model wrote it, think block
    kept, and a cut marked as a streamed reply marks one.

    Step 4's think arm turned thinking on in the template alone (`thinking_template`), so its bridge
    split nothing off and its records hold this form; the product's flag (`TextBridge.think`) returns
    the answer alone. It is built for a turn every answer of which the chat route gave, joined as
    `Mind.turn_detail` joins them. Any other turn is a route failure, scored 0 whatever it said, and
    its reply is returned as the user saw it."""
    from jepa.mind.bridge import CUT_LOOP, CUT_MARK, CUT_TIME, CUT_TOKENS

    if not chats or len(chats) != len(answers) or any(getattr(a, "route", None) != "chat" for a in answers):
        return reply
    return " ".join(f"{c.raw_text} {CUT_MARK}".strip() if c.cut in (CUT_TOKENS, CUT_TIME, CUT_LOOP) else c.raw_text
                    for c in chats)


def product_turn(mind, prompt: str, *, stream: bool, as_written: bool = False) -> dict:
    """One question as a new user's first turn: a fresh memory, no history, the assistant's three
    routes, and -- on the arms that stream -- a sink, which is how the product takes the clock off a
    chat turn.

    ``as_written`` (row A38 step 6's arm, which thinks through the product's own flag): ``reply`` is
    the turn as the model wrote it (`written_reply`), the form step 4's records hold and the form its
    carry-over check compares, and ``answer`` is what the user was shown."""
    mind.reset_memory()
    before = bridge_counters(mind.bridge)
    pieces: list[str] = []
    chats: list = []
    t0 = time.perf_counter()
    with chat_answers(mind.bridge, chats) if as_written else contextlib.nullcontext():
        reply, answers, routes = mind.turn_detail(prompt, history=[], assistant=True,
                                                  **({"stream": pieces.append} if stream else {}))
    seconds = time.perf_counter() - t0
    after = bridge_counters(mind.bridge)
    delta = {k: v - before.get(k, 0) for k, v in after.items() if v != before.get(k, 0)}
    out = {"reply": str(reply), "routes": [str(r) for r in routes], "seconds": seconds, "bridge": delta}
    if as_written:
        out.update(reply=written_reply(str(reply), answers, chats), answer=str(reply))
    return out


def base_chat_text(tok, prompt: str, *, thinking: bool = False, system: str | None = None) -> str:
    """One user turn through the model's own template, no system message; thinking off, except for
    row A38's reference arm (``thinking``), whose one change of prompt it is. ``system`` is row A38
    step 8's causal control alone (`scripts/a38_step8_control.py`): that text as a system message in
    front of the turn; None, the default, renders exactly what it always did."""
    messages = [{"role": "user", "content": prompt}]
    if system is not None:
        messages.insert(0, {"role": "system", "content": system})
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=bool(thinking))


ANSWER_STOP_EVERY = 8


def answer_stop_criteria(tok, width: int, ends: set[int], entries: Sequence[str | None], *, thinking: bool,
                         every: int = ANSWER_STOP_EVERY):
    """``(criterion, StoppingCriteriaList)``: jepa-r4's answer stop (`scripts/answer_anatomy.py`,
    `docs/log/answer-anatomy.json`, 2026-11-05), read live. On the hard 68 at the 512 budget the answer
    after the think block is ~860 tokens, of which the code block the scorer extracts is 76% and the
    rest is the script's ``if __name__ == "__main__":`` demo and the prose after the fence, which
    `without_main` and `extract_code` drop anyway. So every ``every`` steps each unfinished row's new
    tokens are decoded and read exactly as the anatomy's replay reads them (`answer_anatomy.live_answer`:
    a THINKING row has no answer before its close, since the template opens the block in the prompt and
    the new tokens carry no open tag, so until ``</think>`` the thinking would read as the answer and a
    draft in it fired the first build mid-thought, jepa-r4's catch of 2026-11-05; after the close, the
    text the scorer reads), and the row ends where `answer_anatomy.both_stop` says: the first main-guard
    line after the entry point's def in the first python block that defines it, else that block's
    closing fence. The scorer drops what the stop drops (61 of the 68 fired in the anatomy, the extracted
    code identical on all 61), and a stop changes no token before it, so pass@1 is each row's own; only
    the seconds move. ``entries[r]`` None leaves row ``r`` alone. ``criterion.fired`` maps a row to the
    step it stopped at. Default off everywhere; a row that uses it says so."""
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList

    import answer_anatomy as AA  # here, not at the top: it imports this module for the extractor

    class AnswerStop(StoppingCriteria):
        def __init__(self) -> None:
            self.fired: dict[int, int] = {}
            self.flags = None
            self.step = 0

        def __call__(self, input_ids, scores, **kwargs):
            if self.flags is None:
                self.flags = torch.zeros(int(input_ids.shape[0]), dtype=torch.bool, device=input_ids.device)
            self.step += 1
            if self.step % every:
                return self.flags
            for r, row in enumerate(input_ids[:, width:].tolist()):
                if r in self.fired or entries[r] is None or any(t in ends for t in row):
                    continue
                answer = AA.live_answer(tok.decode(row, skip_special_tokens=True), thinking)
                if answer and AA.both_stop(answer, entries[r]) is not None:
                    self.fired[r] = self.step
                    self.flags[r] = True
            return self.flags

    criterion = AnswerStop()
    return criterion, StoppingCriteriaList([criterion])


def reply_cut(row: Sequence[int], ends: set[int], limit: int, stopped: bool = False) -> bool:
    """``cut`` as a reply records it: `cut_reason` is not a stop. Except a row the answer stop ended: ``generate``
    pads only the rows that end before the batch does, so a row the stop ends last carries no end id and `cut_reason`
    reads it as 'time', cut, although it ended on purpose; at batch 1, the live setting, that is every stopped row
    (jepa-r4's MUST before any run with the flag on, 2026-11-09). A stopped row is not cut."""
    from jepa.mind.bridge import CUT_STOP, cut_reason

    return False if stopped else cut_reason(row, ends, limit) != CUT_STOP


def base_generate(model, prompts: list[str], *, max_new_tokens: int, answer_stop: Sequence[str | None] | None = None) -> list[dict]:
    """The base arm over a batch: the reader's weights with every adapter off, greedy, left-padded,
    stopped where the bridge stops (`bridge.stop_ids`). ``answer_stop``, a task entry point per prompt,
    adds `answer_stop_criteria`'s early end and an ``answer_stopped`` field; None is the call as it was."""
    import torch

    from jepa.mind.bridge import CUT_STOP, cut_reason, stop_ids

    tok, lm = model.tok, model.lm
    stops = stop_ids(tok)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    was = tok.padding_side
    tok.padding_side = "left"
    try:
        enc = tok([base_chat_text(tok, p) for p in prompts], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(model.device)
        width = enc["input_ids"].shape[1]
        ends = set(stops) | {pad}
        stopper, extra = None, {}
        if answer_stop is not None:
            if len(answer_stop) != len(prompts):
                raise ValueError(f"{len(answer_stop)} entry points for {len(prompts)} prompts")
            stopper, criteria = answer_stop_criteria(tok, width, ends, answer_stop, thinking=False)
            extra = {"stopping_criteria": criteria}
        t0 = time.perf_counter()
        with torch.inference_mode(), model.adapters_off():
            got = lm.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, eos_token_id=stops,
                              pad_token_id=pad, **extra)
        seconds = (time.perf_counter() - t0) / max(1, len(prompts))
    finally:
        tok.padding_side = was
    out = []
    for r, row in enumerate(got[:, width:].tolist()):
        stopped = stopper is not None and r in stopper.fired
        out.append({"reply": tok.decode(row, skip_special_tokens=True).strip(),
                    "new_tokens": sum(1 for t in row if t not in ends),
                    "cut": reply_cut(row, ends, max_new_tokens, stopped), "seconds": seconds,
                    **({"answer_stopped": stopped} if stopper is not None else {})})
    return out


def think_length(row, open_id: int, close_id: int, ends) -> int | None:
    """How long one generated row's think block was, in tokens as generated: through its first
    ``</think>`` (the early-stop text included when the budget closed it), or every token the row
    wrote when the block never closed. None when the row opened no block."""
    row = [int(t) for t in row]
    if open_id not in row:
        return None
    if close_id in row:
        return row.index(close_id) + 1
    return sum(1 for t in row if t not in ends)


def base_think_generate(model, prompts: list[str], *, budget: int = THINK_BUDGET_TOKENS,
                        answer_tokens: int = BASE_MAX_NEW_TOKENS, system: str | None = None,
                        cache: str | None = None, decoding: dict | None = None, seed: int | None = None,
                        prefixes: list[str] | None = None, repeat_stop: dict | None = None,
                        answer_stop: Sequence[str | None] | None = None) -> list[dict]:
    """Row A38's reference arm over a batch: `base_generate` with thinking on and the product's budget.
    ``repeat_stop`` (2026-11-04, the repeat-stop attempt) is `repeat_detector`'s settings (`REPEAT_STOP`):
    the budget's processor then also closes a block whose last tokens have fallen into a repetition loop,
    at the step the detector fires, and each result says so (``repeat_stopped``). None reads nothing
    before the budget, the call as it was.
    ``prefixes`` (2026-11-04, the LoCo pilot's continuation sampler) is one text a prompt, appended to the
    rendered prompt so the model continues it: for a template that opens the think block in the prompt
    (MiniCPM5) the prefix is the model's own thought so far, and ``budget`` is what remains of the block's
    allowance. None appends nothing. The reply holds the generated tokens alone, never the prefix.
    ``system`` (row A38 step 8's causal control, None by default) puts that text in front of every
    prompt as a system message (`base_chat_text`) and changes nothing else. ``cache`` (row A51, None by
    default) is ``"static"`` for a static cache, which transformers compiles the decoding step over on CUDA;
    None is the dynamic cache every run before it used, and leaves the call as it was. ``decoding``
    (2026-11-04, the sampled thinking row after jepa-r4's loop scan) is `think_decoding`'s dict, laid over
    the greedy kwargs so the call samples at a model card's temperature, top-p and repetition penalty;
    ``seed`` seeds torch right before that call. Both None is greedy, the call as it was, and such a
    result carries no ``decoding`` field. The budget's processor leaves one finite logit on a forced step
    and transformers applies the sampling warpers after the custom processors, so a forced close is a
    one-token draw that sampling cannot escape (pinned with a tiny model in the budget's test).

    The same weights with every adapter off, the same left-padded greedy batch, the same stop ids and
    decoding, and two changes: the template is rendered with ``enable_thinking=True``, and generation
    runs under the bridge's own thinking budget. `TextBridge._think_budget_setup` is called with this
    arm's budget and answer allowance in place of a bridge's, so the processor
    (`bridge._think_budget_processor`), the early-stop ids (`bridge.think_budget_ids`) and the call's
    limit -- the budget, the early-stop text and the answer's allowance together -- are the product's
    and not a copy of them. A block still open after ``budget`` new tokens is closed in the same
    generation and then answered; a block that closes in time, or a row that never opens one, is
    decoded as it would be with no budget.

    In a batch each row is closed at its own count: the batch is padded on the left, so every row's
    new tokens start at the same column and the processor's step is each row's own number of new
    tokens; a row that has ended is never forced. Each result adds ``think_forced`` and
    ``think_tokens`` (`think_length`) to `base_generate`'s fields; ``cut`` is the row running out of
    the call's limit, which for a closed block is the answer running out of its allowance."""
    import torch

    from jepa.mind.bridge import CUT_STOP, TextBridge, cut_reason, generate_kwargs, stop_ids, think_budget_ids

    tok, lm = model.tok, model.lm
    stops = stop_ids(tok)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ends = set(stops) | {pad}
    open_id, close_id, _early = think_budget_ids(tok)
    was = tok.padding_side
    tok.padding_side = "left"
    try:
        if prefixes is not None and len(prefixes) != len(prompts):
            raise ValueError(f"{len(prefixes)} prefixes for {len(prompts)} prompts")
        texts = [base_chat_text(tok, p, thinking=True, system=system) + (prefixes[i] if prefixes else "")
                 for i, p in enumerate(prompts)]
        opened = [prompt_opens_block(t) for t in texts]       # a prefilling template (Qwen3.5, MiniCPM5, Granite 4.2)
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {name: value.to(model.device) for name, value in enc.items()}
        width = enc["input_ids"].shape[1]
        arm = SimpleNamespace(_think_budget_now=int(budget), max_new_tokens=int(answer_tokens))
        detector = (lambda row, _p=dict(repeat_stop): repeat_detector(row, **_p)) if repeat_stop is not None else None
        processor, budget_kw, limit = TextBridge._think_budget_setup(arm, tok, width, ends,
                                                                     prompt_opened=opened if any(opened) else None,
                                                                     repeat_stop=detector)
        t0 = time.perf_counter()
        if cache not in (None, "static"):
            raise ValueError(f"cache is None or 'static', got {cache!r}")
        extra = {} if cache is None else {"cache_implementation": cache}
        stopper = None
        if answer_stop is not None:                                   # the answer stop, after the block: default off
            if len(answer_stop) != len(prompts):
                raise ValueError(f"{len(answer_stop)} entry points for {len(prompts)} prompts")
            stopper, criteria = answer_stop_criteria(tok, width, ends, answer_stop, thinking=True)
            extra["stopping_criteria"] = criteria
        gen = {**generate_kwargs(limit), **(decoding or {})}          # None: greedy, the call as it was
        if seed is not None:
            torch.manual_seed(int(seed))
        with torch.inference_mode(), model.adapters_off():
            got = lm.generate(**enc, **gen, eos_token_id=stops, pad_token_id=pad, **budget_kw, **extra)
        seconds = (time.perf_counter() - t0) / max(1, len(prompts))
    finally:
        tok.padding_side = was
    out = []
    live = bool(os.environ.get("JEPA_LIVE_REPLIES"))  # set in a job's env to stream a sample of each reply to the log
    for r, row in enumerate(got[:, width:].tolist()):
        reply = tok.decode(row, skip_special_tokens=True).strip()
        if live:
            print(f"[reply {r}] {reply[:160]!r}", flush=True)
        stopped = stopper is not None and r in stopper.fired
        out.append({"reply": reply,
                    "new_tokens": sum(1 for t in row if t not in ends),
                    "cut": reply_cut(row, ends, limit, stopped), "seconds": seconds,
                    "think_forced": r in processor.forced,
                    "think_tokens": (opened_think_length(row, close_id, ends) if opened[r]
                                     else think_length(row, open_id, close_id, ends)),
                    **({"decoding": dict(decoding), "seed": seed} if decoding else {}),
                    **({"repeat_stopped": r in processor.repeat_stopped, "repeat_stop": dict(repeat_stop)}
                       if repeat_stop is not None else {}),
                    **({"answer_stopped": stopped} if stopper is not None else {})})
    return out


REPEAT_STOP = {"n": 8, "tail": 300, "dup": 0.5, "min_cycles": 3, "max_unit": 60, "min_span": 15, "min_tokens": 128}


def repeat_detector(ids: list[int], *, n: int = 8, tail: int = 300, dup: float = 0.5, min_cycles: int = 3,
                    max_unit: int = 60, min_span: int = 15, min_tokens: int = 128) -> bool:
    """Whether a block's generated ids have fallen into a repetition loop: the thinking-loop scan's two rules
    (`scripts/thinking_loops.py`, jepa-r4, 2026-11-04) on TOKENS instead of words, read live. Either the last
    tokens are at least ``min_cycles`` identical repeats of one unit of at most ``max_unit`` tokens spanning at
    least ``min_span`` (an exact cycle), or at least ``dup`` of the last ``tail`` tokens' n-grams already occurred
    inside that tail (a paraphrased loop). Nothing is read before ``min_tokens`` tokens, so a short block cannot be
    called a loop on a few repeats. Pure and cheap enough to run every few decode steps."""
    if len(ids) < min_tokens:
        return False
    w = list(ids[-tail:])
    for u in range(1, max_unit + 1):
        if u * min_cycles < min_span or len(w) < min_cycles * u:
            continue
        last = w[-u:]
        if all(w[len(w) - (k + 1) * u:len(w) - k * u] == last for k in range(1, min_cycles)):
            return True
    grams = [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]
    if not grams:
        return False
    seen: set = set()
    repeats = 0
    for g in grams:
        if g in seen:
            repeats += 1
        seen.add(g)
    return repeats / len(grams) >= dup


def think_decoding(temperature: float | None = None, top_p: float | None = None,
                   repetition_penalty: float | None = None) -> dict | None:
    """`base_think_generate`'s ``decoding`` for a sampled thinking row: transformers' sampling kwargs from the knobs a
    model card recommends (MiniCPM5's: 1.0, 0.95, 1.05); None when no knob is set, so a row that names none stays
    greedy. Pure, so the plumbing is pinned without a model. A knob that is set must be one a sampler can take:
    temperature above 0, top-p in (0, 1], a repetition penalty of at least 1 (1 is none). transformers applies the
    penalty to every id in the batch's ``input_ids``, the prompt and its left padding included: stated, not changed."""
    if temperature is None and top_p is None and repetition_penalty is None:
        return None
    out: dict = {"do_sample": True}
    if temperature is not None:
        if not float(temperature) > 0.0:
            raise ValueError(f"temperature must be above 0, got {temperature}")
        out["temperature"] = float(temperature)
    if top_p is not None:
        if not 0.0 < float(top_p) <= 1.0:
            raise ValueError(f"top_p must be in (0, 1], got {top_p}")
        out["top_p"] = float(top_p)
    if repetition_penalty is not None:
        if not float(repetition_penalty) >= 1.0:
            raise ValueError(f"repetition_penalty must be at least 1, got {repetition_penalty}")
        out["repetition_penalty"] = float(repetition_penalty)
    return out


def prompt_opens_block(rendered: str) -> bool:
    """Whether a rendered prompt ends inside a think block: the template wrote ``<think>`` after the last
    ``</think>`` (Qwen3.5, MiniCPM5 and Granite 4.2 prefill one when thinking is on; Qwen3 writes none
    and the model opens its own). Such a reply holds generated tokens only, so neither the budget nor a
    reader of the reply ever sees an open tag."""
    import jepa.mind.bridge as B

    return rendered.rfind(B.THINK_OPEN) > rendered.rfind(B.THINK_CLOSE)


def opened_think_length(row, close_id: int, ends) -> int:
    """`think_length` for a block the PROMPT opened: through its first close, or every token the row
    wrote when it never closed."""
    row = [int(t) for t in row]
    if close_id in row:
        return row.index(close_id) + 1
    return sum(1 for t in row if t not in ends)


def ref_think_liveness(model) -> dict:
    """The reference arm's control, before any question: thinking is on and the budget acts.

    The probe must render differently with thinking on than the base arm renders it, and without the
    empty block a Qwen3 template writes when thinking is off; and generated through
    `base_think_generate` at a budget of `REF_LIVENESS_BUDGET` tokens, it must come back with its block
    closed by the budget. A flag or a budget silently ignored would make the arm base, or unbudgeted
    thinking, under this arm's name, so the run stops instead."""
    tok = model.tok
    off = base_chat_text(tok, REF_LIVENESS_PROBE)
    on = base_chat_text(tok, REF_LIVENESS_PROBE, thinking=True)
    if on == off or f"{THINK_OPEN}\n\n{THINK_CLOSE}" in on:
        raise SystemExit("the reference arm's prompt " + ("renders as the base arm's" if on == off else
                                                          "holds the empty think block") +
                         " with enable_thinking=True: it would not think, and its run would be base under another name")
    got = base_think_generate(model, [REF_LIVENESS_PROBE], budget=REF_LIVENESS_BUDGET,
                              answer_tokens=REF_LIVENESS_ANSWER)[0]
    if not got["think_forced"] or THINK_CLOSE not in got["reply"]:
        raise SystemExit(f"the thinking budget closed no block at {REF_LIVENESS_BUDGET} tokens on {REF_LIVENESS_PROBE!r} "
                         f"(reply {got['reply'][:120]!r}): the reference arm would think without the product's budget")
    return {"prompt_differs": True, "empty_block_when_on": False, "off_tail": off[-60:], "on_tail": on[-60:],
            "probe": REF_LIVENESS_PROBE, "budget": REF_LIVENESS_BUDGET, "forced": True,
            "think_tokens": got["think_tokens"], "reply_head": got["reply"][:200]}


def chat_adapter_liveness(mind) -> dict:
    """The mutant's control: the bridge's own generation context must give different logits with the
    read adapter swapped in. If it does not, the swap is not reaching the model and the mutant would
    be product-v2 under another name."""
    import torch

    model, bridge = mind.reader.model, mind.bridge
    ids = model.tok(BG.LIVENESS_PROBE, return_tensors="pt").to(model.device)
    body, head = BG.body_and_head(model.lm)

    def last_logits():
        with torch.inference_mode(), bridge._context():
            return head(body(**ids).last_hidden_state[:, -1]).float()

    plain = last_logits()
    with context_swapped(bridge, read_adapter_factory(model)):
        forced = last_logits()
    delta = float((plain - forced).abs().max())
    if not delta > 0.0:
        raise SystemExit("the mutant's swap changed no logit through the bridge's context: the chat route would "
                         "run with the adapters off either way, and the mutant check could not fail for the "
                         "reason it exists")
    return {"probe": BG.LIVENESS_PROBE, "max_abs_logit_delta": delta, "differs": True}


def thinking_liveness(tok) -> dict:
    """The thinking arm's control: the bridge's chat template must render differently under the
    override, or the arm is product-v2 under another name."""
    import jepa.mind.bridge as B

    messages = [{"role": "user", "content": "What is 2 + 2?"}]

    def render():
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                       **B.template_kwargs(None))

    off = render()
    with thinking_template():
        on = render()
    if on == off:
        raise SystemExit("enable_thinking=True renders the same prompt as False for this tokenizer: the thinking "
                         "arm would be product-v2 under another name")
    return {"differs": True, "off_tail": off[-60:], "on_tail": on[-60:]}


# --------------------------------------------------------------------------------------
# Running
# --------------------------------------------------------------------------------------

MAX_CONSECUTIVE_ERRORS = 5


def _free_cuda() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001  cleaning up after a failure must not become the failure
        pass


def run_arm_task(state: dict, task: str, items: list[Item], spec: ArmSpec, *, mind, base_fn, base_batch: int,
                 exec_timeout: float, records, save, save_every: int, log, check=None) -> None:
    """One arm over one task's items, skipping any already in ``state`` (``--resume``).

    ``check(item, record)``, when given (row A38 step 7's `step7_assertion`), reads every record before it
    is kept. A reason back stops the run: the record goes to the records file with the reason under
    ``refused`` and stays out of the JSON, so a resume asks the question again and stops again."""
    cell = state["results"].setdefault(spec.name, {}).setdefault(
        task, {"per_question": [], "seconds": 0.0, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    have = {q["id"] for q in cell["per_question"]}
    pending = [it for it in items if it.id not in have]
    label = f"[{spec.name}/{task}]"
    if not pending:
        log(f"{label} all {len(items)} already done")
        return
    log(f"{label} {len(pending)} of {len(items)} to do")
    t0 = time.time()
    count = {"done": 0, "errors_in_a_row": 0}

    def record(item: Item, out: dict) -> None:
        scored = score_reply(item, out.get("reply", ""), exec_timeout=exec_timeout)
        rec = make_record(item, spec, out, scored)
        why = check(item, rec) if check is not None else None
        if why:
            if records is not None:
                records.write(json.dumps({**rec, "refused": why}, default=str) + "\n")
                records.flush()
            state["stopped"] = f"{label} {item.id}: {why}"
            save()
            raise SystemExit(state["stopped"])
        cell["per_question"].append(compact(rec))
        cell["seconds"] = round(float(cell.get("seconds") or 0.0) + float(rec["seconds"]), 3)
        if records is not None:
            records.write(json.dumps(rec, default=str) + "\n")
            records.flush()
        count["done"] += 1
        count["errors_in_a_row"] = count["errors_in_a_row"] + 1 if out.get("error") else 0
        if count["errors_in_a_row"] >= MAX_CONSECUTIVE_ERRORS:
            save()
            raise SystemExit(f"{label} {MAX_CONSECUTIVE_ERRORS} questions in a row failed with an error; the last: "
                             f"{out.get('error')}")
        n_done = len(have) + count["done"]
        if count["done"] % save_every == 0 or n_done == len(items):
            save()
            rows = cell["per_question"]
            rate = (time.time() - t0) / count["done"]
            fails = sum(1 for r in rows if not r.get("route_ok", True))
            log(f"{label} {n_done}/{len(items)}, {rate:.1f} s/question, ETA {rate * (len(items) - n_done) / 60:.1f} "
                f"min, correct {np.mean([r['correct'] for r in rows]):.3f}, as answered "
                f"{np.mean([r['reply_correct'] for r in rows]):.3f}"
                + (f", route failures {fails}" if spec.product else "")
                + (f", forced {sum(1 for r in rows if r.get('think_forced'))}, answers cut "
                   f"{sum(1 for r in rows if r.get('cut'))}" if spec.think_budget else "")
                + (f", asked plainly {sum(1 for r in rows if r.get('plain'))}" if spec.plain_when_empty else "")
                + (f", asked with no system message {sum(1 for r in rows if r.get('no_system'))}"
                   if spec.no_system_on_tasks else ""))

    if not spec.product:
        # One generator for base, or one per arm by name (row A38's reference arm generates its own way).
        generate = base_fn[spec.name] if isinstance(base_fn, dict) else base_fn
        order = sorted(pending, key=lambda it: len(it.prompt))
        for s in range(0, len(order), max(1, base_batch)):
            chunk = order[s:s + max(1, base_batch)]
            try:
                outs = generate([it.prompt for it in chunk])
            except Exception:  # noqa: BLE001  a batch that fails (out of memory) is retried one at a time
                _free_cuda()
                outs = []
                for it in chunk:
                    try:
                        outs.extend(generate([it.prompt]))
                    except Exception as exc:  # noqa: BLE001
                        _free_cuda()
                        outs.append({"reply": "", "seconds": 0.0, "error": f"{type(exc).__name__}: {exc}"})
            for it, out in zip(chunk, outs):
                record(it, out)
    else:
        with arm_settings(mind, spec):
            for it in pending:
                try:
                    out = product_turn(mind, it.prompt, stream=spec.stream, as_written=spec.think_budget is not None)
                except Exception as exc:  # noqa: BLE001  recorded and scored 0; five in a row stop the run
                    _free_cuda()
                    out = {"reply": "", "routes": [], "seconds": 0.0, "bridge": {},
                           "error": f"{type(exc).__name__}: {exc}"}
                record(it, out)
    cell["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    save()


def run_all(state: dict, items: dict[str, list[Item]], arms, specs=None, checks=None, **kw) -> None:
    """Tasks outer and arms inner, so each task's paired comparisons exist as soon as it is done.
    ``specs`` are `arm_specs`' (`ARM_SPECS` by default); ``checks`` maps an arm to the check its
    records must pass (`run_arm_task`'s ``check``; row A38 step 7's alone so far)."""
    specs = ARM_SPECS if specs is None else specs
    for task in [t for t in TASKS if t in items]:
        for arm in arms:
            run_arm_task(state, task, items[task], specs[arm], check=(checks or {}).get(arm), **kw)


def resume_problems(old: dict, new: dict) -> list[str]:
    """Why an existing artefact cannot be continued by this run; empty when it can."""
    bad = []
    if old.get("scorer_sha256") != new.get("scorer_sha256"):
        bad.append("the scorer (prompts, extractors or sandbox) changed since the artefact was written")
    # The second GSM8K extractor: only between two runs that both had it, so a run from before it
    # (step 2's) still resumes, its old rows simply without the reported field.
    if old.get("scorer_alt_sha256") and new.get("scorer_alt_sha256") and \
            old["scorer_alt_sha256"] != new["scorer_alt_sha256"]:
        bad.append("the second GSM8K extractor changed since the artefact was written")
    if (old.get("config") or {}).get("checkpoint_sha256") != (new.get("config") or {}).get("checkpoint_sha256"):
        bad.append("the checkpoint differs")
    for task, meta in (new.get("items") or {}).items():
        was = (old.get("items") or {}).get(task)
        if was and (was.get("ids_sha256"), was.get("prompts_sha256")) != (meta["ids_sha256"], meta["prompts_sha256"]):
            bad.append(f"{task}: the items or their prompts changed")
    for arm, settings in (new.get("arm_settings") or {}).items():
        was = (old.get("arm_settings") or {}).get(arm)
        if was and {**SPEC_ADDED, **(was.get("spec") or {})} != {**SPEC_ADDED, **(settings.get("spec") or {})}:
            bad.append(f"{arm}: the arm's settings changed")
    return bad


def merge_for_resume(old: dict, new: dict) -> dict:
    """The new run's header over the old run's results: tasks and arms the old run had and this one
    does not ask for are kept, so a second step can add arms to one artefact."""
    out = dict(new)
    out["results"] = old.get("results") or {}
    out["items"] = {**(old.get("items") or {}), **(new.get("items") or {})}
    out["arms_what"] = {**(old.get("arms_what") or {}), **(new.get("arms_what") or {})}
    out["arm_settings"] = {**(old.get("arm_settings") or {}), **(new.get("arm_settings") or {})}
    out["controls"] = {**(old.get("controls") or {}), **(new.get("controls") or {})}
    out["resumed_from"] = (old.get("resumed_from") or []) + [old.get("started_utc")]
    return out


# --------------------------------------------------------------------------------------
# Artefacts
# --------------------------------------------------------------------------------------

def _fmt(cell, digits: int = 3) -> str:
    if not cell or cell.get("value") is None:
        return "-"
    return f"{cell['value']:.{digits}f} [{cell['lo']:.{digits}f}, {cell['hi']:.{digits}f}]"


def render_markdown(report: dict) -> str:
    summary = report.get("summary") or {}
    tasks = summary.get("tasks") or {}
    step3 = report.get("row") == STEP3_ROW
    reference = bool(report.get("reported_only"))
    step7 = report.get("row") == STEP7_ROW
    step8 = report.get("row") == STEP8_ROW
    # The arms some task ran, in the fixed order: a column of dashes says nothing.
    arms = [a for a in ALL_ARMS if any(a in (cell.get("arms") or {}) for cell in tasks.values())] or list(ARMS)
    title = ("A38 step 3 — why the chat route loses on GSM8K" if step3
             else "A38 reference — plain Qwen3 thinking with step 6's budget (reported only)" if reference
             else "A38 step 7 — the plain chat prompt on the thinking line (the run; its bars are step7-pair's)"
             if step7 else "A38 step 8 — no system message on a task turn that recalls nothing (the run; its bars are "
                           "step8-pair's)"
             if step8 else "A38 step 2 — standard benchmarks through the product")
    lines = [f"# {title}", "",
             f"git `{(report.get('git_head') or '?')[:12]}`, seed {(report.get('config') or {}).get('seed')}. "
             "Each cell is accuracy with its 95% bootstrap interval over questions. **Product arms score a question "
             "0 when any piece of it was routed to tell or ask** (pre-registered); the route-failure count is in "
             "brackets and the as-answered accuracy is in the JSON.", ""]
    head = "| task | n | guess | " + " | ".join(arms) + " |"
    lines += [head, "|" + "---|" * (3 + len(arms))]
    for task in TASKS:
        cell = tasks.get(task)
        if not cell:
            continue
        cols = []
        for arm in arms:
            a = cell["arms"].get(arm)
            if not a:
                cols.append("-")
                continue
            routes = a.get("routes")
            cols.append(_fmt(a["acc"]) + (f" ({routes['failures']}/{a['n']})" if routes else ""))
        lines.append(f"| {task} | {cell.get('n_items') or '-'} | {cell['floor_random_guess']:.2f} | " + " | ".join(cols)
                     + " |")
    pooled = (summary.get("pooled") or {}).get("arms") or {}
    if pooled:
        lines.append("| pool | - | - | " + " | ".join(_fmt((pooled.get(a) or {}).get("acc")) for a in arms) + " |")
    against = [a for a in arms if a != BASE]
    lines += ["", "**Paired against base** (same questions; 'correct'):", "",
              "| task | " + " | ".join(f"{a} - base" for a in against) + " |", "|" + "---|" * (1 + len(against))]
    for task in TASKS:
        cell = tasks.get(task)
        if cell:
            lines.append(f"| {task} | " + " | ".join(_fmt(cell["paired"].get(f"{a} - {BASE}")) for a in against) + " |")
    bar = (summary.get("bars") or {}).get("product_v2_within_0.03_of_base") or {}
    mut = summary.get("mutant_check") or {}
    think = summary.get("thinking_rule") or {}
    plain = summary.get("plain_rule") or {}
    lines += [""]
    if step3:
        d = plain.get("plain_minus_v2") or {}
        asked = (plain.get("questions_plain") or {}).get(PLAIN)
        n_plain = ((tasks.get("gsm8k") or {}).get("arms", {}).get(PLAIN) or {}).get("n")
        lines += [f"- **Step 3 rule, product-v2-plain - product-v2 on GSM8K >= +{PLAIN_GAIN} with lo > 0 "
                  f"({plain.get('slice')} slice):** {_fmt(d)}, clears = {plain.get('clears')}, becomes the product "
                  f"setting = {plain.get('becomes_product_setting')}"
                  + (f" ({plain['why']})" if plain.get("why") else "") + ".",
                  f"- product-v2-plain was asked with the plain prompt on {asked} of {n_plain} questions.",
                  "- Seconds per question: " + ", ".join(f"{arm} {s}" for arm, s in
                                                         (plain.get("seconds_per_question") or {}).items()) + "."]
        conf = plain.get("confirmation")
        if conf:
            lines.append(f"- **Confirmation on step 2's 100, |product-v2-plain - base| <= {BAR_WITHIN}:** {_fmt(conf)}, "
                         f"passes = {conf.get('passes')}.")
        tv2 = ((tasks.get("gsm8k") or {}).get("paired") or {}).get(f"{THINK} - {V2}")
        lines.append(f"- Thinking, reported with its seconds: think - base {_fmt(think)}, think - product-v2 "
                     f"{_fmt(tv2)}.")
    elif reference:
        lines.append("- **Reported only: no bar and no gate reads this run.** `--mode ref-pair` pairs it with A38 "
                     "step 6's arm and base.")
        for task in TASKS:
            a = ((tasks.get(task) or {}).get("arms") or {}).get(REF_THINK)
            if a:
                lines.append(f"- {task}: {a.get('think_opened')} of {a['n']} opened a think block, "
                             f"{a.get('think_forced')} closed by the budget, {a['cut']} answers cut, median block "
                             f"{a.get('think_tokens_median')} tokens, {a['seconds_per_question']} s a question.")
    elif step7:
        lines.append(f"- **No bar is read here.** {report.get('bars_in')} pairs this run with step 6's arm and the "
                     "reference and writes the bars.")
        for task in TASKS:
            a = ((tasks.get(task) or {}).get("arms") or {}).get(PLAIN_BUDGETED)
            if a:
                lines.append(f"- {task}: asked plainly {a.get('questions_plain')} of {a['n']}, "
                             f"{a.get('think_forced')} blocks closed by the budget, {a['cut']} answers cut, "
                             f"{a['routes']['failures']} route failures, {a['seconds_per_question']} s a question.")
    elif step8:
        lines.append(f"- **No bar is read here.** {report.get('bars_in')} pairs this run with step 6's arm and the "
                     "reference and writes the bars.")
        for task in TASKS:
            a = ((tasks.get(task) or {}).get("arms") or {}).get(NOSYS_BUDGETED)
            if a:
                lines.append(f"- {task}: asked with no system message {a.get('questions_no_system')} of {a['n']}, "
                             f"{a.get('think_forced')} blocks closed by the budget, {a['cut']} answers cut, "
                             f"{a['routes']['failures']} route failures, {a['seconds_per_question']} s a question.")
    else:
        lines += [f"- **Bar, product-v2 within {BAR_WITHIN} of base on every task:** passes = {bar.get('passes')} "
                  f"(missing: {', '.join(bar.get('tasks_missing') or []) or 'none'}).",
                  f"- **Mutant check, mutant - product-v2 on GSM8K < -{MUTANT_LOSS}:** {_fmt(mut)}, passes = "
                  f"{mut.get('passes')}; as answered {_fmt(mut.get('as_answered'))}.",
                  f"- **Thinking rule, think - base on GSM8K >= {THINK_GAIN} with lo > 0:** {_fmt(think)}, worth a "
                  f"decision = {think.get('worth_a_decision')}."]
    gsm = tasks.get("gsm8k") or {}
    alt = {arm: a["acc_alt"] for arm, a in (gsm.get("arms") or {}).items() if a.get("acc_alt")}
    if alt:
        lines.append("- GSM8K's second extractor (reported, **not the bar**; amended 2026-10-01): "
                     + ", ".join(f"{arm} {_fmt(alt[arm])}" for arm in arms if arm in alt)
                     + (f"; product-v2-plain - product-v2 {_fmt(gsm['paired_alt'][f'{PLAIN} - {V2}'])}"
                        if f"{PLAIN} - {V2}" in (gsm.get("paired_alt") or {}) else "") + ".")
    stops = report.get("loop_stop_per_arm") or {}
    if stops:
        lines.append("- Loop stop per arm, read back inside each arm: "
                     + ", ".join(f"{arm} {'n/a' if on is None else 'on' if on else 'off'}" for arm, on in stops.items())
                     + ".")
    lines += [""]
    for task in ("gsm8k", "humaneval"):
        d = ((summary.get("bars") or {}).get("product_v2_minus_today") or {}).get("per_task", {}).get(task)
        if d:
            lines.append(f"- product-v2 - product-today on {task}: {_fmt(d)} (reported).")
    lines += ["", "Routes per arm and task (questions with a piece told / asked / split into several turns) are "
                  "under `summary.tasks.<task>.arms.<arm>.routes`; every reply is in the records file.", ""]
    return "\n".join(lines) + "\n"


def write_md(path, report: dict) -> None:
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(render_markdown(report), encoding="utf-8")


def manifest_sources() -> list | None:
    """The reader's training sources as its data manifest records them, for the leak field."""
    p = ROOT / "docs" / "log" / "mind-data-conv-manifest.json"
    try:
        return list((json.loads(p.read_text(encoding="utf-8")).get("args") or {}).get("sources") or [])
    except (OSError, ValueError):
        return None


def score_runs(paths: list[str], *, n_boot: int, seed: int) -> dict:
    """Several run artefacts as one: their results merged arm by task, then `summarise`. A pair two
    runs both hold keeps the one with more questions, and the duplicate is recorded."""
    results: dict = {}
    item_ids: dict = {}
    sources, duplicates, missing, runs = {}, [], [], []
    for path in paths:
        p = Path(path)
        if not p.is_file():
            missing.append(str(path))
            continue
        run = json.loads(p.read_text(encoding="utf-8"))
        runs.append({"path": str(path), "sha256": BG.sha256_file(p), "git_head": run.get("git_head"),
                     "started_utc": run.get("started_utc"), "finished_utc": run.get("finished_utc"),
                     "arms": sorted(run.get("results") or {}),
                     # Row A41: whether each arm of this run read a message whole (absent before it),
                     # and by which rule: True for v1, "v2" or "v3" by name.
                     "whole_turn": {arm: {**SPEC_ADDED, **(((run.get("arm_settings") or {}).get(arm) or {})
                                                           .get("spec") or {})}["whole_turn"]
                                    for arm in sorted(run.get("results") or {})}})
        for task, meta in (run.get("items") or {}).items():
            if len(meta.get("ids") or []) > len(item_ids.get(task) or []):
                item_ids[task] = list(meta["ids"])
        for arm, by_task in (run.get("results") or {}).items():
            for task, cell in by_task.items():
                prev = (results.get(arm) or {}).get(task)
                if prev is not None:
                    duplicates.append({"arm": arm, "task": task, "kept": sources[f"{arm}/{task}"], "also": str(path)})
                    if len(cell.get("per_question") or []) <= len(prev.get("per_question") or []):
                        continue
                    duplicates[-1]["kept"] = str(path)
                results.setdefault(arm, {})[task] = cell
                sources[f"{arm}/{task}"] = str(path)
    # An arm merged from runs that routed differently (a product-v2 from before A41 beside one after)
    # is one name for two products: listed, so a reader of the summary is told.
    seen: dict = {}
    for run in runs:
        for arm, whole in run["whole_turn"].items():
            seen.setdefault(arm, set()).add(whole)
    return {"results": results, "item_ids": item_ids, "runs": runs, "sources": sources,
            "duplicates": duplicates, "missing_runs": missing,
            "whole_turn_mixed": sorted(arm for arm, values in seen.items() if len(values) > 1),
            "summary": summarise(results, item_ids, n_boot=n_boot, seed=seed)}


def is_step3(arms, gsm8k_slice: str) -> bool:
    """A run is row A38 step 3's when it asks the plain arm or the fresh slice."""
    return PLAIN in arms or gsm8k_slice == FRESH_SLICE


REF_QUESTION = ("what does plain Qwen3-1.7B score on step 6's 1,164 items when it thinks under the product's own "
                "budget (1,536 thinking tokens, then a 2,048-token answer), which is the fair reference for 'the "
                "product beats Qwen'?")
REF_PRE_REGISTRATION = ("docs/plan/endgame.md, 'Decided (manager), 2026-10-02: budgeted thinking ships into the relay "
                        "chat verb', 'Still to measure: a reference arm of plain Qwen3 with thinking on and the same "
                        "budget ... reported, not gated'")
REF_NOTE = ("REPORTED ONLY: no bar, no gate and no verdict read this artefact. It measures a reference, plain Qwen3 "
            "thinking under the product's budget, and the product's standing against it is read off the paired "
            "differences, not decided by them.")


def header(args, items: dict, arms: list[str]) -> dict:
    """What a run is, recorded with it. A run of row A38's reference arm says it is reported only
    (``reported_only``), and its summary then holds no bar (`summarise`'s ``gates``)."""
    step3 = is_step3(arms, args.gsm8k_slice)
    rule = getattr(args, "whole_turn", WHOLE_TURN_V1)
    specs = arm_specs(rule)
    out = {
        "script": "scripts/bench_product.py",
        "row": STEP3_ROW if step3 else STEP2_ROW,
        "question": ("why does the chat route lose GSM8K against plain Qwen3-1.7B: does a chat turn that recalled "
                     "nothing do better asked with the identity line alone than under the memory framing and rules?"
                     if step3 else
                     "what does a user actually get on standard benchmarks when the question goes through the "
                     "assistant (Mind.turn_detail, the shipped flags, routing included), against plain Qwen3-1.7B?"),
        "pre_registration": ("docs/plan/endgame.md, 'A38 step 3, pre-registered 2026-10-01 before any code: why the "
                             "chat route loses on GSM8K'" if step3 else
                             "docs/plan/endgame.md, 'A38 step 2, pre-registered 2026-10-01 before any code'"),
        "git_head": BG.git_head(),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config": {"checkpoint": args.checkpoint, "checkpoint_sha256": BG.sha256_file(args.checkpoint),
                   "worth": args.worth, "worth_sha256": BG.sha256_file(args.worth), "device": args.device,
                   "seed": args.seed, "boot": args.boot, "tasks": list(items), "arms": arms, "sizes": SIZES,
                   "limit": args.limit, "base_batch": args.base_batch, "base_max_new_tokens": BASE_MAX_NEW_TOKENS,
                   "exec_timeout_s": args.exec_timeout, "step1": args.step1, "gsm8k_slice": args.gsm8k_slice,
                   "step2_gsm8k": args.step2_gsm8k,
                   # Row A41 v2, only when asked for, so a v1 run's config is the bytes it was.
                   **({"whole_turn": rule} if rule != WHOLE_TURN_V1 else {})},
        "arms_what": {arm: ARM_WHAT[arm] + (A41_WHAT.get(specs[arm].whole_turn, "")
                                            if isinstance(specs[arm].whole_turn, str) else "") for arm in arms},
        "arm_settings": {arm: {"spec": asdict(specs[arm])} for arm in arms},
        "product": {"shipped_line": SHIPPED_LINE, "readme": "README.md, 'The shipped assistant' (row A14, 2026-09-28)",
                    "note": "the relay's chat verb has run A39's 768-token streamed chat route since 2026-09-30; "
                            "product-today is the README line and the pre-registration's 64 tokens and 1.8 s"},
        "prompts": {"mc": MC_PROMPT, "hellaswag_question": HELLASWAG_QUESTION, "gsm8k": GSM8K_PROMPT,
                    "humaneval": HUMANEVAL_PROMPT,
                    "base": "the user text as one user turn through the tokenizer's chat template, "
                            "enable_thinking=False, no system message"},
        "scoring": SCORING,
        "scorer_sha256": scorer_fingerprint(),
        "scorer_alt_sha256": alt_scorer_fingerprint(),
        "items": items_meta(items, limit=args.limit, gsm8k_slice=args.gsm8k_slice),
        "leak": {**LEAK, "reader_training_sources": manifest_sources()},
        "versions": BG.versions(),
        "controls": {},
        "results": {},
        "summary": {},
    }
    if REF_THINK in arms:
        out.update(row=REF_ROW, question=REF_QUESTION, pre_registration=REF_PRE_REGISTRATION, reported_only=True,
                   note=REF_NOTE)
        out["config"].update(ref_think_budget=THINK_BUDGET_TOKENS, ref_answer_tokens=BASE_MAX_NEW_TOKENS)
        out["prompts"]["base_think"] = ("the base arm's one user turn through the tokenizer's chat template with "
                                        "enable_thinking=True, no system message")
    if PLAIN_BUDGETED in arms:
        # Row A38 step 7: its bars pair this run with two others, so they are read by --mode step7-pair.
        out.update(row=STEP7_ROW, question=STEP7_QUESTION, pre_registration=STEP7_PRE_REGISTRATION,
                   bars_in=STEP7_BARS_IN)
    if NOSYS_BUDGETED in arms:
        # Row A38 step 8, by the same rule: --mode step8-pair reads its bars.
        out.update(row=STEP8_ROW, question=STEP8_QUESTION, pre_registration=STEP8_PRE_REGISTRATION,
                   bars_in=STEP8_BARS_IN)
    return out


def write_run(path, report: dict, item_ids: dict, *, n_boot: int, seed: int, md=None) -> None:
    report["summary"] = summarise(report["results"], item_ids, n_boot=n_boot, seed=seed,
                                  gsm8k_slice=((report.get("items") or {}).get("gsm8k") or {}).get("slice"),
                                  gates=not report.get("reported_only"), bars_in=report.get("bars_in"))
    try:
        import torch

        if torch.cuda.is_available():
            report["peak_gpu_mb"] = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
    except Exception:  # noqa: BLE001  the VPS has no torch, and a test has no GPU
        pass
    BG.write_json(path, report)
    write_md(md, report)


# --------------------------------------------------------------------------------------
# Row A38's reference arm, paired with step 6's arm and base (--mode ref-pair)
# --------------------------------------------------------------------------------------

# The differences reported, each over the items all three answered.
REF_PAIRS = ((REF_THINK, BUDGETED), (REF_THINK, BASE), (BUDGETED, BASE))
STEP6_ARM_WHAT = ("A38 step 6's product arm (product-v2-think-budget, A41 v1.1's routing) exactly as step 6 scored "
                  "it (scripts/a38_step6.py): the re-run where an item was re-run (the step 6 artefact's 'fresh'), "
                  "step 4's think reply where it carried over (a38_step5.merged)")


def _step5():
    """`scripts/a38_step5.py`, which reads step 4's records and runs as steps 5 and 6 read them.
    Imported when needed, because it imports this file."""
    import a38_step5

    return a38_step5


def ref_items_check(meta: dict, paths, *, limited: bool) -> dict:
    """Are these the questions base and step 6's arm answered? Per task, against the item lists of
    step 4's run artefacts (``paths``), which base's rows come from and whose items step 6 asked: the
    same ids and the same prompts for a full run, a subset of the ids for a ``--limit`` pilot. ``ok``
    is False, with ``why``, otherwise, and for a task no artefact holds: a reference with nothing to
    pair with measures nothing here."""
    theirs: dict = {}
    for path in paths:
        for task, m in (json.loads(Path(path).read_text(encoding="utf-8")).get("items") or {}).items():
            theirs.setdefault(task, m)
    out: dict = {"paths": [str(p) for p in paths], "tasks": {}}
    bad = []
    for task, m in meta.items():
        t = theirs.get(task)
        if t is None:
            bad.append(f"{task}: none of {', '.join(map(str, paths))} holds it")
            continue
        same = (m.get("ids_sha256"), m.get("prompts_sha256")) == (t.get("ids_sha256"), t.get("prompts_sha256"))
        subset = set(m.get("ids") or []) <= set(t.get("ids") or [])
        out["tasks"][task] = {"n": m.get("n"), "n_reference": t.get("n"), "same_ids_and_prompts": same,
                              "subset": subset}
        if not subset or not (same or limited):
            bad.append(f"{task}: {m.get('n')} items here and {t.get('n')} there, the same ids and prompts {same}, "
                       f"a subset {subset}")
    out["ok"] = not bad
    if bad:
        out["why"] = bad
    return out


def arm_records(path, arm: str) -> dict:
    """``{(task, id): record}`` of one arm in a records file, the last line winning (a resumed run appends)."""
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            if rec.get("arm") == arm:
                out[(rec["task"], rec["id"])] = rec
    return out


def _mean(scores: dict) -> float | None:
    return float(np.mean(list(scores.values()))) if scores else None


def ref_pair_cell(scores: dict, common: list, rows: list[dict], *, n_boot: int, seed: int) -> dict:
    """One task, or the pool: each arm's accuracy over the items all three answered (``common``) with its
    interval, the paired differences of `REF_PAIRS`, and the reference arm's own rows read as any arm's
    (`arm_cell`, with `ref_think_cell`'s thinking fields)."""
    return {"n_paired": len(common), "n": {arm: len(s) for arm, s in scores.items()},
            "acc": {arm: BG.bootstrap_mean([s[i] for i in common], n_boot=n_boot, seed=seed)
                    for arm, s in scores.items()},
            "paired": {f"{a} - {b}": paired([scores[a][i] for i in common], [scores[b][i] for i in common],
                                            labels=(a, b), n_boot=n_boot, seed=seed) for a, b in REF_PAIRS},
            "ref_arm": arm_cell(rows, product=False, n_boot=n_boot, seed=seed)}


def ref_pair(ref_paths, *, step6_path, step4_runs, step4_records, ref_records=None, n_boot: int, seed: int) -> dict:
    """`ref_pair_with_items`' report alone."""
    return ref_pair_with_items(ref_paths, step6_path=step6_path, step4_runs=step4_runs, step4_records=step4_records,
                               ref_records=ref_records, n_boot=n_boot, seed=seed)[0]


def ref_pair_with_items(ref_paths, *, step6_path, step4_runs, step4_records, ref_records=None, n_boot: int,
                        seed: int) -> tuple[dict, dict]:
    """Row A38's reference arm item by item against A38 step 6's arm and base: per task, then pooled.
    Returns the report and what it was read from, item by item (``scores``: per task, each arm's
    official score per item; ``common``: the items all three answered, in order; ``think`` and
    ``fresh``: step 4's think records and step 6's re-runs, which merged give step 6's arm), so the
    second MC extractor (`ref_rescore`) re-reads exactly these items of exactly this rebuild.

    The reference's rows are its run artefacts' (``ref_paths``; of two holding a task, the fuller).
    Step 6's arm is read as step 6 read it (`a38_step6.run`): the re-run where an item was re-run
    (``fresh`` in ``step6_path``), step 4's think reply where it carried over (`a38_step5.merged`).
    Base is step 4's runs' per-question rows (`a38_step5.per_question`). Refused before any number:
    * a scorer that is not base's (every ``scorer_sha256`` the same);
    * items that are not base's (`ref_items_check` per reference run, and with ``ref_records`` each
      item's prompt hash against step 4's record of the same item);
    * step 6 not rebuilt: these per-question scores must give step 6's own per-task accuracies, of its
      arm and of base (its ``bars``), exactly.
    Reported only: accuracies with 95 % bootstrap intervals and paired differences with theirs, and no
    bar, verdict or ``passes`` anywhere in what it returns."""
    S5 = _step5()
    runs = [(str(p), json.loads(Path(p).read_text(encoding="utf-8"))) for p in ref_paths]
    base_runs = [json.loads(Path(p).read_text(encoding="utf-8")) for p in step4_runs]
    step6 = json.loads(Path(step6_path).read_text(encoding="utf-8"))
    think = S5.think_records(step4_records)
    fresh = {tuple(k.split(":", 1)): v for k, v in (step6.get("fresh") or {}).items()}
    problems: list[str] = []

    scorers = {"reference": sorted({str(run.get("scorer_sha256")) for _, run in runs}),
               "base": sorted({str(run.get("scorer_sha256")) for run in base_runs})}
    same_scorer = len(scorers["base"]) == 1 and scorers["reference"] == scorers["base"] and scorers["base"] != ["None"]
    if not same_scorer:
        problems.append(f"the reference was scored by {scorers['reference']} and base by {scorers['base']}")
    items = {}
    ref: dict[str, list[dict]] = {}
    order: dict[str, list[str]] = {}
    for path, run in runs:
        items[path] = ref_items_check(run.get("items") or {}, step4_runs,
                                      limited=bool((run.get("config") or {}).get("limit")))
        problems += items[path].get("why") or []
        for task, cell in ((run.get("results") or {}).get(REF_THINK) or {}).items():
            if len(cell.get("per_question") or []) > len(ref.get(task) or []):
                ref[task] = list(cell["per_question"])
                order[task] = list(((run.get("items") or {}).get(task) or {}).get("ids") or [])
    if not ref:
        problems.append(f"no run holds a row of {REF_THINK}")
    prompts: dict = {"checked": ref_records is not None}
    if ref_records is not None:
        recs = arm_records(ref_records, REF_THINK)
        prompts.update(n=len(recs),
                       differ=sorted(f"{t}:{i}" for (t, i), r in recs.items()
                                     if (t, i) in think and r.get("prompt_sha256") != think[(t, i)].get("prompt_sha256")),
                       not_in_step4=sorted(f"{t}:{i}" for t, i in recs if (t, i) not in think))
        if prompts["differ"] or prompts["not_in_step4"]:
            problems.append(f"{len(prompts['differ'])} prompts differ from step 4's and {len(prompts['not_in_step4'])} "
                            f"items are not step 4's (first: {(prompts['differ'] + prompts['not_in_step4'])[:3]})")
    tasks = [t for t in TASKS if t in ref]
    s6 = {task: S5.merged(task, think, fresh) for task in tasks}
    base = {task: S5.per_question(base_runs, BASE, task) for task in tasks}
    rebuilt = {}
    for task in tasks:
        theirs = ((step6.get("bars") or {}).get("tasks") or {}).get(task) or {}
        here = {BUDGETED: _mean(s6[task]), BASE: _mean(base[task])}
        there = {BUDGETED: theirs.get("budgeted"), BASE: (theirs.get("references") or {}).get("base")}
        same = all(here[k] is not None and there[k] is not None and abs(here[k] - there[k]) <= 1e-9 for k in here)
        rebuilt[task] = {"here": here, "step6": there, "same": same}
        if not same:
            problems.append(f"{task}: step 6's arm and base rebuilt here are {here}, step 6's artefact says {there}")
    if problems:
        raise SystemExit("--mode ref-pair refused:\n  " + "\n  ".join(problems))

    out_tasks: dict = {}
    pool: dict[str, dict] = {REF_THINK: {}, BUDGETED: {}, BASE: {}}
    pool_rows: list[dict] = []
    read: dict = {"scores": {}, "common": {}, "think": think, "fresh": fresh}
    for task in tasks:
        scores = {REF_THINK: {r["id"]: int(r["correct"]) for r in ref[task]}, BUDGETED: s6[task], BASE: base[task]}
        common = [i for i in (order[task] or sorted(scores[REF_THINK])) if all(i in s for s in scores.values())]
        read["scores"][task], read["common"][task] = scores, common
        cell = ref_pair_cell(scores, common, ref[task], n_boot=n_boot, seed=seed)
        cell.update(n_pre_registered=SIZES[task], floor_random_guess=GUESS_FLOOR[task],
                    complete=len(common) == SIZES[task] and all(len(s) == SIZES[task] for s in scores.values()))
        out_tasks[task] = cell
        for arm, s in scores.items():
            pool[arm].update({f"{task}/{i}": s[i] for i in common})
        pool_rows += ref[task]
    pooled = ref_pair_cell(pool, list(pool[REF_THINK]), pool_rows, n_boot=n_boot, seed=seed)
    pooled.update(tasks=tasks, complete=tasks == list(TASKS) and all(c["complete"] for c in out_tasks.values()),
                  note="every item of every task weighted once; read the tasks first, they are different problems")
    sources = {"reference_runs": [{"path": p, "sha256": BG.sha256_file(p), "git_head": run.get("git_head"),
                                   "started_utc": run.get("started_utc"), "finished_utc": run.get("finished_utc")}
                                  for p, run in runs],
               "reference_records": None if ref_records is None else {"path": str(ref_records),
                                                                      "sha256": BG.sha256_file(ref_records)},
               "step6": {"path": str(step6_path), "sha256": BG.sha256_file(step6_path)},
               "step4_runs": [{"path": str(p), "sha256": BG.sha256_file(p)} for p in step4_runs],
               "step4_records": [{"path": str(p), "sha256": BG.sha256_file(p)} for p in step4_records]}
    return {"script": "scripts/bench_product.py", "row": REF_ROW, "mode": "ref-pair", "reported_only": True,
            "note": REF_NOTE, "question": REF_QUESTION, "pre_registration": REF_PRE_REGISTRATION,
            "git_head": BG.git_head(), "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "config": {"seed": seed, "boot": n_boot},
            "arms_what": {REF_THINK: ARM_WHAT[REF_THINK], BUDGETED: STEP6_ARM_WHAT, BASE: ARM_WHAT[BASE]},
            "sources": sources,
            "checks": {"same_scorer": same_scorer, "scorer_sha256": scorers["base"][0], "items": items,
                       "prompts": prompts, "step6_rebuilt": rebuilt},
            "tasks": out_tasks, "pooled": pooled,
            "floors": {task: {"random_guess": GUESS_FLOOR[task], BASE: out_tasks[task]["acc"][BASE]["value"]}
                       for task in tasks},
            "ceiling": None,
            "ceiling_note": "none applies: this arm is itself the reference the product is read against ('beats "
                            "Qwen'); the floors are a random guess and plain Qwen3 without thinking",
            "scoring": SCORING, "leak": {**LEAK, "reader_training_sources": manifest_sources()}}, read


def render_ref_pair_md(report: dict) -> str:
    """The pair artefact as a table: per task, then the pool."""
    def acc(cell, arm):
        return _fmt(cell["acc"][arm])

    def diff(cell, a, b):
        d = cell["paired"][f"{a} - {b}"]
        return "-" if d.get("value") is None else f"{d['value']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]"

    lines = ["# A38 reference — plain Qwen3 thinking with step 6's budget, paired with step 6 (reported only)", "",
             f"git `{(report.get('git_head') or '?')[:12]}`, seed {report['config']['seed']}. {report['note']}", "",
             "Accuracy with its 95% bootstrap interval over the items all three answered; differences paired over "
             f"the same items. `{REF_THINK}`: plain Qwen3, thinking on, {THINK_BUDGET_TOKENS}-token budget, then up to "
             f"{BASE_MAX_NEW_TOKENS} tokens of answer. Step 6: the product arm as step 6 scored it. Base: plain "
             "Qwen3, thinking off.", "",
             f"| task | n | {REF_THINK} | step 6 | base | ref - step 6 | ref - base | step 6 - base | opened / forced / "
             "answers cut |", "|---|---|---|---|---|---|---|---|---|"]
    cells = [(task, cell) for task, cell in report["tasks"].items()] + [("pool", report["pooled"])]
    for name, cell in cells:
        r = cell["ref_arm"]
        lines.append(f"| {name} | {cell['n_paired']} | {acc(cell, REF_THINK)} | {acc(cell, BUDGETED)} | "
                     f"{acc(cell, BASE)} | {diff(cell, REF_THINK, BUDGETED)} | {diff(cell, REF_THINK, BASE)} | "
                     f"{diff(cell, BUDGETED, BASE)} | {r.get('think_opened')} / {r.get('think_forced')} / {r['cut']} |")
    checks = report["checks"]
    lines += ["", f"- Complete: {report['pooled']['complete']} (tasks: {', '.join(report['pooled']['tasks'])}).",
              f"- Checks, each of which refuses the pairing when it fails: the same scorer as base "
              f"{checks['same_scorer']}; the same items per run "
              f"{all(c['ok'] for c in checks['items'].values())}; prompts per item checked {checks['prompts']['checked']}"
              + (f" ({checks['prompts']['n']} records)" if checks["prompts"]["checked"] else "")
              + f"; step 6's arm and base rebuilt to step 6's own accuracies "
              f"{all(c['same'] for c in checks['step6_rebuilt'].values())}.",
              "- Floors: a random guess, and plain Qwen3 without thinking (base). No ceiling applies, and no bar: "
              "reported only.", ""]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------
# Row A38's reference re-read by the second MC extractor (--mode ref-pair --mc-alt, --mode mc-blind,
# --mode mc-validate): reported only, post hoc
# --------------------------------------------------------------------------------------

MC_ALT_ARMS = (REF_THINK, BUDGETED, BASE)
STEP6_RECORDS = "docs/log/a38-step6-records.jsonl"
LABEL_NONE = "NONE"
MC_ALT_SCORING = ("REPORTED BESIDE THE OFFICIAL SCORE, NEVER IN ITS PLACE (post hoc, 2026-10-03): on the reply with think "
                  "blocks removed, the last \\boxed{} holding a letter; else the letter after the last explicit answer "
                  "cue ('answer is', 'Answer:', 'final answer', 'correct answer', 'correct option', 'the answer would "
                  "be', 'the most likely continuation is', 'I choose') or before one ('option B is correct', 'C is the "
                  "correct answer'), markdown and $ removed; else a letter alone on the last non-empty line, or that "
                  "line starting with 'X.', 'X)' or '(X)'; else the official extractor's letter (mc_alt_rule). Letters "
                  "run A to the item's option count. A question routed to tell or ask scores 0, as for the official "
                  "score.")
MC_ALT_POST_HOC = ("designed on 2026-10-03, after the official extractor (first_letter: 'the first option letter "
                   "standing alone in the reply') was seen to misread long answers: the reference arm's replies reason "
                   "through the options before they conclude, so their first standing letter is usually the first option "
                   "discussed (e.g. '**Answer**: C. energy ... $\\boxed{C}$', gold C, scored A). Written generically, "
                   "applied identically to all three arms, and validated blind (--mode mc-blind, --mode mc-validate)")
MC_ALT_NOTE = ("REPORTED ONLY, AND POST HOC: no bar, gate or verdict reads this file. The official numbers stand as "
               "recorded in docs/log/a38-ref-base-think.json and are kept beside these under 'official' (the same "
               "numbers, made by ref_pair from the same inputs). Every multiple-choice reply of the three arms is "
               "re-read by a second extractor written after the official one was seen to misread long answers, so "
               "that the comparison can be read on the answers and not on the extractor. GSM8K and HumanEval are "
               "unchanged.")
MC_ALT_QUESTION = ("does plain Qwen3 thinking under the product's budget lose multiple choice to step 6's arm and to "
                   "base, or does the official extractor misread its long answers?")
MC_OPTIONS_WHY = ("four for every item: MC_PROMPT has four option lines and mc_prompt unpacks exactly four; ARC rows "
                  "with three or five choices are dropped before selection (bench_general._arc_four_choice)")
JUDGE_SAW = ("the judge file alone: per reply an opaque id, the question, the options and the reply with think blocks "
             "removed; no gold, no arm and no extractor's letter, the rows shuffled by seed")


def mc_record_problem(rec: dict | None, official: int) -> str | None:
    """Why ``rec`` is not the reply its official score was read from, or None: no record, another score
    than the pair read, a reply the official extractor does not read back to the recorded letter and
    score, or a ``correct`` that is not ``reply_correct`` and ``route_ok``."""
    if rec is None:
        return "no record"
    if int(rec["correct"]) != int(official):
        return f"the record says correct {rec['correct']} and the pair read {official}"
    pred = first_letter(rec.get("reply") or "")
    if pred != rec.get("pred") or int(pred == OPTION_LETTERS[int(rec["gold"])]) != int(rec["reply_correct"]):
        return f"the official extractor reads {pred!r} where the record says {rec.get('pred')!r}"
    if int(rec["correct"]) != int(bool(rec["reply_correct"]) and bool(rec["route_ok"])):
        return "correct is not reply_correct and route_ok"
    return None


def mc_records(read: dict, *, ref_records, step6_records, step4_records) -> tuple[dict, dict]:
    """``{arm: {task: {id: record}}}`` for every multiple-choice item `ref_pair_with_items` paired, with
    the reply each arm gave: the reference's from its records; step 6's arm as step 6 merged it, the
    re-run's record (``step6_records``) where step 6 re-ran the item and step 4's think record
    elsewhere; base's from step 4's records (step 2's MC run). Refused (SystemExit) unless every record
    is there, carries the score the pair read, is read back by the official extractor to its recorded
    letter and score (`mc_record_problem`), and the three arms' records of an item share its prompt and
    gold."""
    ref = arm_records(ref_records, REF_THINK)
    rerun = arm_records(step6_records, BUDGETED)
    base: dict = {}
    for path in step4_records:
        base.update(arm_records(path, BASE))
    think, fresh = read["think"], read["fresh"]
    out: dict = {arm: {} for arm in MC_ALT_ARMS}
    problems: list[str] = []
    n = 0
    for task in [t for t in MC_TASKS if t in read["scores"]]:
        for arm in MC_ALT_ARMS:
            out[arm][task] = {}
        for i in read["common"][task]:
            got = {REF_THINK: ref.get((task, i)), BUDGETED: (rerun if (task, i) in fresh else think).get((task, i)),
                   BASE: base.get((task, i))}
            for arm, rec in got.items():
                why = mc_record_problem(rec, read["scores"][task][arm][i])
                if why:
                    problems.append(f"{arm} {i}: {why}")
                else:
                    out[arm][task][i] = rec
            if len({(r.get("prompt_sha256"), r.get("gold")) for r in got.values() if r}) > 1:
                problems.append(f"{i}: the three arms' records differ in prompt or gold")
            n += 1
    if problems:
        raise SystemExit(f"the MC re-read refused, {len(problems)} problems:\n  " + "\n  ".join(problems[:20]))
    return out, {"items": n, "every_record_present": True, "official_extractor_reads_every_record_back": True,
                 "one_question_per_item": True, "rerun_records_used": sum(1 for t, _ in fresh if t in MC_TASKS),
                 "step6_records": {"path": str(step6_records), "sha256": BG.sha256_file(step6_records)}}


def mc_alt_scored(rec: dict) -> dict:
    """One record re-read by the second extractor (`mc_alt_rule`) beside its official reading. A
    question routed to tell or ask scores 0 (``route_ok``), as for the official score."""
    letter, rule = mc_alt_rule(rec.get("reply") or "", MC_OPTIONS)
    reply_correct = int(letter is not None and letter == OPTION_LETTERS[int(rec["gold"])])
    return {"pred": rec.get("pred"), "correct": int(rec["correct"]), "pred_alt": letter, "rule": rule,
            "reply_correct_alt": reply_correct, "correct_alt": int(reply_correct and bool(rec.get("route_ok")))}


def acc_and_pairs(scores: dict, keys: list, *, n_boot: int, seed: int, pairs=REF_PAIRS) -> dict:
    """`ref_pair_cell`'s numbers for any per-item score: each arm's accuracy over ``keys`` with its 95%
    bootstrap interval, and the paired differences of ``pairs`` (`REF_PAIRS`; row A38 step 7 passes its
    own) with theirs, in the same order and seed, so an official cell and its re-read resample the same
    items."""
    return {"n_paired": len(keys),
            "acc": {arm: BG.bootstrap_mean([s[k] for k in keys], n_boot=n_boot, seed=seed) for arm, s in scores.items()},
            "paired": {f"{a} - {b}": paired([scores[a][k] for k in keys], [scores[b][k] for k in keys], labels=(a, b),
                                            n_boot=n_boot, seed=seed) for a, b in pairs}}


def moved(rows: list[dict]) -> dict:
    """What the second extractor did to one arm's items: scores moved 0 to 1 (``up``) and 1 to 0
    (``down``), letters read otherwise, right or wrong (``letter_changed``), replies neither reads a
    letter in, and the rule that read each reply."""
    return {"n": len(rows), "up": sum(1 for r in rows if r["correct_alt"] and not r["correct"]),
            "down": sum(1 for r in rows if r["correct"] and not r["correct_alt"]),
            "letter_changed": sum(1 for r in rows if r["pred_alt"] != r["pred"]),
            "no_letter_official": sum(1 for r in rows if r["pred"] is None),
            "no_letter_alt": sum(1 for r in rows if r["pred_alt"] is None),
            "rules": {rule: sum(1 for r in rows if r["rule"] == rule) for rule in MC_ALT_RULES}}


def ref_rescore(ref_paths, *, step6_path, step6_records, step4_runs, step4_records, ref_records, n_boot: int,
                seed: int) -> dict:
    """Row A38's reference pair with every multiple-choice item of all three arms re-read by the second
    extractor, reported beside the official numbers and never in their place.

    The official numbers are `ref_pair`'s, from the same inputs, with all its refusals; the replies are
    `mc_records`', with its. Per task: each arm's accuracy under both extractors and the paired
    differences of `REF_PAIRS`, over the same items in the same order and seed (`acc_and_pairs`), and
    what the re-read moved (`moved`). GSM8K and HumanEval keep their official scores. Then pooled over
    every task (the official pool's items) and over the three MC tasks. Refused when the records were
    scored by an official extractor other than this file's (`scorer_fingerprint`)."""
    official, read = ref_pair_with_items(ref_paths, step6_path=step6_path, step4_runs=step4_runs,
                                         step4_records=step4_records, ref_records=ref_records, n_boot=n_boot, seed=seed)
    here = scorer_fingerprint()
    if official["checks"]["scorer_sha256"] != here:
        raise SystemExit(f"the MC re-read refused: the records were scored by {official['checks']['scorer_sha256']} and "
                         f"this file's official extractor is {here}")
    recs, checks = mc_records(read, ref_records=ref_records, step6_records=step6_records, step4_records=step4_records)
    tasks = official["pooled"]["tasks"]
    out_tasks: dict = {}
    pool = {arm: {} for arm in MC_ALT_ARMS}
    mc_official, mc_alt_pool, mc_rows = ({arm: {} for arm in MC_ALT_ARMS}, {arm: {} for arm in MC_ALT_ARMS},
                                         {arm: [] for arm in MC_ALT_ARMS})
    for task in tasks:
        common, scores = read["common"][task], read["scores"][task]
        cell: dict = {"n_paired": len(common), "official": {k: official["tasks"][task][k] for k in ("acc", "paired")}}
        if task in MC_TASKS:
            rows = {arm: {i: mc_alt_scored(recs[arm][task][i]) for i in common} for arm in MC_ALT_ARMS}
            alt = {arm: {i: r["correct_alt"] for i, r in rows[arm].items()} for arm in MC_ALT_ARMS}
            got = acc_and_pairs(alt, common, n_boot=n_boot, seed=seed)
            cell.update(extractor="mc_alt", alt={k: got[k] for k in ("acc", "paired")},
                        changed={arm: moved(list(rows[arm].values())) for arm in MC_ALT_ARMS})
            for arm in MC_ALT_ARMS:
                mc_official[arm].update({f"{task}/{i}": scores[arm][i] for i in common})
                mc_alt_pool[arm].update({f"{task}/{i}": alt[arm][i] for i in common})
                mc_rows[arm] += list(rows[arm].values())
        else:
            alt = scores
            cell.update(extractor="official (not multiple choice: unchanged)", alt=cell["official"])
        for arm in MC_ALT_ARMS:
            pool[arm].update({f"{task}/{i}": alt[arm][i] for i in common})
        out_tasks[task] = cell
    keys, mc_keys = list(pool[REF_THINK]), list(mc_official[REF_THINK])
    got = acc_and_pairs(pool, keys, n_boot=n_boot, seed=seed)
    pooled = {"tasks": tasks, "n_paired": len(keys), "official": {k: official["pooled"][k] for k in ("acc", "paired")},
              "alt": {k: got[k] for k in ("acc", "paired")}, "complete": official["pooled"]["complete"],
              "note": "every item of every task weighted once, GSM8K and HumanEval at their official scores; the items "
                      "the re-read moved are pooled_mc's"}
    got_official, got_alt = (acc_and_pairs(mc_official, mc_keys, n_boot=n_boot, seed=seed),
                             acc_and_pairs(mc_alt_pool, mc_keys, n_boot=n_boot, seed=seed))
    pooled_mc = {"tasks": [t for t in tasks if t in MC_TASKS], "n_paired": len(mc_keys),
                 "official": {k: got_official[k] for k in ("acc", "paired")},
                 "alt": {k: got_alt[k] for k in ("acc", "paired")},
                 "changed": {arm: moved(mc_rows[arm]) for arm in MC_ALT_ARMS},
                 "note": "the three multiple-choice tasks, every item weighted once; read the tasks first"}
    return {"script": "scripts/bench_product.py", "row": REF_ROW, "mode": "ref-pair --mc-alt", "reported_only": True,
            "post_hoc": True, "note": MC_ALT_NOTE, "question": MC_ALT_QUESTION,
            "git_head": BG.git_head(), "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "config": {"seed": seed, "boot": n_boot},
            "extractor": {"name": "mc_alt (bench_product.mc_alt_rule)", "post_hoc": MC_ALT_POST_HOC,
                          "rules": MC_ALT_SCORING, "sha256": mc_alt_fingerprint(),
                          "n_options": {"value": MC_OPTIONS, "why": MC_OPTIONS_WHY},
                          "applies_to": [t for t in tasks if t in MC_TASKS],
                          "official": SCORING["mc"], "official_sha256": here},
            "arms_what": official["arms_what"],
            "sources": {**official["sources"], "step6_records": checks["step6_records"]},
            "checks": {"pair": official["checks"], "records": checks},
            "official_artefact": "docs/log/a38-ref-base-think.json",
            "tasks": out_tasks, "pooled": pooled, "pooled_mc": pooled_mc,
            "floors": {task: {"random_guess": GUESS_FLOOR[task],
                              BASE: {"official": cell["official"]["acc"][BASE]["value"],
                                     "alt": cell["alt"]["acc"][BASE]["value"]}} for task, cell in out_tasks.items()},
            "ceiling": None, "ceiling_note": official["ceiling_note"],
            "scoring": official["scoring"], "leak": official["leak"], "validation": None}


def _diff(d) -> str:
    return "-" if not d or d.get("value") is None else f"{d['value']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]"


def _rate(r) -> str:
    if not r or not r.get("n"):
        return "-"
    lo, hi = r["exact"]
    return f"{r['k']}/{r['n']} = {r['rate']:.3f} [{lo:.3f}, {hi:.3f}]"


def render_ref_alt_md(report: dict) -> str:
    """The re-read beside the official numbers: accuracies, paired differences, what it moved, and the
    blind validation once it has been read."""
    ext = report["extractor"]
    cells = list(report["tasks"].items()) + [("pool, all tasks", report["pooled"]), ("pool, MC", report["pooled_mc"])]
    lines = ["# A38 reference re-read by a second multiple-choice extractor (post hoc, reported only)", "",
             f"git `{(report.get('git_head') or '?')[:12]}`, seed {report['config']['seed']}, "
             f"{report['config']['boot']} bootstrap draws. {report['note']}", "",
             f"**The second extractor** (`mc_alt_rule`, sha256 `{(ext.get('sha256') or '?')[:12]}`): {ext['rules']}", "",
             f"**Post hoc:** {ext['post_hoc']}.", "",
             "Accuracy with its 95% bootstrap interval over the items all three arms answered, official, then the "
             "second extractor (`ref` = plain Qwen3 thinking with the budget, `step 6` = the product arm as step 6 "
             "scored it, `base` = plain Qwen3 without thinking):", "",
             "| task | n | ref official | ref mc_alt | step 6 official | step 6 mc_alt | base official | base mc_alt |",
             "|---|---|---|---|---|---|---|---|"]
    for name, cell in cells:
        lines.append(f"| {name} | {cell['n_paired']} | " + " | ".join(
            f"{_fmt(cell['official']['acc'][arm])} | {_fmt(cell['alt']['acc'][arm])}" for arm in MC_ALT_ARMS) + " |")
    lines += ["", "Paired differences over the same items, official then mc_alt:", "",
              "| task | ref - step 6 | (mc_alt) | ref - base | (mc_alt) | step 6 - base | (mc_alt) |",
              "|---|---|---|---|---|---|---|"]
    for name, cell in cells:
        lines.append(f"| {name} | " + " | ".join(
            f"{_diff(cell['official']['paired'][f'{a} - {b}'])} | {_diff(cell['alt']['paired'][f'{a} - {b}'])}"
            for a, b in REF_PAIRS) + " |")
    lines += ["", "What the second extractor moved per arm: items 0 → 1 / 1 → 0, letters read otherwise, and the rule "
                  "that read the replies (boxed / cue / last line / the official fallback):", "",
              "| task | ref | step 6 | base |", "|---|---|---|---|"]
    for name, cell in [(t, c) for t, c in report["tasks"].items() if c.get("changed")] + [("pool, MC", report["pooled_mc"])]:
        lines.append(f"| {name} | " + " | ".join(
            "+{up} / -{down} ({letter_changed} letters); {r[boxed]} / {r[cue]} / {r[last_line]} / {r[official]}".format(
                r=cell["changed"][arm]["rules"], **cell["changed"][arm]) for arm in MC_ALT_ARMS) + " |")
    lines += ["", "GSM8K and HumanEval are scored as before. Floors: a random guess, and base under each extractor. No "
                  "ceiling applies: the reference is itself what the product is read against.", ""]
    v = report.get("validation")
    if not v:
        lines += ["**Blind validation:** not yet read. `--mode mc-blind` draws replies for a blind reader; "
                  "`--mode mc-validate` reads the labels into this file.", ""]
        return "\n".join(lines) + "\n"
    lines += ["## Blind validation of both extractors", "",
              f"{v['n']} replies ({v['per_arm']} per arm, stratified over the MC tasks, seed {v['seed']}), each labelled "
              f"with the letter the reply finally commits to, or NONE, by a reader who saw {v['judge_saw']}. Agreement "
              "with that letter, with its exact (Clopper-Pearson) 95% interval:", "",
              "| arm | official agrees | mc_alt agrees | extractors differ | there, judge with official / mc_alt / "
              "neither | judge NONE |", "|---|---|---|---|---|---|"]
    for name in (*MC_ALT_ARMS, "all"):
        r = v["arms"][name] if name != "all" else v["all"]
        d = r["on_differ"]
        lines.append(f"| {name} | {_rate(r['official'])} | {_rate(r['mc_alt'])} | {r['extractors_differ']} | "
                     f"{d['judge_with_official']} / {d['judge_with_mc_alt']} / {d['judge_with_neither']} | "
                     f"{r['judge_none']} |")
    lines += ["", "Accuracy on the sample, scored by the judge's letter, by the official one and by mc_alt's:", "",
              "| arm | judge | official | mc_alt |", "|---|---|---|---|"]
    for name in (*MC_ALT_ARMS, "all"):
        a = (v["arms"][name] if name != "all" else v["all"])["acc_on_sample"]
        lines.append(f"| {name} | {_rate(a['judge'])} | {_rate(a['official'])} | {_rate(a['mc_alt'])} |")
    lines += ["", "mc_alt's agreement by the rule that read the reply: " + ", ".join(
        f"{rule} {c['agrees']}/{c['n']}" for rule, c in v["all"]["mc_alt_by_rule"].items()) + ".", ""]
    return "\n".join(lines) + "\n"


def exact_interval(k: int, n: int, alpha: float = 0.05) -> list[float] | None:
    """The Clopper-Pearson interval of ``k`` successes in ``n``, by bisection on the binomial tails:
    honest at 0 or n of n, where a bootstrap's interval collapses to a point."""
    if n <= 0:
        return None

    def at_most(j: int, p: float) -> float:
        return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(j + 1))

    def root(f) -> float:  # f rises through 0 on [0, 1]
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
        return (lo + hi) / 2

    lower = 0.0 if k <= 0 else root(lambda p: (1 - at_most(k - 1, p)) - alpha / 2)
    upper = 1.0 if k >= n else root(lambda p: alpha / 2 - at_most(k, p))
    return [lower, upper]


def mc_parts(prompt: str) -> tuple[str, list[str]]:
    """The question and the options of a multiple-choice prompt, read back off `MC_PROMPT`; refused
    (ValueError) unless they rebuild the prompt exactly (`mc_prompt`)."""
    text, tail = str(prompt), MC_PROMPT[MC_PROMPT.index("{d}") + len("{d}"):]
    if not text.endswith(tail):
        raise ValueError("not a multiple-choice prompt: it does not end as MC_PROMPT does")
    body, options = text[:-len(tail)], []
    for letter in reversed(LETTERS):
        body, sep, option = body.rpartition(f"\n{letter}. ")
        if not sep:
            raise ValueError(f"not a multiple-choice prompt: no option {letter}")
        options.insert(0, option)
    if mc_prompt(body, options) != text:
        raise ValueError("the question and options read back do not rebuild the prompt")
    return body, options


def blind_sample(recs: dict, prompts: dict, *, per_arm: int, seed: int) -> tuple[list[dict], dict]:
    """The judge's rows and their key, apart. ``per_arm`` replies of each arm, split over the MC tasks as
    evenly as they divide (the first of `MC_TASKS` take the remainder) and drawn by seed from the items
    all three arms answered. A row is an opaque id, the question, the options and the reply with think
    blocks removed: no gold, no arm, no extractor's letter. The rows are shuffled by seed. ``prompts``
    maps (task, id) to the item's prompt, whose hash must be the record's; the key keeps, per id, the
    arm, the item, the gold and both extractors' letters, read with the item's own option count."""
    tasks = [t for t in MC_TASKS if all((recs.get(arm) or {}).get(t) for arm in MC_ALT_ARMS)]
    if not tasks:
        raise SystemExit("no multiple-choice task holds records of all three arms")
    share = {t: per_arm // len(tasks) + (1 if j < per_arm % len(tasks) else 0) for j, t in enumerate(tasks)}
    rows, key = [], {}
    for arm in MC_ALT_ARMS:
        for task in tasks:
            ids = sorted(recs[arm][task])
            if share[task] > len(ids):
                raise SystemExit(f"{arm} {task}: {share[task]} replies asked for and {len(ids)} there")
            for i in random.Random(f"{seed}:{arm}:{task}").sample(ids, share[task]):
                rec, prompt = recs[arm][task][i], prompts.get((task, i))
                if prompt is None or _sha(prompt) != rec.get("prompt_sha256"):
                    raise SystemExit(f"{task} {i}: the prompt here is not the one {arm} answered")
                question, options = mc_parts(prompt)
                letter, rule = mc_alt_rule(rec.get("reply") or "", len(options))
                opaque = "m" + _sha(f"{seed}:{arm}:{task}:{i}")[:10]
                key[opaque] = {"arm": arm, "task": task, "id": i, "gold": OPTION_LETTERS[int(rec["gold"])],
                               "n_options": len(options), "official": rec.get("pred"), "mc_alt": letter, "rule": rule}
                rows.append({"id": opaque, "question": question,
                             "options": {OPTION_LETTERS[j]: text for j, text in enumerate(options)},
                             "reply": strip_thinking_all(rec.get("reply") or "")})
    if len(key) != len(rows):
        raise SystemExit("two replies drew the same opaque id")
    random.Random(f"{seed}:shuffle").shuffle(rows)
    return rows, key


def load_mc_items(rows_cache) -> dict:
    """The MC items, built by `build_items` at the benchmark's seed 0 (step 4's): through `datasets` where
    it is installed, else from the rows API's cache (`eval_routing.bench_items`), as
    `a38_step6.load_items` reads them on the VPS. `blind_sample` checks every prompt against the records."""
    import eval_routing as ER

    items, _meta = ER.bench_items(fetch=True, cache=ROOT / rows_cache, seed=0, tasks=list(MC_TASKS))
    return items


def mc_blind(ref_paths, *, step6_path, step6_records, step4_runs, step4_records, ref_records, judge_file, key_file,
             per_arm: int, seed: int, rows_cache) -> dict:
    """``--mode mc-blind``: the replies `ref_rescore` re-reads (the same rebuild and checks), sampled for a
    blind reader (`blind_sample`). Writes the judge file (JSON lines) and, apart, the key; returns the key."""
    _official, read = ref_pair_with_items(ref_paths, step6_path=step6_path, step4_runs=step4_runs,
                                          step4_records=step4_records, ref_records=ref_records, n_boot=0, seed=seed)
    recs, checks = mc_records(read, ref_records=ref_records, step6_records=step6_records, step4_records=step4_records)
    items = load_mc_items(rows_cache)
    prompts = {(it.task, it.id): it.prompt for its in items.values() for it in its}
    sizes = {task: [len(mc_parts(it.prompt)[1]) for it in its] for task, its in items.items()}
    options = {task: {str(n): ns.count(n) for n in sorted(set(ns))} for task, ns in sizes.items()}
    rows, key = blind_sample(recs, prompts, per_arm=per_arm, seed=seed)
    Path(judge_file).parent.mkdir(parents=True, exist_ok=True)
    Path(judge_file).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    doc = {"what": "the key to the blind multiple-choice judge file: opaque id -> arm, item, gold and both extractors' "
                   "letters. Never shown to the judge.",
           "seed": seed, "per_arm": per_arm, "n": len(key),
           "allocation": {task: sum(1 for k in key.values() if k["task"] == task and k["arm"] == REF_THINK)
                          for task in MC_TASKS},
           "judge_saw": JUDGE_SAW, "judge_file": {"path": str(judge_file), "sha256": BG.sha256_file(judge_file)},
           "mc_alt_sha256": mc_alt_fingerprint(), "official_sha256": scorer_fingerprint(),
           "options_per_item": options, "records": checks, "key": key}
    BG.write_json(key_file, doc)
    return doc


def read_labels(path) -> dict[str, str]:
    """``{id: letter}`` from a JSON-lines file of ``{"id", "letter"}``; an id labelled twice is refused."""
    out: dict[str, str] = {}
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            row = json.loads(line)
            i = str(row["id"])
            if i in out:
                raise SystemExit(f"{path}:{n}: {i} is labelled twice")
            out[i] = str(row["letter"]).strip().upper()
    return out


def validate_labels(key: dict, labels: dict) -> dict:
    """Both extractors against the blind reader's letters (``NONE`` where a reply commits to none, which
    an extractor's None matches), per arm and over all: agreement with its exact 95% interval, how often
    the two extractors differ and whom the reader sides with there, the accuracy each reading gives the
    sample, and mc_alt's agreement by the rule that read the reply. Refused when a label is missing,
    names an id the key does not hold, or is not a letter of its item or NONE."""
    unknown, missing = sorted(set(labels) - set(key)), sorted(set(key) - set(labels))
    bad = sorted(i for i, letter in labels.items()
                 if i in key and letter != LABEL_NONE and letter not in OPTION_LETTERS[:key[i]["n_options"]])
    if unknown or missing or bad:
        raise SystemExit(f"the labels do not match the key: {len(missing)} missing, {len(unknown)} not in the key, "
                         f"{len(bad)} not a letter of the item or {LABEL_NONE} (first: {(missing + unknown + bad)[:3]})")

    def said(letter) -> str:
        return LABEL_NONE if letter is None else letter

    def read(rows: list[dict]) -> dict:
        n = len(rows)

        def rate(k: int) -> dict:
            return {"k": int(k), "n": n, "rate": k / n if n else None, "exact": exact_interval(int(k), n)}

        differ = [r for r in rows if said(r["official"]) != said(r["mc_alt"])]
        return {"n": n, "official": rate(sum(said(r["official"]) == r["judge"] for r in rows)),
                "mc_alt": rate(sum(said(r["mc_alt"]) == r["judge"] for r in rows)),
                "extractors_differ": len(differ),
                "on_differ": {"judge_with_official": sum(said(r["official"]) == r["judge"] for r in differ),
                              "judge_with_mc_alt": sum(said(r["mc_alt"]) == r["judge"] for r in differ),
                              "judge_with_neither": sum(r["judge"] not in (said(r["official"]), said(r["mc_alt"]))
                                                        for r in differ)},
                "judge_none": sum(r["judge"] == LABEL_NONE for r in rows),
                "acc_on_sample": {"judge": rate(sum(r["judge"] == r["gold"] for r in rows)),
                                  "official": rate(sum(r["official"] == r["gold"] for r in rows)),
                                  "mc_alt": rate(sum(r["mc_alt"] == r["gold"] for r in rows))},
                "mc_alt_by_rule": {rule: {"n": sum(r["rule"] == rule for r in rows),
                                          "agrees": sum(r["rule"] == rule and said(r["mc_alt"]) == r["judge"]
                                                        for r in rows)} for rule in MC_ALT_RULES}}

    rows = [{**entry, "judge": labels[i]} for i, entry in key.items()]
    return {"arms": {arm: read([r for r in rows if r["arm"] == arm]) for arm in MC_ALT_ARMS}, "all": read(rows)}


def mc_validate(report: dict, *, key_path, labels_path) -> dict:
    """``--mode mc-validate``: the blind reader's labels against the key, written into the re-read's
    artefact as ``validation``. Refused unless the extractor that drew the sample is the one in this file
    and the one the artefact's numbers were read with."""
    doc = json.loads(Path(key_path).read_text(encoding="utf-8"))
    now = mc_alt_fingerprint()
    if not (doc.get("mc_alt_sha256") == now == (report.get("extractor") or {}).get("sha256")):
        raise SystemExit("mc-validate refused: the second extractor changed between the artefact "
                         f"({(report.get('extractor') or {}).get('sha256')}), the blind sample ({doc.get('mc_alt_sha256')}) "
                         f"and this file ({now})")
    got = validate_labels(doc["key"], read_labels(labels_path))
    return {"what": "both extractors against a blind reader's letter, the one each reply finally commits to",
            "judge_saw": doc.get("judge_saw", JUDGE_SAW), "seed": doc["seed"], "per_arm": doc["per_arm"],
            "n": len(doc["key"]), "mc_alt_sha256": now, "official_sha256": doc.get("official_sha256"),
            "judge_file": doc.get("judge_file"), "key": {"path": str(key_path), "sha256": BG.sha256_file(key_path)},
            "labels": {"path": str(labels_path), "sha256": BG.sha256_file(labels_path)},
            "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **got}


# --------------------------------------------------------------------------------------
# Row A38 step 7: the plain chat prompt on the thinking line (--arms product-v2-think-budget-plain,
# --mode step7-pair)
# --------------------------------------------------------------------------------------

STEP7_QUESTION = ("with thinking on under step 6's budget, does a chat turn that recalls nothing do better asked with "
                  "the identity line alone than under the memory framing, on step 6's 1,164 items -- and does that close "
                  "the gap to plain Qwen3 thinking under the same budget?")
STEP7_PRE_REGISTRATION = ("docs/plan/endgame.md, 'A38 step 7, pre-registered 2026-10-03 before any code: the plain "
                          "prompt on the thinking line'")
STEP7_BARS_IN = "scripts/bench_product.py --mode step7-pair, into docs/log/a38-step7.json"
STEP7_ARMS = (PLAIN_BUDGETED, BUDGETED, REF_THINK, BASE)
# The differences reported per task and pooled: the two the bars read first, then base and step 6's own standing.
STEP7_PAIRS = ((PLAIN_BUDGETED, BUDGETED), (PLAIN_BUDGETED, REF_THINK), (PLAIN_BUDGETED, BASE), (BUDGETED, REF_THINK))
STEP7_GENERATED = ("gsm8k", "humaneval")  # bar 1's tasks: answers the model writes out rather than picks
# Where `mc_alt` was validated blind (its ``validation``): the bars are read on that extractor and no other.
MC_ALT_VALIDATED = "docs/log/a38-ref-base-think-alt.json"
# Row A38 step 7's third guard: the ask route's own functions, which must not read the flag nor reach the chat
# route, whose prompt is the only thing that does (`ask_route_audit`).
ASK_ROUTE = {"src/jepa/mind/bridge.py": ("build_messages", "build_phrase_messages", "TextBridge.answer",
                                         "TextBridge.answer_many", "TextBridge.phrase", "TextBridge.phrase_many",
                                         "TextBridge._judge"),
             "src/jepa/mind/system.py": ("Mind.ask", "Mind.ask_many", "Mind._ask_self", "Mind._ask_self_verbatim",
                                         "Mind._answerer", "Mind._answers", "Mind._look_again", "Mind.route")}
CHAT_ROUTE_CALLS = ("converse", "chat", "chat_many", "build_chat_messages", "plain_chat_system")
FLAG = "plain_when_empty"


def _step6():
    """`scripts/a38_step6.py`, whose thinking controls step 7's arm records. Imported when needed, because it
    imports this file."""
    import a38_step6

    return a38_step6


def step6_routes(*, step6_path, step4_records, step6_records=None) -> dict:
    """``{(task, id): {"routes", "prompt_sha256"}}``: A38 step 6's arm as step 6 merged it (`a38_step5.merged`).
    Where step 6 re-ran an item, the re-run's routes (its artefact's ``fresh``, else the re-run's record);
    where the reply carried over, step 4's think record's, which step 6 carried only when step 4 sent it to
    chat whole and v1.1's plan did too (`a38_step6.carry_reasons`). The prompt hash is step 4's, whose items
    step 6 asked. A route nobody recorded is None, which every check reads as a difference."""
    think = _step5().think_records(step4_records)
    step6 = json.loads(Path(step6_path).read_text(encoding="utf-8"))
    fresh = {tuple(k.split(":", 1)): v for k, v in (step6.get("fresh") or {}).items()}
    rerun = arm_records(step6_records, BUDGETED) if step6_records and Path(step6_records).is_file() else {}
    out = {}
    for key, rec in think.items():
        routes = rec.get("routes")
        if key in fresh:
            routes = fresh[key].get("routes")
            if routes is None:
                routes = (rerun.get(key) or {}).get("routes")
        out[key] = {"routes": None if routes is None else [str(r) for r in routes],
                    "prompt_sha256": rec.get("prompt_sha256")}
    return out


def a41_gate(path) -> dict:
    """A41 v1.2's gate on the benchmark items as its artefact recorded it (``bench``: every item's prompt as a
    first turn through the stub product, chat meaning one chat call with the whole prompt), and whether the
    rule it measured is the rule in this checkout (`system.whole_turn_fingerprint`). ``ok`` needs the
    artefact, every item of every task to chat, and the same rule."""
    from jepa.mind.system import whole_turn_fingerprint

    now = whole_turn_fingerprint(STEP7_RULE)
    p = Path(path)
    if not p.is_file():
        return {"path": str(path), "fingerprint_now": now, "ok": False, "why": f"no A41 v1.2 gate artefact at {path}"}
    gate = json.loads(p.read_text(encoding="utf-8"))
    bench = gate.get("bench") or {}
    cells = {t: ((bench.get(t) or {}).get("system") or {}).get("chat") or {} for t in TASKS}
    pool = (bench.get("pool") or {}).get("system") or {}
    was = (gate.get("rule") or {}).get("fingerprint")
    out = {"path": str(path), "sha256": BG.sha256_file(p), "rule_fingerprint": was, "fingerprint_now": now,
           "same_rule": was == now, "chat_whole": {t: {"k": c.get("k"), "n": c.get("n")} for t, c in cells.items()},
           "pool": {"k": pool.get("k"), "n": pool.get("n"), "value": pool.get("value")}}
    short = [t for t, c in cells.items() if not c.get("n") or c.get("k") != c.get("n")]
    if not pool.get("n") or pool.get("k") != pool.get("n"):
        short.append("pool")
    out["ok"] = not short and out["same_rule"]
    if not out["ok"]:
        out["why"] = "; ".join(([f"not every item to chat: {', '.join(short)}"] if short else [])
                               + ([f"the gate measured rule {was} and this checkout's v1.2 is {now}"]
                                  if not out["same_rule"] else []))
    return out


def step7_route_plan(items: dict, expected: dict, *, gate: dict, plan=None) -> dict:
    """Before the model loads: are these step 6's questions, and does A41 v1.2 route each as step 6 recorded it?
    Per item, the prompt's hash against step 4's (whose items step 6 asked), and the routes v1.2's plan alone
    gives it (``plan``, `eval_routing.plan_routes` by default) against step 6's recorded ones (`step6_routes`).
    Refused (SystemExit) when an item is not step 6's, any route differs, or A41 v1.2's gate (`a41_gate`) is
    not every benchmark item to chat under this checkout's rule."""
    if plan is None:
        from eval_routing import plan_routes

        def plan(text: str) -> list[str]:
            return plan_routes(text, STEP7_RULE)
    problems = [] if gate.get("ok") else [f"A41 v1.2's gate: {gate.get('why')}"]
    routes: dict[str, int] = {}
    for task, its in items.items():
        for it in its:
            want = expected.get((task, it.id))
            if want is None:
                problems.append(f"{it.id}: step 6 has no such item")
            elif _sha(it.prompt) != want.get("prompt_sha256"):
                problems.append(f"{it.id}: the prompt is not the one step 6 asked")
            else:
                got = [str(r) for r in plan(it.prompt)]
                if want.get("routes") is None or got != want["routes"]:
                    problems.append(f"{it.id}: v1.2's plan gives {got} and step 6 recorded {want.get('routes')}")
                else:
                    routes["+".join(got)] = routes.get("+".join(got), 0) + 1
    if problems:
        raise SystemExit(f"{PLAIN_BUDGETED} refused before the model loads, {len(problems)} problems:\n  "
                         + "\n  ".join(problems[:20]))
    return {"rule": STEP7_RULE, "n_items": sum(routes.values()), "routes": routes, "gate": gate,
            "what": "every item's prompt is the one step 6 asked, and v1.2's plan alone routes it as step 6 recorded"}


def step7_assertion(expected: dict, ledger: dict):
    """Row A38 step 7's check of every record before it is kept (`run_arm_task`'s ``check``). A turn that did not
    raise must have been routed exactly as step 6 recorded (``expected``, `step6_routes`) -- on a fresh memory
    the arm then differs from step 6 by its system message alone -- and its chat prompt must have been the plain
    one (``plain``, `TextBridge.n_plain`, at least 1): a benchmark item recalls nothing, so a prompt asked in
    full means the flag did not act. Either failure is the reason returned, which stops the run. A turn that
    raised has no route to read: it is scored 0, as in every run, and listed. ``ledger`` counts both."""
    return arm_assertion(expected, ledger, field="plain",
                         unasked="its chat prompt was the full one (plain 0): a benchmark item recalls nothing, so the "
                                 "flag did not act and the arm would be step 6's under another name")


def arm_assertion(expected: dict, ledger: dict, *, field: str, unasked: str):
    """`step7_assertion`'s check with the flag's own counter ``field`` on the record (step 7's ``plain``, step 8's
    ``no_system``): routed exactly as step 6 recorded, and the counter at least 1, or ``unasked`` stops the run."""
    ledger.setdefault("checked", 0)
    ledger.setdefault("errored", [])

    def check(item, rec: dict) -> str | None:
        if rec.get("error"):
            ledger["errored"].append(item.id)
            return None
        want = (expected.get((item.task, item.id)) or {}).get("routes")
        got = [str(r) for r in rec.get("routes") or []]
        if want is None or got != list(want):
            return (f"routed {got} where step 6 recorded {want}: the arm would differ from step 6 by more than its "
                    "system message")
        if not rec.get(field):
            return unasked
        ledger["checked"] += 1
        return None

    return check


def step7_recheck(results: dict, expected: dict, ledger: dict) -> list[str]:
    """A resumed run's rows read by the check new ones meet (`step7_assertion`), so no row a run without it kept
    rides into the pairing; ``ledger`` counts them. Returns what fails, which refuses the resume."""
    return arm_recheck(results, PLAIN_BUDGETED, step7_assertion(expected, ledger))


def arm_recheck(results: dict, arm: str, check) -> list[str]:
    """``arm``'s rows in ``results`` read by ``check`` (`arm_assertion`'s), as a resume reads them."""
    bad = []
    for task, cell in (results.get(arm) or {}).items():
        for row in cell.get("per_question") or []:
            why = check(SimpleNamespace(task=task, id=row["id"]), row)
            if why:
                bad.append(f"{row['id']}: {why}")
    return bad


def step7_plain(paths, records_path, read: dict, routes6: dict, *, step4_runs, scorer: str) -> dict:
    """The plain arm as its runs and records hold it, refused (SystemExit) unless it is step 6's arm and one flag
    on step 6's questions, scored by this file's scorer:
    * every run scored by ``scorer`` and asking step 4's items (`ref_items_check`);
    * the arm's spec step 7's (`arm_specs` at v1.2), and read back inside it as the plain prompt, thinking at the
      budget, v1.2's routing, the chat cap and no loop stop;
    * every row's record there, not refused, with the row's score, step 4's prompt, and (MC, GSM8K) the official
      extractor reading its reply back to the recorded answer (`mc_record_problem`);
    * every row that did not raise routed as step 6 recorded (``routes6``) and asked plainly.
    Of two runs holding a task, the fuller. Returns per task each item's official score (``scores``), its record
    (``records``) and the rows (``rows``), with ``checks``. One implementation with step 8's (`arm_vs_step6`)."""
    want_read = {"plain_when_empty": True, "think": True, "think_budget": THINK_BUDGET_TOKENS, "whole_turn": STEP7_RULE,
                 LOOP_STOP_ATTR: False, "chat_max_new_tokens": V2_CHAT_MAX_NEW_TOKENS, "history_tokens": V2_HISTORY_TOKENS}
    return arm_vs_step6(paths, records_path, read, routes6, arm=PLAIN_BUDGETED, row="step 7", want_read=want_read,
                        field="plain", unasked="asked with the full prompt", asked_key="asked_plainly",
                        mode="step7-pair", step4_runs=step4_runs, scorer=scorer)


def arm_vs_step6(paths, records_path, read: dict, routes6: dict, *, arm: str, row: str, want_read: dict, field: str,
                 unasked: str, asked_key: str, mode: str, step4_runs, scorer: str) -> dict:
    """Rows A38 step 7's and step 8's arm as its runs and records hold it (`step7_plain`, `step8_arm`): refused unless
    it is step 6's arm and one setting on step 6's questions -- its spec ``row``'s, read back as ``want_read``, every
    record there and read back to its score, every row that did not raise routed as step 6 recorded and carrying the
    flag's own counter ``field`` (the record's count of prompts the flag built; ``unasked`` names a row without it)."""
    runs = [(str(p), json.loads(Path(p).read_text(encoding="utf-8"))) for p in paths]
    want_spec = {**SPEC_ADDED, **asdict(arm_specs(STEP7_RULE)[arm])}
    problems: list[str] = []
    items, rows = {}, {}
    for path, run in runs:
        if run.get("scorer_sha256") != scorer:
            problems.append(f"{path} was scored by {run.get('scorer_sha256')} and this file's official scorer is {scorer}")
        items[path] = ref_items_check(run.get("items") or {}, step4_runs,
                                      limited=bool((run.get("config") or {}).get("limit")))
        problems += items[path].get("why") or []
        settings = (run.get("arm_settings") or {}).get(arm)
        if settings is None:
            continue
        if {**SPEC_ADDED, **(settings.get("spec") or {})} != want_spec:
            problems.append(f"{path}: the arm's spec is not {row}'s: {settings.get('spec')}")
        effective = settings.get("effective") or {}
        moved = {k: effective.get(k) for k, v in want_read.items() if effective.get(k) != v}
        if moved:
            problems.append(f"{path}: inside its settings the arm read back {moved}")
        for task, cell in ((run.get("results") or {}).get(arm) or {}).items():
            if len(cell.get("per_question") or []) > len(rows.get(task) or []):
                rows[task] = list(cell["per_question"])
    if not rows:
        problems.append(f"no run holds a row of {arm}")
    recs = arm_records(records_path, arm)
    scores, kept = {}, {}
    differ, unplain, errored = [], [], []
    for task, task_rows in rows.items():
        scores[task], kept[task] = {}, {}
        for row in task_rows:
            i = name = row["id"]  # an item's id names its task
            rec = recs.get((task, i))
            if rec is None or rec.get("refused"):
                problems.append(f"{name}: no record" + (", the last one refused" if rec else ""))
                continue
            if int(rec["correct"]) != int(row["correct"]):
                problems.append(f"{name}: the record says correct {rec['correct']} and the run's row {row['correct']}")
            if rec.get("prompt_sha256") != (read["think"].get((task, i)) or {}).get("prompt_sha256"):
                problems.append(f"{name}: not the question step 6 asked")
            why = mc_record_problem(rec, row["correct"]) if task in MC_TASKS else None
            if task == "gsm8k" and final_number(rec.get("reply") or "") != rec.get("pred"):
                why = f"the official extractor reads {final_number(rec.get('reply') or '')!r} where the record says " \
                      f"{rec.get('pred')!r}"
            if why:
                problems.append(f"{name}: {why}")
            if row.get("error"):
                errored.append(name)
            elif [str(r) for r in row.get("routes") or []] != (routes6.get((task, i)) or {}).get("routes"):
                differ.append(f"{name} {row.get('routes')} against {(routes6.get((task, i)) or {}).get('routes')}")
            elif not row.get(field):
                unplain.append(name)
            scores[task][i], kept[task][i] = int(row["correct"]), rec
    if differ:
        problems.append(f"{len(differ)} items routed otherwise than step 6 recorded (first: {differ[:3]})")
    if unplain:
        problems.append(f"{len(unplain)} items {unasked} (first: {unplain[:3]}): the flag did not act")
    if problems:
        raise SystemExit(f"--mode {mode} refused, {len(problems)} problems:\n  " + "\n  ".join(problems[:20]))
    n = sum(len(r) for r in rows.values())
    return {"scores": scores, "records": kept, "rows": rows,
            "checks": {"runs": [{"path": p, "sha256": BG.sha256_file(p), "git_head": run.get("git_head"),
                                 "started_utc": run.get("started_utc"), "finished_utc": run.get("finished_utc"),
                                 "stopped": run.get("stopped")} for p, run in runs],
                       "items": items, "spec": want_spec, "read_back": want_read,
                       "records": {"path": str(records_path), "sha256": BG.sha256_file(records_path), "n": len(recs)},
                       "n_rows": n, "routes_as_step6": n - len(errored), asked_key: n - len(errored),
                       "errored": errored}}


def step7_bars(tasks: dict, pooled: dict, *, complete: bool, reading: str) -> dict:
    """The registered bars on one reading of the MC replies (``alt``: `mc_alt`, the blind-validated one the bars
    are read on; ``official``: reported beside), each a field, read on the point to 1e-9 with the paired 95 %
    interval beside it:
    1. GSM8K and HumanEval pooled: plain - step 6 >= +0.03, and the paired lower bound above 0;
    2. pooled over all five: plain >= the reference - 0.01;
    3. per task: plain no more than 0.03 below step 6.
    ``passes`` is None unless the pairing is complete (every arm on all of step 6's items), so a stopped run's
    pairing reads as no verdict rather than as a fail; each bar's own reading is there regardless."""
    vs6, vsref = f"{PLAIN_BUDGETED} - {BUDGETED}", f"{PLAIN_BUDGETED} - {REF_THINK}"
    gen, pool = pooled["generated"], pooled["all"]
    d1, d2 = gen[reading]["paired"][vs6], pool[reading]["paired"][vsref]
    one = {"rule": f"{' and '.join(STEP7_GENERATED)} pooled: {PLAIN_BUDGETED} - {BUDGETED} >= +{STEP7_GAIN} with the "
                   "paired 95 % lower bound > 0",
           "tasks": gen["tasks"], "plain": gen[reading]["acc"][PLAIN_BUDGETED]["value"],
           "step6": gen[reading]["acc"][BUDGETED]["value"], "minus_step6": d1,
           "passes": None if d1.get("value") is None else bool(d1["value"] >= STEP7_GAIN - 1e-9 and d1["lo"] > 0.0)}
    ref = pool[reading]["acc"][REF_THINK]["value"]
    two = {"rule": f"pooled over all five: {PLAIN_BUDGETED} >= {REF_THINK} - {STEP7_REF_MARGIN}, on the point",
           "plain": pool[reading]["acc"][PLAIN_BUDGETED]["value"], "reference": ref,
           "threshold": None if ref is None else ref - STEP7_REF_MARGIN, "minus_reference": d2,
           "passes": None if d2.get("value") is None else bool(d2["value"] >= -STEP7_REF_MARGIN - 1e-9)}
    per = {}
    for task, cell in tasks.items():
        d = cell[reading]["paired"][vs6]
        per[task] = {"value": d.get("value"), "lo": d.get("lo"), "hi": d.get("hi"), "n": d.get("n"),
                     "passes": None if d.get("value") is None else bool(d["value"] >= -STEP7_TASK_LOSS - 1e-9)}
    missing = [t for t in TASKS if t not in per]
    three = {"rule": f"no task with {PLAIN_BUDGETED} below {BUDGETED} by more than {STEP7_TASK_LOSS}, on the point",
             "tasks": per, "tasks_missing": missing,
             "passes": (None if missing or any(r["passes"] is None for r in per.values())
                        else all(r["passes"] for r in per.values()))}
    got = [one["passes"], two["passes"], three["passes"]]
    return {"reading": reading, "complete": complete, "bar_1_gsm8k_humaneval": one, "bar_2_pool_vs_reference": two,
            "bar_3_no_task_below_step6": three,
            "passes": (all(got) if complete and all(g is not None for g in got) else None)}


def ask_route_audit(root: Path = ROOT, ask_route: dict | None = None, *, flags: tuple = (FLAG,),
                    chat_calls: tuple = CHAT_ROUTE_CALLS) -> dict:
    """Row A38 step 7's third guard, "A1-A3 unchanged", read off the code rather than run: the ask route never
    reads `TextBridge.plain_when_empty`. Per file of ``ask_route`` (`ASK_ROUTE`): every line that names the flag,
    with the function or method it falls in by the syntax tree (innermost first), and every call each ask-route
    function makes, nested functions included. ``ok`` needs every ask-route function present (a rename would leave
    the audit reading nothing), none of them or anything nested in them naming the flag, and none calling the
    chat route (`CHAT_ROUTE_CALLS`), the only code that reads it. One level: the functions listed are the route.
    Row A38 step 8's guard (c) is the same audit of its own names (``flags``: `STEP8_FLAGS`; ``chat_calls``:
    `STEP8_CHAT_CALLS`, the chat route and the task reading)."""
    import ast

    files, ok = {}, True
    for rel, names in (ask_route or ASK_ROUTE).items():
        path = Path(root) / rel
        src = path.read_text(encoding="utf-8")
        spans: list[tuple[int, int, str, ast.AST]] = []

        def visit(node, prefix: str) -> None:
            for child in ast.iter_child_nodes(node):
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    spans.append((child.lineno, child.end_lineno, f"{prefix}{child.name}", child))
                    visit(child, f"{prefix}{child.name}.")
                elif isinstance(child, ast.ClassDef):
                    visit(child, f"{prefix}{child.name}.")
                else:
                    visit(child, prefix)

        visit(ast.parse(src), "")

        def where(n: int) -> str:
            inside = [s for s in spans if s[0] <= n <= s[1]]
            return max(inside, key=lambda s: s[0])[2] if inside else "<module>"

        lines = [{"line": n, "text": text.strip(), "in": where(n)}
                 for n, text in enumerate(src.splitlines(), 1) if any(flag in text for flag in flags)]
        named = sorted({ln["in"] for ln in lines})
        defined = {q: node for _, _, q, node in spans}
        missing = [q for q in names if q not in defined]
        reads = [q for q in names if any(w == q or w.startswith(f"{q}.") for w in named)]
        calls = {}
        for q in names:
            if q in defined:
                called = {c.func.attr if isinstance(c.func, ast.Attribute) else getattr(c.func, "id", None)
                          for c in ast.walk(defined[q]) if isinstance(c, ast.Call)}
                hit = sorted(c for c in called if c in chat_calls)
                if hit:
                    calls[q] = hit
        good = not missing and not reads and not calls
        ok = ok and good
        files[rel] = {"sha256": BG.sha256_file(path), "lines": lines, "named_in": named, "ask_route": list(names),
                      "missing": missing, "ask_route_reads_it": reads, "ask_route_calls_chat": calls, "ok": good}
    return {"what": f"every line naming {' or '.join(flags)}, the function each falls in, and the ask route's own "
                    "functions: none may name it or call the chat route", "files": files, "ok": ok}


def pair_inputs(mode: str, *, ref_paths, ref_records, step6_path, step6_records, step4_runs, step4_records, n_boot: int,
                seed: int, validated_path) -> tuple:
    """What rows A38 step 7's and step 8's pairings read besides their own arm, with every refusal of theirs:
    `mc_alt` as validated blind in ``validated_path``, step 6's arm, the reference and base rebuilt as ``--mode
    ref-pair`` rebuilds them (`ref_pair_with_items`) by this file's official scorer, their MC records (`mc_records`)
    and step 6's routes (`step6_routes`). Returns ``(official, read, recs, rec_checks, routes6, scorer, validated)``."""
    p = Path(validated_path)
    validated = (json.loads(p.read_text(encoding="utf-8")).get("validation") or {}) if p.is_file() else {}
    if validated.get("mc_alt_sha256") != mc_alt_fingerprint():
        raise SystemExit(f"--mode {mode} refused: the bars are read on mc_alt as validated blind in {validated_path} "
                         f"({validated.get('mc_alt_sha256')}), and this file's mc_alt is {mc_alt_fingerprint()}")
    official, read = ref_pair_with_items(ref_paths, step6_path=step6_path, step4_runs=step4_runs,
                                         step4_records=step4_records, ref_records=ref_records, n_boot=n_boot, seed=seed)
    here = scorer_fingerprint()
    if official["checks"]["scorer_sha256"] != here:
        raise SystemExit(f"--mode {mode} refused: step 6, the reference and base were scored by "
                         f"{official['checks']['scorer_sha256']} and this file's official extractor is {here}")
    recs, rec_checks = mc_records(read, ref_records=ref_records, step6_records=step6_records, step4_records=step4_records)
    routes6 = step6_routes(step6_path=step6_path, step4_records=step4_records, step6_records=step6_records)
    return official, read, recs, rec_checks, routes6, here, validated


def pair_cells(official: dict, read: dict, recs: dict, mine: dict, *, arm: str, arms: tuple, pairs: tuple, arm_key: str,
               n_boot: int, seed: int) -> tuple:
    """Rows A38 step 7's and step 8's numbers: ``arm`` (``mine``, `arm_vs_step6`'s reading of it) beside the other
    ``arms`` item by item, per task and then pooled (all five, GSM8K and HumanEval, the MC three), each arm's
    accuracy under the official extractor and under `mc_alt` with ``pairs``' differences, over the items all of them
    answered; ``arm_key`` holds the arm's own rows read as any arm's (`arm_cell`). Returns ``(tasks, out_tasks,
    pooled, complete)``."""
    tasks = [t for t in official["pooled"]["tasks"] if t in mine["scores"]]
    pools = {name: ({a: {} for a in arms}, {a: {} for a in arms}) for name in ("all", "generated", "mc")}
    out_tasks: dict = {}
    for task in tasks:
        common = [i for i in read["common"][task] if i in mine["scores"][task]]
        scores = {arm: mine["scores"][task], **read["scores"][task]}
        cell: dict = {"n_paired": len(common), "official": acc_and_pairs(scores, common, n_boot=n_boot, seed=seed,
                                                                         pairs=pairs)}
        if task in MC_TASKS:
            rows = {a: {i: mc_alt_scored((mine["records"] if a == arm else recs[a])[task][i]) for i in common}
                    for a in arms}
            alt = {a: {i: r["correct_alt"] for i, r in rows[a].items()} for a in arms}
            cell.update(extractor="mc_alt", alt=acc_and_pairs(alt, common, n_boot=n_boot, seed=seed, pairs=pairs),
                        changed={a: moved(list(rows[a].values())) for a in arms})
        else:
            alt = scores
            cell.update(extractor="official (not multiple choice: unchanged)", alt=cell["official"])
        keep = set(common)
        cell[arm_key] = arm_cell([r for r in mine["rows"][task] if r["id"] in keep], product=True, n_boot=n_boot,
                                 seed=seed)
        cell["complete"] = len(common) == SIZES[task] and all(len(s) == SIZES[task] for s in scores.values())
        out_tasks[task] = cell
        for name in ("all",) + (("generated",) if task in STEP7_GENERATED else ()) + (("mc",) if task in MC_TASKS else ()):
            for a in arms:
                pools[name][0][a].update({f"{task}/{i}": scores[a][i] for i in common})
                pools[name][1][a].update({f"{task}/{i}": alt[a][i] for i in common})
    member = {"all": TASKS, "generated": STEP7_GENERATED, "mc": MC_TASKS}
    pooled = {}
    for name, (off, alt) in pools.items():
        keys = list(off[arm])
        pooled[name] = {"tasks": [t for t in tasks if t in member[name]], "n_paired": len(keys),
                        "official": acc_and_pairs(off, keys, n_boot=n_boot, seed=seed, pairs=pairs),
                        "alt": acc_and_pairs(alt, keys, n_boot=n_boot, seed=seed, pairs=pairs)}
    complete = tasks == list(TASKS) and all(c["complete"] for c in out_tasks.values())
    return tasks, out_tasks, pooled, complete


def step7_pair(plain_paths, plain_records, *, ref_paths, ref_records, step6_path, step6_records, step4_runs,
               step4_records, n_boot: int, seed: int, validated_path=MC_ALT_VALIDATED) -> dict:
    """Row A38 step 7's artefact: the plain arm item by item against step 6's arm and the reference, and base.

    Step 6's arm and the reference are rebuilt exactly as ``--mode ref-pair`` rebuilds them, with all its refusals
    (`ref_pair_with_items`), and their MC replies read as ``--mode ref-pair --mc-alt`` reads them (`mc_records`);
    the plain arm is read with its own refusals (`step7_plain`). Per task, then pooled (all five, GSM8K and
    HumanEval, the MC three): each arm's accuracy under the official extractor and under `mc_alt` (GSM8K and
    HumanEval are the same under both) with 95 % bootstrap intervals, and `STEP7_PAIRS`' paired differences with
    theirs, over the items all four answered. The bars are fields (`step7_bars`), read on `mc_alt` -- refused
    unless it is the extractor validated blind in ``validated_path`` -- and the official reading of them is
    reported beside. The third guard is read here too (`ask_route_audit`)."""
    official, read, recs, rec_checks, routes6, here, validated = pair_inputs(
        "step7-pair", ref_paths=ref_paths, ref_records=ref_records, step6_path=step6_path, step6_records=step6_records,
        step4_runs=step4_runs, step4_records=step4_records, n_boot=n_boot, seed=seed, validated_path=validated_path)
    plain = step7_plain(plain_paths, plain_records, read, routes6, step4_runs=step4_runs, scorer=here)
    tasks, out_tasks, pooled, complete = pair_cells(official, read, recs, plain, arm=PLAIN_BUDGETED, arms=STEP7_ARMS,
                                                    pairs=STEP7_PAIRS, arm_key="plain_arm", n_boot=n_boot, seed=seed)
    bars_alt = step7_bars(out_tasks, pooled, complete=complete, reading="alt")
    bars_official = step7_bars(out_tasks, pooled, complete=complete, reading="official")
    audit = ask_route_audit()
    return {"script": "scripts/bench_product.py", "row": STEP7_ROW, "mode": "step7-pair", "question": STEP7_QUESTION,
            "pre_registration": STEP7_PRE_REGISTRATION, "git_head": BG.git_head(),
            "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "config": {"seed": seed, "boot": n_boot},
            "reading": "The bars are read on mc_alt, the second MC extractor validated blind (extractor.validated_in "
                       "holds its agreement with the blind reader); the official extractor's reading of the same bars is "
                       "reported beside them (bars_official) and gates nothing. GSM8K and HumanEval read the same under "
                       "both.",
            "arms_what": {PLAIN_BUDGETED: ARM_WHAT[PLAIN_BUDGETED], BUDGETED: STEP6_ARM_WHAT,
                          REF_THINK: ARM_WHAT[REF_THINK], BASE: ARM_WHAT[BASE]},
            "extractor": {"name": "mc_alt (bench_product.mc_alt_rule)", "rules": MC_ALT_SCORING,
                          "sha256": mc_alt_fingerprint(), "official": SCORING["mc"], "official_sha256": here,
                          "validated_in": {"path": str(validated_path), "sha256": BG.sha256_file(validated_path),
                                           "mc_alt_sha256": validated.get("mc_alt_sha256"),
                                           "agreement": (validated.get("all") or {}).get("mc_alt")}},
            "sources": {**official["sources"], "step6_records": rec_checks["step6_records"],
                        "plain_runs": plain["checks"]["runs"], "plain_records": plain["checks"]["records"]},
            "checks": {"pair": official["checks"], "records": rec_checks, "plain": plain["checks"]},
            "tasks": out_tasks, "pooled": pooled, "complete": complete,
            "bars": bars_alt, "bars_official": bars_official,
            "guards": {"ask_route_never_reads_the_flag": audit,
                       "recalled_turn_byte_identical": "tests/test_a38_step7.py (a chat turn that shows an entry is "
                                                       "handed the same messages with the flag on and off)",
                       "long_answers": "configs/a38-step7-guards.json -> docs/log/a38-step7-long.json: "
                                       "verdict.on.not_cut (>= 0.95 per cell and pooled) and verdict.on.first_byte "
                                       "(<= 3.0 s on every long turn)",
                       "no_invented_memory": "configs/a38-step7-guards.json -> docs/log/a38-step7-probe.json, "
                                             "blind-judged on docs/plan/a38-step7-rubric.md: judged.guard.passes (OFF on "
                                             "the plain arm no higher than on step 6's)"},
            "verdict": {"bars_pass": bars_alt["passes"], "complete": complete, "read_on": "mc_alt",
                        "ask_route_guard_ok": audit["ok"],
                        "ships_if": "bars 1-3 pass and every guard holds: the two read in their own artefacts (long "
                                    "answers, no invented memory), the recalled-turn test, and the ask-route audit "
                                    "above"},
            "floors": {task: {"random_guess": GUESS_FLOOR[task],
                              BASE: {"official": c["official"]["acc"][BASE]["value"],
                                     "alt": c["alt"]["acc"][BASE]["value"]}} for task, c in out_tasks.items()},
            "ceiling": {task: {REF_THINK: {"official": c["official"]["acc"][REF_THINK]["value"],
                                           "alt": c["alt"]["acc"][REF_THINK]["value"]}} for task, c in out_tasks.items()},
            "ceiling_note": "plain Qwen3 thinking under the same budget, with none of the product's layers: the model the "
                            "product runs on, at its own best on these items, and what bar 2 reads",
            "scoring": SCORING, "leak": {**LEAK, "reader_training_sources": manifest_sources()}}


def render_step7_md(report: dict) -> str:
    """The step 7 artefact as tables: accuracy per task and pool under both readings, the paired differences the
    bars read (on `mc_alt`), the bars, and the checks."""
    names = {PLAIN_BUDGETED: "plain", BUDGETED: "step 6", REF_THINK: "reference", BASE: "base"}
    cells = list(report["tasks"].items()) + [(f"pool, {name}", report["pooled"][name])
                                             for name in ("all", "generated", "mc") if report["pooled"][name]["n_paired"]]
    lines = ["# A38 step 7 — the plain chat prompt on the thinking line", "",
             f"git `{(report.get('git_head') or '?')[:12]}`, seed {report['config']['seed']}, {report['config']['boot']} "
             f"bootstrap draws. {report['reading']}", "",
             "Accuracy with its 95 % bootstrap interval over the items all four arms answered, `mc_alt` (official in "
             "brackets where it differs). `plain` = step 6's arm with the plain prompt when nothing is recalled; "
             "`step 6` = the product arm as step 6 scored it; `reference` = plain Qwen3 thinking under the same budget; "
             "`base` = plain Qwen3 without thinking.", "",
             "| cell | n | " + " | ".join(names[a] for a in STEP7_ARMS) + " |", "|---|---|" + "---|" * len(STEP7_ARMS)]
    for name, cell in cells:
        cols = []
        for arm in STEP7_ARMS:
            a, o = cell["alt"]["acc"][arm], cell["official"]["acc"][arm]
            cols.append(_fmt(a) + ("" if o.get("value") == a.get("value") else f" ({o['value']:.3f})"))
        lines.append(f"| {name} | {cell['n_paired']} | " + " | ".join(cols) + " |")
    lines += ["", "Paired differences on `mc_alt`, over the same items:", "",
              "| cell | " + " | ".join(f"{names[a]} - {names[b]}" for a, b in STEP7_PAIRS) + " |",
              "|---|" + "---|" * len(STEP7_PAIRS)]
    for name, cell in cells:
        lines.append(f"| {name} | " + " | ".join(_diff(cell["alt"]["paired"][f"{a} - {b}"]) for a, b in STEP7_PAIRS)
                     + " |")
    b, o = report["bars"], report["bars_official"]
    one, two, three = b["bar_1_gsm8k_humaneval"], b["bar_2_pool_vs_reference"], b["bar_3_no_task_below_step6"]
    lines += ["", f"**Bars, on `mc_alt` (complete: {report['complete']}):**", "",
              f"1. {one['rule']}: {_diff(one['minus_step6'])}, passes = {one['passes']}.",
              f"2. {two['rule']}: plain {_num(two['plain'])} against {_num(two['reference'])} - {STEP7_REF_MARGIN} = "
              f"{_num(two['threshold'])} ({_diff(two['minus_reference'])}), passes = {two['passes']}.",
              f"3. {three['rule']}: " + ", ".join(f"{t} {_num(r['value'], sign=True)}" for t, r in three["tasks"].items())
              + f", passes = {three['passes']}.", "",
              f"**All three pass: {b['passes']}.** On the official extractor, reported only: bar 1 {o['bar_1_gsm8k_humaneval']['passes']}, "
              f"bar 2 {o['bar_2_pool_vs_reference']['passes']}, bar 3 {o['bar_3_no_task_below_step6']['passes']}, all "
              f"{o['passes']}.", ""]
    plain = report["checks"]["plain"]
    audit = report["guards"]["ask_route_never_reads_the_flag"]
    lines += [f"- The plain arm: {plain['n_rows']} items, every one routed as step 6 recorded and asked plainly "
              f"({len(plain['errored'])} raised: {', '.join(plain['errored']) or 'none'}).",
              "- Per task, asked plainly / blocks closed by the budget / answers cut: " + "; ".join(
                  f"{t} {c['plain_arm'].get('questions_plain')} / {c['plain_arm'].get('think_forced')} / "
                  f"{c['plain_arm']['cut']}" for t, c in report["tasks"].items()) + ".",
              f"- The ask route never reads the flag (the third guard, read off the code): {audit['ok']}. Where it is "
              "named: " + "; ".join(f"{rel.rsplit('/', 1)[-1]} {', '.join(f['named_in'])}"
                                    for rel, f in audit["files"].items()) + ".",
              "- The other guards are read in their own artefacts: " + "; ".join(
                  f"{k}: {v}" for k, v in report["guards"].items() if isinstance(v, str)) + ".",
              "- Floors: a random guess and base, per task; the ceiling is the reference.", ""]
    return "\n".join(lines) + "\n"


def _num(value, *, sign: bool = False) -> str:
    return "-" if value is None else (f"{value:+.3f}" if sign else f"{value:.3f}")


# --------------------------------------------------------------------------------------
# Row A38 step 8: no system message on a task turn that recalls nothing (--arms product-v2-think-budget-nosys,
# --mode step8-pair)
# --------------------------------------------------------------------------------------

STEP8_ROW = "A38 step 8"
STEP8_QUESTION = ("with thinking on under step 6's budget, does a task turn that recalls nothing, asked with no system "
                  "message as plain Qwen3 is asked, reach plain Qwen3 thinking under the same budget on step 6's 1,164 "
                  "items, and gain on GSM8K and HumanEval over step 6's arm?")
STEP8_PRE_REGISTRATION = ("docs/plan/endgame.md, 'A38 step 8, pre-registered 2026-10-04 before any code: no system "
                          "message on a task turn that recalls nothing'")
STEP8_BARS_IN = "scripts/bench_product.py --mode step8-pair, into docs/log/a38-step8.json"
STEP8_ARMS = (NOSYS_BUDGETED, BUDGETED, REF_THINK, BASE)
STEP8_PAIRS = ((NOSYS_BUDGETED, BUDGETED), (NOSYS_BUDGETED, REF_THINK), (NOSYS_BUDGETED, BASE), (BUDGETED, REF_THINK))
# Step 8's three bars are step 7's three numbers (STEP7_REF_MARGIN, STEP7_GAIN, STEP7_TASK_LOSS), registered in another
# order: (1) the pool against the reference, (2) GSM8K and HumanEval against step 6, (3) no task below step 6.
# Guard (c), A1-A3 unchanged: the ask route names neither setting and calls nothing that reads them (`ask_route_audit`).
STEP8_FLAGS = ("no_system_on_tasks", "no_system_when_empty")
STEP8_CHAT_CALLS = CHAT_ROUTE_CALLS + ("task_turn", "about_the_assistant", "_whole_turn")


def step8_task_plan(items: dict, *, rule: str = STEP7_RULE, product=None) -> dict:
    """Before the model loads: is every item a task turn, asked with exactly the reference arm's prompt? Each item's
    prompt as a new user's first turn through the stub product (`eval_routing.stub_mind`: the product's own routing
    and bridge code over a hashing encoder and a function for a model, as A41's gates read the items) under A41
    ``rule`` with `Mind.no_system_on_tasks` on. It must go to the chat route as one call, read as a task
    (``last_turn["task_turn"]``, `system.task_turn`), and hand the model ``[{"role": "user", "content": prompt}]``,
    the message list `base_chat_text` renders for the reference, counted once in `TextBridge.n_no_system`. Refused
    (SystemExit) otherwise. ``product`` stands in for the stub (a test's mutant)."""
    import eval_routing as ER

    from jepa.mind.system import CHAT

    mind = product if product is not None else ER.stub_mind(whole_turn=rule)
    mind.no_system_on_tasks = True
    seen: list = []
    mind.bridge.generate_fn = lambda messages: seen.append(messages) or ER.STUB_REPLY
    counts: dict[str, int] = {}
    problems: list[str] = []
    for its in items.values():
        for it in its:
            seen.clear()
            before = mind.bridge.n_no_system
            got = ER.run_turn(mind, it.prompt)
            reading = mind.last_turn.get("task_turn")
            if got["routes"] != [CHAT] or len(seen) != 1:
                problems.append(f"{it.id}: routed {got['routes']} in {len(seen)} model calls, not one chat call")
            elif reading is None:
                problems.append(f"{it.id}: not read as a task turn, so it would keep its system message")
            elif seen[0] != [{"role": "user", "content": it.prompt}] or mind.bridge.n_no_system - before != 1:
                problems.append(f"{it.id}: the model was not handed the reference arm's message list")
            else:
                counts[reading] = counts.get(reading, 0) + 1
    if problems:
        raise SystemExit(f"{NOSYS_BUDGETED} refused before the model loads, {len(problems)} problems:\n  "
                         + "\n  ".join(problems[:20]))
    return {"rule": rule, "n_items": sum(counts.values()), "task_turn": counts,
            "what": "every item, a first turn through the stub product with the flag on, read as a task and handed the "
                    "reference arm's message list (the user's turn alone, no system message)"}


def step8_assertion(expected: dict, ledger: dict):
    """Row A38 step 8's check of every record before it is kept (`run_arm_task`'s ``check``), as step 7's
    (`arm_assertion`) with the flag's own counter: routed exactly as step 6 recorded, and asked with no system
    message (``no_system``, `TextBridge.n_no_system`, at least 1)."""
    return arm_assertion(expected, ledger, field="no_system",
                         unasked="its chat prompt carried a system message (no_system 0): a benchmark item is a task "
                                 "turn that recalls nothing, so the flag did not act and the arm would be step 6's "
                                 "under another name")


def step8_recheck(results: dict, expected: dict, ledger: dict) -> list[str]:
    """A resumed run's rows read by `step8_assertion`, as `step7_recheck` reads step 7's."""
    return arm_recheck(results, NOSYS_BUDGETED, step8_assertion(expected, ledger))


def step8_arm(paths, records_path, read: dict, routes6: dict, *, step4_runs, scorer: str) -> dict:
    """The no-system arm as its runs and records hold it, with `step7_plain`'s refusals (`arm_vs_step6`): step 8's
    spec, read back as the flag on and the plain prompt off with step 6's thinking, budget, caps and routing, and every
    row routed as step 6 recorded and asked with no system message."""
    want_read = {"no_system_on_tasks": True, "plain_when_empty": False, "think": True,
                 "think_budget": THINK_BUDGET_TOKENS, "whole_turn": STEP7_RULE, LOOP_STOP_ATTR: False,
                 "chat_max_new_tokens": V2_CHAT_MAX_NEW_TOKENS, "history_tokens": V2_HISTORY_TOKENS}
    return arm_vs_step6(paths, records_path, read, routes6, arm=NOSYS_BUDGETED, row="step 8", want_read=want_read,
                        field="no_system", unasked="asked with a system message",
                        asked_key="asked_with_no_system", mode="step8-pair", step4_runs=step4_runs, scorer=scorer)


def step8_bars(tasks: dict, pooled: dict, *, complete: bool, reading: str, arm: str = NOSYS_BUDGETED) -> dict:
    """Step 8's registered bars on one reading of the MC replies (``alt``: `mc_alt`, which they are read on;
    ``official``: reported beside), each a field, read on the point to 1e-9 with the paired 95 % interval beside it:
    1. pooled over all five: no-system >= the reference - 0.01;
    2. GSM8K and HumanEval pooled: no-system - step 6 >= +0.03, and the paired lower bound above 0;
    3. per task: no-system no more than 0.03 below step 6.
    ``passes`` is None unless the pairing is complete, so a stopped run's pairing reads as no verdict. ``arm`` is the
    no-system arm read: step 8's, or row A38 step 9's splice (`step9_splice`), whose bars are step 8's."""
    vs6, vsref = f"{arm} - {BUDGETED}", f"{arm} - {REF_THINK}"
    gen, pool = pooled["generated"], pooled["all"]
    d1, d2 = pool[reading]["paired"][vsref], gen[reading]["paired"][vs6]
    ref = pool[reading]["acc"][REF_THINK]["value"]
    one = {"rule": f"pooled over all five: {arm} >= {REF_THINK} - {STEP7_REF_MARGIN}, on the point",
           "nosys": pool[reading]["acc"][arm]["value"], "reference": ref,
           "threshold": None if ref is None else ref - STEP7_REF_MARGIN, "minus_reference": d1,
           "passes": None if d1.get("value") is None else bool(d1["value"] >= -STEP7_REF_MARGIN - 1e-9)}
    two = {"rule": f"{' and '.join(STEP7_GENERATED)} pooled: {arm} - {BUDGETED} >= +{STEP7_GAIN} with the paired 95 % "
                   "lower bound > 0",
           "tasks": gen["tasks"], "nosys": gen[reading]["acc"][arm]["value"],
           "step6": gen[reading]["acc"][BUDGETED]["value"], "minus_step6": d2,
           "passes": None if d2.get("value") is None else bool(d2["value"] >= STEP7_GAIN - 1e-9 and d2["lo"] > 0.0)}
    per = {}
    for task, cell in tasks.items():
        d = cell[reading]["paired"][vs6]
        per[task] = {"value": d.get("value"), "lo": d.get("lo"), "hi": d.get("hi"), "n": d.get("n"),
                     "passes": None if d.get("value") is None else bool(d["value"] >= -STEP7_TASK_LOSS - 1e-9)}
    missing = [t for t in TASKS if t not in per]
    three = {"rule": f"no task with {arm} below {BUDGETED} by more than {STEP7_TASK_LOSS}, on the point",
             "tasks": per, "tasks_missing": missing,
             "passes": (None if missing or any(r["passes"] is None for r in per.values())
                        else all(r["passes"] for r in per.values()))}
    got = [one["passes"], two["passes"], three["passes"]]
    return {"reading": reading, "complete": complete, "bar_1_pool_vs_reference": one, "bar_2_gsm8k_humaneval": two,
            "bar_3_no_task_below_step6": three,
            "passes": (all(got) if complete and all(g is not None for g in got) else None)}


def step8_pair(nosys_paths, nosys_records, *, ref_paths, ref_records, step6_path, step6_records, step4_runs,
               step4_records, n_boot: int, seed: int, validated_path=MC_ALT_VALIDATED) -> dict:
    """Row A38 step 8's artefact: the no-system arm item by item against step 6's arm, the reference and base, read
    exactly as step 7's (`pair_inputs`, `pair_cells`, with every refusal of theirs), with step 8's bars
    (`step8_bars`) on `mc_alt` and the official reading beside, and guard (c) read off the code (`ask_route_audit` of
    step 8's names). The other guards and the causal control are read in their own artefacts, named here."""
    official, read, recs, rec_checks, routes6, here, validated = pair_inputs(
        "step8-pair", ref_paths=ref_paths, ref_records=ref_records, step6_path=step6_path, step6_records=step6_records,
        step4_runs=step4_runs, step4_records=step4_records, n_boot=n_boot, seed=seed, validated_path=validated_path)
    mine = step8_arm(nosys_paths, nosys_records, read, routes6, step4_runs=step4_runs, scorer=here)
    tasks, out_tasks, pooled, complete = pair_cells(official, read, recs, mine, arm=NOSYS_BUDGETED, arms=STEP8_ARMS,
                                                    pairs=STEP8_PAIRS, arm_key="nosys_arm", n_boot=n_boot, seed=seed)
    bars_alt = step8_bars(out_tasks, pooled, complete=complete, reading="alt")
    bars_official = step8_bars(out_tasks, pooled, complete=complete, reading="official")
    audit = ask_route_audit(flags=STEP8_FLAGS, chat_calls=STEP8_CHAT_CALLS)
    return {"script": "scripts/bench_product.py", "row": STEP8_ROW, "mode": "step8-pair", "question": STEP8_QUESTION,
            "pre_registration": STEP8_PRE_REGISTRATION, "git_head": BG.git_head(),
            "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "config": {"seed": seed, "boot": n_boot},
            "reading": "The bars are read on mc_alt, the second MC extractor validated blind (extractor.validated_in "
                       "holds its agreement with the blind reader); the official extractor's reading of the same bars is "
                       "reported beside them (bars_official) and gates nothing. GSM8K and HumanEval read the same under "
                       "both.",
            "arms_what": {NOSYS_BUDGETED: ARM_WHAT[NOSYS_BUDGETED], BUDGETED: STEP6_ARM_WHAT,
                          REF_THINK: ARM_WHAT[REF_THINK], BASE: ARM_WHAT[BASE]},
            "extractor": {"name": "mc_alt (bench_product.mc_alt_rule)", "rules": MC_ALT_SCORING,
                          "sha256": mc_alt_fingerprint(), "official": SCORING["mc"], "official_sha256": here,
                          "validated_in": {"path": str(validated_path), "sha256": BG.sha256_file(validated_path),
                                           "mc_alt_sha256": validated.get("mc_alt_sha256"),
                                           "agreement": (validated.get("all") or {}).get("mc_alt")}},
            "sources": {**official["sources"], "step6_records": rec_checks["step6_records"],
                        "nosys_runs": mine["checks"]["runs"], "nosys_records": mine["checks"]["records"]},
            "checks": {"pair": official["checks"], "records": rec_checks, "nosys": mine["checks"]},
            "tasks": out_tasks, "pooled": pooled, "complete": complete,
            "bars": bars_alt, "bars_official": bars_official,
            "guards": {"ask_route_never_reads_the_flag": audit,
                       "recalled_turn_byte_identical": "tests/test_a38_step8.py (a chat turn that shows an entry, and "
                                                       "every turn that is not a task, is handed the same messages with "
                                                       "the flag on and off)",
                       "long_answers": "configs/a38-step8-guards.json -> docs/log/a38-step8-long.json: "
                                       "verdict.on.not_cut (>= 0.95 per cell and pooled) and verdict.on.first_byte "
                                       "(<= 3.0 s on every long turn)",
                       "no_invented_memory": "configs/a38-step8-guards.json -> docs/log/a38-step8-probe.json, "
                                             "blind-judged on docs/plan/a38-step7-rubric.md beside step 6's replies: "
                                             "judged.guard.passes (OFF on the no-system arm no higher than on step 6's)",
                       "identity": "configs/a38-step8-guards.json -> docs/log/a38-step8-identity.json: verdict.passes "
                                   "(the identity answered right on >= 9 of 10, every question kept its system "
                                   "message); tests/test_a38_step8.py reads them on the router"},
            "control": "configs/a38-step8-control.json -> docs/log/a38-step8-control.json: the reference's own path "
                       "with the identity line as a system message on step 7's discordant items, against step 7's "
                       "plain-arm replies (reported)",
            "verdict": {"bars_pass": bars_alt["passes"], "complete": complete, "read_on": "mc_alt",
                        "ask_route_guard_ok": audit["ok"],
                        "ships_if": "bars 1-3 pass and every guard holds: the three read in their own artefacts (long "
                                    "answers, no invented memory, identity), the recalled-turn test, and the ask-route "
                                    "audit above"},
            "floors": {task: {"random_guess": GUESS_FLOOR[task],
                              BASE: {"official": c["official"]["acc"][BASE]["value"],
                                     "alt": c["alt"]["acc"][BASE]["value"]}} for task, c in out_tasks.items()},
            "ceiling": {task: {REF_THINK: {"official": c["official"]["acc"][REF_THINK]["value"],
                                           "alt": c["alt"]["acc"][REF_THINK]["value"]}} for task, c in out_tasks.items()},
            "ceiling_note": "plain Qwen3 thinking under the same budget, with none of the product's layers: the model the "
                            "product runs on, at its own best on these items, and what bar 1 reads",
            "scoring": SCORING, "leak": {**LEAK, "reader_training_sources": manifest_sources()}}


def render_step8_md(report: dict) -> str:
    """The step 8 artefact as tables, as `render_step7_md` writes step 7's, with step 8's bars in their order."""
    names = {NOSYS_BUDGETED: "no-system", BUDGETED: "step 6", REF_THINK: "reference", BASE: "base"}
    cells = list(report["tasks"].items()) + [(f"pool, {name}", report["pooled"][name])
                                             for name in ("all", "generated", "mc") if report["pooled"][name]["n_paired"]]
    lines = ["# A38 step 8 — no system message on a task turn that recalls nothing", "",
             f"git `{(report.get('git_head') or '?')[:12]}`, seed {report['config']['seed']}, {report['config']['boot']} "
             f"bootstrap draws. {report['reading']}", "",
             "Accuracy with its 95 % bootstrap interval over the items all four arms answered, `mc_alt` (official in "
             "brackets where it differs). `no-system` = step 6's arm with no system message on a task turn that recalls "
             "nothing; `step 6` = the product arm as step 6 scored it; `reference` = plain Qwen3 thinking under the same "
             "budget; `base` = plain Qwen3 without thinking.", "",
             "| cell | n | " + " | ".join(names[a] for a in STEP8_ARMS) + " |", "|---|---|" + "---|" * len(STEP8_ARMS)]
    for name, cell in cells:
        cols = []
        for arm in STEP8_ARMS:
            a, o = cell["alt"]["acc"][arm], cell["official"]["acc"][arm]
            cols.append(_fmt(a) + ("" if o.get("value") == a.get("value") else f" ({o['value']:.3f})"))
        lines.append(f"| {name} | {cell['n_paired']} | " + " | ".join(cols) + " |")
    lines += ["", "Paired differences on `mc_alt`, over the same items:", "",
              "| cell | " + " | ".join(f"{names[a]} - {names[b]}" for a, b in STEP8_PAIRS) + " |",
              "|---|" + "---|" * len(STEP8_PAIRS)]
    for name, cell in cells:
        lines.append(f"| {name} | " + " | ".join(_diff(cell["alt"]["paired"][f"{a} - {b}"]) for a, b in STEP8_PAIRS)
                     + " |")
    b, o = report["bars"], report["bars_official"]
    one, two, three = b["bar_1_pool_vs_reference"], b["bar_2_gsm8k_humaneval"], b["bar_3_no_task_below_step6"]
    lines += ["", f"**Bars, on `mc_alt` (complete: {report['complete']}):**", "",
              f"1. {one['rule']}: no-system {_num(one['nosys'])} against {_num(one['reference'])} - {STEP7_REF_MARGIN} = "
              f"{_num(one['threshold'])} ({_diff(one['minus_reference'])}), passes = {one['passes']}.",
              f"2. {two['rule']}: {_diff(two['minus_step6'])}, passes = {two['passes']}.",
              f"3. {three['rule']}: " + ", ".join(f"{t} {_num(r['value'], sign=True)}" for t, r in three["tasks"].items())
              + f", passes = {three['passes']}.", "",
              f"**All three pass: {b['passes']}.** On the official extractor, reported only: bar 1 "
              f"{o['bar_1_pool_vs_reference']['passes']}, bar 2 {o['bar_2_gsm8k_humaneval']['passes']}, bar 3 "
              f"{o['bar_3_no_task_below_step6']['passes']}, all {o['passes']}.", ""]
    mine = report["checks"]["nosys"]
    audit = report["guards"]["ask_route_never_reads_the_flag"]
    lines += [f"- The no-system arm: {mine['n_rows']} items, every one routed as step 6 recorded and asked with no system "
              f"message ({len(mine['errored'])} raised: {', '.join(mine['errored']) or 'none'}).",
              "- Per task, asked with no system message / blocks closed by the budget / answers cut: " + "; ".join(
                  f"{t} {c['nosys_arm'].get('questions_no_system')} / {c['nosys_arm'].get('think_forced')} / "
                  f"{c['nosys_arm']['cut']}" for t, c in report["tasks"].items()) + ".",
              f"- The ask route never reads the flag (guard c, read off the code): {audit['ok']}. Where it is named: "
              + "; ".join(f"{rel.rsplit('/', 1)[-1]} {', '.join(f['named_in'])}" for rel, f in audit["files"].items())
              + ".",
              "- The other guards are read in their own artefacts: " + "; ".join(
                  f"{k}: {v}" for k, v in report["guards"].items() if isinstance(v, str)) + ".",
              f"- The causal control: {report['control']}.",
              "- Floors: a random guess and base, per task; the ceiling is the reference.", ""]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------
# Row A38 step 9: no system message on an impersonal task turn that recalls nothing (--mode step9-plan,
# --mode step9-sample, --mode step9-splice, --mode step9-replay)
# --------------------------------------------------------------------------------------

STEP9_ROW = "A38 step 9"
STEP9_QUESTION = ("with thinking on under step 6's budget, does a task turn that recalls nothing and is not about the "
                  "user, asked with no system message as plain Qwen3 is asked, while a task about the user keeps step "
                  "6's prompt, reach plain Qwen3 thinking under the same budget on step 6's 1,164 items, and gain on "
                  "GSM8K and HumanEval over step 6's arm?")
STEP9_PRE_REGISTRATION = ("docs/plan/endgame.md, 'A38 step 9, pre-registered 2026-10-04 before any code: no system "
                          "message on an impersonal task turn that recalls nothing'")
STEP9C_ROW = "A38 step 9c"
STEP9C_PRE_REGISTRATION = ("docs/plan/endgame.md, 'A38 step 9c, pre-registered 2026-10-05 before any product code, before "
                           "the fresh set exists, and before the rule reads any of step 6's 1,164 items: a wider personal "
                           "reading'")
STEP9_PLAN = "docs/log/a38-step9-plan.json"
STEP9_SAMPLE = "docs/log/a38-step9-sample.json"
STEP9_ARMS = (NOSYS_IMPERSONAL, BUDGETED, REF_THINK, BASE)
STEP9_PAIRS = ((NOSYS_IMPERSONAL, BUDGETED), (NOSYS_IMPERSONAL, REF_THINK), (NOSYS_IMPERSONAL, BASE),
               (BUDGETED, REF_THINK))
# An item's class: not about the user, so asked with no system message ("bare"), or about the user, so asked with
# step 6's prompt ("kept"); and the arm whose record each class takes in the splice, the arm whose inputs it is asked
# with (`step9_task_plan`).
BARE, KEPT = "bare", "kept"
STEP9_SOURCE = {BARE: REF_THINK, KEPT: BUDGETED}
# Step 6 ran on A41 v1.1 (its spec), so a kept item must be handed exactly what step 6's arm was handed there.
STEP6_RULE = WHOLE_TURN_V11
# Step 6's items are step 4's, built at the benchmarks' seed 0.
STEP9_ITEM_SEED = 0
# The sample, as registered: 8 bare items per task against the reference's records, and up to 24 kept items pooled
# over the tasks (all of them if fewer) against step 6's, drawn at seed 0, which the splice draws again (amended
# 2026-10-04, before any reply).
STEP9_SAMPLE_BARE = 8
STEP9_SAMPLE_KEPT = 24
STEP9_SAMPLE_SEED = 0
# The sample's three verdicts (amended 2026-10-04, before any reply, `step9_sample_summary`): every item asked and
# matching; an asked item that differs from its record, which voids the splice; items unasked or raised, resubmitted.
SAMPLE_HELD, SAMPLE_VOID, SAMPLE_UNFINISHED = "held", "void", "unfinished"
# What the arm reads back inside its settings before the sample asks anything (`effective_settings`).
STEP9_READ_BACK = {"no_system_on_tasks": NO_SYSTEM_IMPERSONAL, "plain_when_empty": False, "think": True,
                   "think_budget": THINK_BUDGET_TOKENS, "whole_turn": STEP7_RULE, LOOP_STOP_ATTR: False,
                   "chat_max_new_tokens": V2_CHAT_MAX_NEW_TOKENS, "history_tokens": V2_HISTORY_TOKENS}


def stub_seeing(rule: str, setting, product=None) -> tuple:
    """A stub product (`eval_routing.stub_mind`: the product's routing and bridge code over a hashing encoder and a
    function for a model, as A41's gates read the items) under A41 ``rule`` with `Mind.no_system_on_tasks` at
    ``setting``, and the list every message list its model is handed is appended to. ``product`` stands in for the
    stub (a test's mutant)."""
    import eval_routing as ER

    mind = product if product is not None else ER.stub_mind(whole_turn=rule)
    mind.no_system_on_tasks = setting
    seen: list = []
    mind.bridge.generate_fn = lambda messages: seen.append(messages) or ER.STUB_REPLY
    return mind, seen


def step9_reading(mind, seen: list, prompt: str) -> dict:
    """``prompt`` as a new user's first turn through a stub of `stub_seeing`'s (`eval_routing.run_turn`): its routes,
    every message list the model was handed, the turn's reading (``task_turn``; ``about_user`` under "impersonal";
    ``about_users_people`` and the plan's handed-over ``shapes`` under "impersonal-wide") and how many prompts went with
    no system message (`TextBridge.n_no_system`)."""
    import eval_routing as ER

    from jepa.mind.system import WHOLE_SHAPES

    seen.clear()
    before = mind.bridge.n_no_system
    got = ER.run_turn(mind, prompt)
    return {"routes": [str(r) for r in got["routes"]], "messages": list(seen),
            "task_turn": mind.last_turn.get("task_turn"), "about_user": mind.last_turn.get("about_user"),
            "about_users_people": mind.last_turn.get("about_users_people"),
            "shapes": sorted(set(got["why"]) & set(WHOLE_SHAPES)), "no_system": mind.bridge.n_no_system - before}


def personal_reading(prompt: str, shapes, setting) -> bool:
    """Whether a task turn keeps step 6's prompt under ``setting``, read off the system's own functions rather than the
    turn: about the user (`system.about_the_user`), or under row A38 step 9c's "impersonal-wide" also naming the user's
    own people (`system.about_the_users_people`) where the plan read no handed-over shape (``shapes`` empty)."""
    from jepa.mind.system import about_the_user, about_the_users_people

    if about_the_user(prompt):
        return True
    return setting == NO_SYSTEM_IMPERSONAL_WIDE and not shapes and about_the_users_people(prompt)


def step9_task_plan(items: dict, *, rule: str = STEP7_RULE, step6_rule: str = STEP6_RULE, product=None,
                    step6_product=None, setting: str = NO_SYSTEM_IMPERSONAL) -> dict:
    """Row A38 step 9's plan, before any model. Each item's prompt is a new user's first turn through the stub product
    under A41 ``rule`` with the setting at "impersonal" (`stub_seeing`), and must go to the chat route as one call and
    read as a task turn (`system.task_turn`), as step 8's plan required. Then it is ``bare``: not about the user
    (`system.about_the_user`), handed ``[{"role": "user", "content": prompt}]``, the message list `base_chat_text`
    renders for the reference, and counted once in `TextBridge.n_no_system`; or ``kept``: about the user and handed,
    with nothing counted, a system message first and exactly the message list step 6's arm is handed, read off a
    second stub under ``step6_rule`` (A41 v1.1, step 6's) with the setting off. Refused (SystemExit) otherwise.
    ``product`` and ``step6_product`` stand in for the two stubs. Returns per task each item's class and reading, in
    the items' order, and the counts each way. ``setting`` "impersonal-wide" is row A38 step 9c's plan: the same, the
    personal reading `personal_reading`'s, and the turn's own two readings checked against it."""
    from jepa.mind.system import CHAT

    if setting not in NO_SYSTEM_SETTINGS:
        raise ValueError(f"the plan reads {NO_SYSTEM_SETTINGS}, got {setting!r}")
    mind, seen = stub_seeing(rule, setting, product)
    step6, seen6 = stub_seeing(step6_rule, False, step6_product)
    classes: dict = {}
    counts: dict = {}
    problems: list[str] = []
    for task, its in items.items():
        rows = classes.setdefault(task, [])
        cell = counts.setdefault(task, {"n": 0, BARE: 0, KEPT: 0, "task_turn": {}})
        for it in its:
            got = step9_reading(mind, seen, it.prompt)
            reading, cls = got["task_turn"], None
            about = (got["about_user"] if setting == NO_SYSTEM_IMPERSONAL or got["about_user"] is None
                     else bool(got["about_user"] or got["about_users_people"]))
            want = personal_reading(it.prompt, got["shapes"], setting)
            if got["routes"] != [CHAT] or len(got["messages"]) != 1:
                problems.append(f"{it.id}: routed {got['routes']} in {len(got['messages'])} model calls, not one chat "
                                "call")
            elif reading is None:
                problems.append(f"{it.id}: not read as a task turn, so it would keep its system message")
            elif about is None or about != want:
                problems.append(f"{it.id}: the turn read about the user {about!r} and the system's functions read "
                                f"{want!r} under {setting!r}")
            elif not about:
                if got["messages"][0] != [{"role": "user", "content": it.prompt}] or got["no_system"] != 1:
                    problems.append(f"{it.id}: not about the user, and the model was not handed the reference arm's "
                                    "message list")
                else:
                    cls = BARE
            else:
                then = step9_reading(step6, seen6, it.prompt)
                if (got["no_system"] != 0 or then["messages"] != got["messages"]
                        or got["messages"][0][0].get("role") != "system"):
                    problems.append(f"{it.id}: about the user, and the model was not handed step 6's message list")
                else:
                    cls = KEPT
            if cls is not None:
                # Row A38 step 9c's plan alone records which reading kept an item (step 9's classes hash unchanged).
                rows.append({"id": it.id, "class": cls, "task_turn": reading,
                             **({"people": bool(got["about_users_people"])} if setting == NO_SYSTEM_IMPERSONAL_WIDE
                                else {})})
                cell["n"] += 1
                cell[cls] += 1
                cell["task_turn"][reading] = cell["task_turn"].get(reading, 0) + 1
    arm = NOSYS_WIDE if setting == NO_SYSTEM_IMPERSONAL_WIDE else NOSYS_IMPERSONAL
    if problems:
        raise SystemExit(f"{arm} refused before the model loads, {len(problems)} problems:\n  "
                         + "\n  ".join(problems[:20]))
    pool = {k: sum(c[k] for c in counts.values()) for k in ("n", BARE, KEPT)}
    return {"rule": rule, "step6_rule": step6_rule, "setting": setting, "classes": classes,
            "counts": {**counts, "pool": pool},
            "what": f"every item a first turn through the stub product with the setting at {setting!r}: a task turn, "
                    "then bare (not about the user, handed the reference arm's message list, no system message) or "
                    "kept (about the user" + (", or naming the user's own people with no handed-over shape"
                                              if setting == NO_SYSTEM_IMPERSONAL_WIDE else "")
                    + ", handed step 6's message list under step 6's rule)"}


def step9_reading_fingerprint() -> str:
    """sha256 over what decides an item's class besides the routing: `system.task_turn`, `system.about_the_user` and
    the readings they call, with the lists and the expression they read, and A41 v1.2's own fingerprint."""
    import jepa.mind.system as S

    parts = {"sources": [inspect.getsource(f) for f in (S.task_turn, S.about_the_user, S.about_the_assistant,
                                                         S.is_request, S.words)],
             "lists": {name: sorted(getattr(S, name)) for name in ("FIRST_PERSON", "MEMORY_VERBS", "REQUEST_LEAD",
                                                                   "REQUEST_VERBS")},
             "about_assistant": S._ABOUT_ASSISTANT.pattern, "whole_turn": S.whole_turn_fingerprint(STEP7_RULE),
             "setting": NO_SYSTEM_IMPERSONAL}
    return _sha(json.dumps(parts, sort_keys=True))


def step9c_reading_fingerprint() -> str:
    """Row A38 step 9c's: step 9's (`step9_reading_fingerprint`) and what its wider reading adds, the function, its
    lists and expression, the shapes that gate it and `personal_reading`, which the plan checks turns against."""
    import jepa.mind.system as S

    parts = {"step9": step9_reading_fingerprint(),
             "sources": [inspect.getsource(f) for f in (S.about_the_users_people, personal_reading)],
             "lists": {"KIN_NAMES": sorted(S.KIN_NAMES), "NAME_DETERMINERS": sorted(S.NAME_DETERMINERS),
                       "HOUSEHOLD_ROLES": list(S.HOUSEHOLD_ROLES), "WHOLE_SHAPES": list(S.WHOLE_SHAPES)},
             "household": S._HOUSEHOLD.pattern, "token": S._NAME_TOKEN.pattern, "setting": NO_SYSTEM_IMPERSONAL_WIDE}
    return _sha(json.dumps(parts, sort_keys=True))


def step9_items(rows_cache) -> tuple[dict, dict]:
    """Step 6's items, built by `build_items` at step 4's seed: through `datasets` where it is installed (the laptop)
    and from the rows API's cache where it is not (the VPS), as `a38_step6.load_items` reads them, refused unless they
    are A38 step 1's (`eval_routing.bench_items`' check). Returns the items and where they came from."""
    import eval_routing as ER

    items, meta = ER.bench_items(fetch=True, cache=ROOT / rows_cache, seed=STEP9_ITEM_SEED, tasks=list(TASKS))
    if meta.get("step1_problems"):
        raise SystemExit("these are not A38 step 1's items:\n  " + "\n  ".join(meta["step1_problems"]))
    return items, {"source": meta.get("source"), "seed": STEP9_ITEM_SEED}


def step9_plan(items: dict, *, step6: dict, ref: dict, source: dict | None = None, product=None,
               step6_product=None, setting: str = NO_SYSTEM_IMPERSONAL) -> dict:
    """``--mode step9-plan``'s artefact. Refused (SystemExit) unless every item is the question step 6 and the
    reference asked -- its prompt's sha256 against step 4's record of it (``step6``, `step6_routes`, whose routes must
    be the chat route alone) and against the reference's record (``ref``) -- then every item classified
    (`step9_task_plan`). ``classes_sha256`` is what the sample and the splice match the plan by. ``setting``
    "impersonal-wide" writes row A38 step 9c's plan (`scripts/a38_step9c.py --mode plan`) in the same form."""
    problems: list[str] = []
    for task, its in items.items():
        for it in its:
            mine = _sha(it.prompt)
            want, rec = step6.get((task, it.id)), ref.get((task, it.id))
            if want is None or want.get("prompt_sha256") != mine:
                problems.append(f"{it.id}: not a question step 6 asked")
            elif list(want.get("routes") or []) != ["chat"]:
                problems.append(f"{it.id}: step 6 recorded routes {want.get('routes')}, not the chat route alone")
            if rec is None or rec.get("prompt_sha256") != mine:
                problems.append(f"{it.id}: not a question the reference asked")
    if problems:
        raise SystemExit(f"--mode step9-plan refused, {len(problems)} problems:\n  " + "\n  ".join(problems[:20]))
    plan = step9_task_plan(items, product=product, step6_product=step6_product, setting=setting)
    n = sum(len(its) for its in items.values())
    wide = setting == NO_SYSTEM_IMPERSONAL_WIDE
    return {"script": "scripts/a38_step9c.py" if wide else "scripts/bench_product.py",
            "row": STEP9C_ROW if wide else STEP9_ROW, "mode": "plan" if wide else "step9-plan",
            "question": STEP9_QUESTION,
            "pre_registration": STEP9C_PRE_REGISTRATION if wide else STEP9_PRE_REGISTRATION, "git_head": BG.git_head(),
            "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "items_source": source,
            "items": {task: {"n": len(its), "ids_sha256": _sha("\n".join(it.id for it in its)),
                             "prompts_sha256": _sha("\n\x00".join(it.prompt for it in its))}
                      for task, its in items.items()},
            "checks": {"prompts_as_step6": n, "routed_chat_by_step6": n, "prompts_as_reference": n},
            "reading_sha256": step9c_reading_fingerprint() if wide else step9_reading_fingerprint(), **plan,
            "classes_sha256": _sha(json.dumps(plan["classes"], sort_keys=True))}


def step9_sample_items(plan: dict, *, seed: int) -> list[dict]:
    """The registered sample, seeded: `STEP9_SAMPLE_BARE` bare items from each task (all of a task's if fewer) and
    `STEP9_SAMPLE_KEPT` kept items pooled over the tasks (all of them if fewer), in the plan's order."""
    picked: set = set()
    for task, rows in plan["classes"].items():
        bare = [r["id"] for r in rows if r["class"] == BARE]
        rng = random.Random(f"{seed}:step9:{BARE}:{task}")
        picked |= {(task, i) for i in (bare if len(bare) <= STEP9_SAMPLE_BARE else rng.sample(bare, STEP9_SAMPLE_BARE))}
    kept = [(task, r["id"]) for task, rows in plan["classes"].items() for r in rows if r["class"] == KEPT]
    rng = random.Random(f"{seed}:step9:{KEPT}")
    picked |= set(kept if len(kept) <= STEP9_SAMPLE_KEPT else rng.sample(kept, STEP9_SAMPLE_KEPT))
    return [{"task": task, "id": r["id"], "class": r["class"]} for task, rows in plan["classes"].items()
            for r in rows if (task, r["id"]) in picked]


def step6_merged_records(*, step6_path, step4_records, step6_records) -> dict:
    """``{(task, id): record}``: A38 step 6's arm as step 6 merged it (`a38_step5.merged`, as `ref_pair_with_items`
    and `mc_records` read it): the re-run's record where step 6 re-ran the item (its artefact's ``fresh``), step 4's
    think record where the reply carried over. A re-run with no record is None."""
    think = _step5().think_records(step4_records)
    step6 = json.loads(Path(step6_path).read_text(encoding="utf-8"))
    fresh = {tuple(k.split(":", 1)) for k in (step6.get("fresh") or {})}
    rerun = arm_records(step6_records, BUDGETED)
    return {key: (rerun.get(key) if key in fresh else rec) for key, rec in think.items()}


def record_hit_limit(rec: dict) -> bool:
    """Whether a record's own generation hit the token limit, by what the record carries: a product record's bridge
    counter (``bridge``, the counters that moved, so a missing ``n_hit_tokens`` is 0), else its ``cut`` flag (the
    reference's, `base_think_generate`: the generation ran out of the call's limit)."""
    counters = rec.get("bridge")
    if isinstance(counters, dict):
        return bool(counters.get("n_hit_tokens"))
    return bool(rec.get("cut"))


def reply_match(product: str, record: str, *, record_hit_limit: bool) -> dict:
    """Is the product's reply the record's, byte for byte, read in the record's own form (`record_form`)? The one
    allowance, as registered and amended 2026-10-04 before any reply: a trailing " [cut]" the product appends when a
    reply reaches the token limit (`written_reply`), which the reference's generation path never writes -- and only
    where the record itself hit the limit (``record_hit_limit``, `record_hit_limit`); elsewhere it is a difference.
    Where the two part, the first differing character and the text around it on both sides."""
    from jepa.mind.bridge import CUT_MARK

    mark = f" {CUT_MARK}"
    exact = record_form(product) == record
    cut = (not exact and record_hit_limit and product.endswith(mark)
           and record_form(product[:-len(mark)]) == record)
    out = {"match": bool(exact or cut), "exact": bool(exact), "cut_suffix": bool(cut), "product_chars": len(product),
           "record_chars": len(record), "product_sha256": _sha(product), "record_sha256": _sha(record)}
    if not out["match"]:
        mine = record_form(product)
        at = next((k for k, (a, b) in enumerate(zip(mine, record)) if a != b), min(len(mine), len(record)))
        out.update(parts_at=at, product_around=mine[max(0, at - 120):at + 120],
                   record_around=record[max(0, at - 120):at + 120])
    return out


def step9_sample_row(s: dict, item, out: dict, record: dict | None, last_turn: dict) -> dict:
    """One sampled item as asked through the arm (`product_turn`'s ``as_written`` output and the turn's reading),
    against the record its class takes (`STEP9_SOURCE`). ``ok`` needs no error, the chat route alone, the prompt
    asked as planned (a bare item with no system message, a kept item with one), the record's prompt the item's, and
    the reply the record's (`reply_match`). The product's reply is kept whole only where it is not."""
    counters = out.get("bridge") or {}
    bare = int(counters.get("n_no_system") or 0)
    row = {"task": s["task"], "id": s["id"], "class": s["class"], "source": STEP9_SOURCE[s["class"]],
           "routes": [str(r) for r in out.get("routes") or []], "no_system": bare,
           "task_turn": last_turn.get("task_turn"), "about_user": last_turn.get("about_user"),
           "asked_as_planned": bare == (1 if s["class"] == BARE else 0),
           "think_forced": bool(counters.get("n_think_forced")), "new_tokens": counters.get("n_new_tokens"),
           "cut": any(bool(v) for k, v in counters.items() if k.startswith("n_hit_")),
           "seconds": round(float(out.get("seconds") or 0.0), 3), "error": out.get("error")}
    if record is None:
        row.update(record_prompt_ok=False, match={"match": False, "why": "no record"})
    else:
        hit = record_hit_limit(record)
        row.update(record_prompt_ok=record.get("prompt_sha256") == _sha(item.prompt), record_cut=record.get("cut"),
                   record_hit_limit=hit,
                   match=reply_match(str(out.get("reply") or ""), str(record.get("reply") or ""), record_hit_limit=hit))
    row["ok"] = bool(not row["error"] and row["routes"] == ["chat"] and row["asked_as_planned"]
                     and row["record_prompt_ok"] and row["match"]["match"])
    if not row["ok"] and not row["error"]:
        row["product_reply"] = str(out.get("reply") or "")
    return row


def step9_sample_summary(state: dict) -> dict:
    """The sample's reading: per class and per task, how many were asked and matched, and its ``verdict``, one of three
    (amended 2026-10-04, before any reply): ``void`` when an item that was asked differs from its record
    (`step9_sample_row`'s ``ok`` False: its reply, its route, its prompt asked otherwise than planned, or a record of
    another question), which voids the splice and requires the 1,164-item run; else ``unfinished`` when items are
    unasked or raised, which is resubmitted and resumes; else ``held``, every item asked and matching. ``ok`` is True
    only when held."""
    keyed = {f"{s['task']}/{s['id']}": state["results"].get(f"{s['task']}/{s['id']}") for s in state["sample"]}
    rows = list(keyed.values())
    done = [r for r in rows if r is not None and not r.get("error")]
    unasked = [k for k, r in keyed.items() if r is None]
    raised = [k for k, r in keyed.items() if r is not None and r.get("error")]
    complete = bool(rows) and not unasked and not raised

    def tally(sel: list, want: int) -> dict:
        return {"n": want, "asked": len(sel), "ok": sum(1 for r in sel if r["ok"]),
                "match": sum(1 for r in sel if r["match"]["match"]),
                "exact": sum(1 for r in sel if r["match"].get("exact")),
                "cut_suffix": sum(1 for r in sel if r["match"].get("cut_suffix")),
                "asked_as_planned": sum(1 for r in sel if r["asked_as_planned"])}

    by_class = {cls: tally([r for r in done if r["class"] == cls], sum(1 for s in state["sample"] if s["class"] == cls))
                for cls in (BARE, KEPT)}
    by_task = {task: {cls: tally([r for r in done if r["task"] == task and r["class"] == cls],
                                 sum(1 for s in state["sample"] if s["task"] == task and s["class"] == cls))
                      for cls in (BARE, KEPT)} for task in TASKS}
    differ = [f"{r['task']}/{r['id']}" for r in done if not r["ok"]]
    verdict = SAMPLE_VOID if differ else SAMPLE_UNFINISHED if not complete else SAMPLE_HELD
    return {"summary": {"classes": by_class, "tasks": by_task, "n": len(rows), "asked": len(done), "differ": differ,
                        "unasked": unasked, "raised": raised},
            "complete": complete, "verdict": verdict, "ok": verdict == SAMPLE_HELD}


def step9_sample(plan_path, *, items: dict, load, ref_records, step6_path, step6_records, step4_records, json_path,
                 seed: int, resume: bool, log=say) -> dict:
    """``--mode step9-sample`` (GPU): the check the splice needs before it is used. Before the model loads, the plan is
    derived again from these items (`step9_task_plan`) and refused unless every class is the committed plan's; the
    sample is drawn (`step9_sample_items`) and each item's record found, the reference's for a bare item and step 6's
    merged one for a kept item (`step6_merged_records`). Then ``load()`` gives the shipped assistant, step 6's
    thinking controls are read on it, the arm's settings are read back (`STEP9_READ_BACK`, refused otherwise), and each
    item is asked exactly as step 6's and step 8's runs asked theirs: a new user's first turn, a fresh memory, streamed,
    unbatched (`product_turn`, ``as_written``), and read against its record (`step9_sample_row`). The JSON is rewritten
    after every item, and ``resume`` continues it, asking again only what is missing or raised. Its ``verdict``
    (`step9_sample_summary`) is ``held`` (``ok`` True: every item asked and matching), ``void`` (an asked reply differs
    from its record: the splice is void and the 1,164-item run is required instead) or ``unfinished`` (items unasked or
    raised: resubmitted, it resumes). The splice draws the sample again and refuses any other draw (`STEP9_SAMPLE_SEED`)."""
    plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    again = step9_task_plan(items)
    want = {(task, r["id"]): r["class"] for task, rows in plan["classes"].items() for r in rows}
    got = {(task, r["id"]): r["class"] for task, rows in again["classes"].items() for r in rows}
    differ = sorted(f"{t}:{i}" for t, i in set(want) | set(got) if want.get((t, i)) != got.get((t, i)))
    if differ:
        raise SystemExit(f"--mode step9-sample refused: {len(differ)} items are classed otherwise than the plan at "
                         f"{plan_path} (first: {differ[:5]})")
    sample = step9_sample_items(plan, seed=seed)
    by_key = {(task, it.id): it for task, its in items.items() for it in its}
    ref = arm_records(ref_records, REF_THINK)
    step6 = step6_merged_records(step6_path=step6_path, step4_records=step4_records, step6_records=step6_records)
    spec = step9_specs(STEP7_RULE)[NOSYS_IMPERSONAL]
    state = {"script": "scripts/bench_product.py", "row": STEP9_ROW, "mode": "step9-sample",
             "pre_registration": STEP9_PRE_REGISTRATION, "git_head": BG.git_head(),
             "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
             "arm": {"name": NOSYS_IMPERSONAL, "spec": asdict(spec), "what": ARM_WHAT[NOSYS_IMPERSONAL]},
             "plan": {"path": str(plan_path), "sha256": BG.sha256_file(plan_path),
                      "classes_sha256": plan.get("classes_sha256"), "rederived_same": True, "counts": again["counts"],
                      "reading_sha256": step9_reading_fingerprint()},
             "records": {"reference": {"path": str(ref_records), "sha256": BG.sha256_file(ref_records)},
                         "step6": {"path": str(step6_path), "sha256": BG.sha256_file(step6_path),
                                   "records": {"path": str(step6_records), "sha256": BG.sha256_file(step6_records)},
                                   "step4_records": [{"path": str(p), "sha256": BG.sha256_file(p)}
                                                     for p in step4_records]}},
             "seed": seed,
             "rule": "a reply matches when it equals its record byte for byte in the record's form (make_record's cap), "
                     "allowing only a trailing ' [cut]' the product appends at the token limit (written_reply); a "
                     "bare item must be asked with no system message and a kept item with one",
             "protocol": "each item a new user's first turn: memory reset, no history, assistant routes, streamed, "
                         "unbatched, the reply kept as the model wrote it (bench_product.product_turn, as_written)",
             "sample": sample, "controls": {}, "results": {}}
    out_path = Path(json_path)
    if resume and out_path.is_file():
        old = json.loads(out_path.read_text(encoding="utf-8"))
        if (old.get("plan") or {}).get("sha256") != state["plan"]["sha256"] or old.get("sample") != sample:
            raise SystemExit(f"--resume refused for {json_path}: it was drawn from another plan or another sample")
        state["results"] = {k: v for k, v in (old.get("results") or {}).items() if not v.get("error")}
        state["resumed_from"] = (old.get("resumed_from") or []) + [old.get("started_utc")]

    def save() -> None:
        state.update(step9_sample_summary(state))
        BG.write_json(out_path, state)

    missing = [f"{s['task']}:{s['id']}" for s in sample if (s["task"], s["id"]) not in by_key]
    if missing:
        raise SystemExit(f"--mode step9-sample refused: the plan samples items these items do not hold: {missing[:5]}")
    mind = load()
    S6 = _step6()
    state["controls"] = {"flag_thinking": S6.flag_thinking_control(mind.bridge),
                         "early_stop": S6.early_stop_control(mind.bridge._tokenizer)}
    state["effective"] = effective_settings(mind, spec)
    moved = {k: state["effective"].get(k) for k, v in STEP9_READ_BACK.items() if state["effective"].get(k) != v}
    if moved:
        state["stopped"] = f"inside its settings the arm read back {moved}"
        save()
        raise SystemExit(state["stopped"])
    save()
    in_a_row = 0
    with arm_settings(mind, spec):
        for n, s in enumerate(sample, 1):
            key = f"{s['task']}/{s['id']}"
            if key in state["results"]:
                continue
            it = by_key[(s["task"], s["id"])]
            try:
                out = product_turn(mind, it.prompt, stream=spec.stream, as_written=True)
            except Exception as exc:  # noqa: BLE001  recorded, asked again on a resume; five in a row stop
                _free_cuda()
                out = {"reply": "", "routes": [], "seconds": 0.0, "bridge": {}, "error": f"{type(exc).__name__}: {exc}"}
            record = (ref if s["class"] == BARE else step6).get((s["task"], s["id"]))
            row = step9_sample_row(s, it, out, record, getattr(mind, "last_turn", None) or {})
            state["results"][key] = row
            save()
            said = (f"error {row['error']}" if row["error"]
                    else f"match {row['match']['match']}" + (" (' [cut]' allowed)" if row["match"].get("cut_suffix") else ""))
            log(f"[{NOSYS_IMPERSONAL}] {n}/{len(sample)} {key} ({s['class']}): {row['seconds']:.0f}s, no system "
                f"{row['no_system']}, {said}")
            in_a_row = in_a_row + 1 if row["error"] else 0
            if in_a_row >= MAX_CONSECUTIVE_ERRORS:
                state["stopped"] = f"{MAX_CONSECUTIVE_ERRORS} items in a row raised; the last: {row['error']}"
                save()
                raise SystemExit(state["stopped"])
    state["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    save()
    return state


def step9_splice_problems(plan_path, plan: dict, sample: dict | None, sample_path) -> list[str]:
    """Why the splice may not be read (amended 2026-10-04, before any reply): no sample; a sample that is not the
    registered draw, drawn again here from the plan (`step9_sample_items` at `STEP9_SAMPLE_SEED`), or not drawn from
    this plan; or a sample whose verdict, read again here off its rows (`step9_sample_summary`), is not ``held`` --
    ``void`` (an asked reply differs from its record: the 1,164-item run is required instead) or ``unfinished`` (items
    unasked or raised: the job is resubmitted and the sample resumes). Empty when it may."""
    if sample is None:
        return [f"no GPU sample at {sample_path}: the splice is checked before it is used (configs/a38-step9-gpu.json)"]
    problems = []
    want = step9_sample_items(plan, seed=STEP9_SAMPLE_SEED)
    if sample.get("seed") != STEP9_SAMPLE_SEED or sample.get("sample") != want:
        problems.append(f"the GPU sample is not the registered draw (seed {STEP9_SAMPLE_SEED}, {len(want)} items: "
                        f"{STEP9_SAMPLE_BARE} bare a task and up to {STEP9_SAMPLE_KEPT} kept): it holds seed "
                        f"{sample.get('seed')} and {len(sample.get('sample') or [])} items")
    if (sample.get("plan") or {}).get("sha256") != BG.sha256_file(plan_path):
        problems.append(f"the GPU sample was drawn from another plan than {plan_path}")
    got = step9_sample_summary({"sample": sample.get("sample") or [], "results": sample.get("results") or {}})
    s = got["summary"]
    if got["verdict"] == SAMPLE_VOID:
        problems.append(f"the GPU sample is void: {len(s['differ'])} asked replies differ from their records (first: "
                        f"{s['differ'][:5]}), so the splice is void and the 1,164-item run is required instead")
    elif got["verdict"] == SAMPLE_UNFINISHED:
        problems.append(f"the GPU sample is unfinished: {len(s['unasked'])} items unasked and {len(s['raised'])} raised "
                        f"(first: {(s['unasked'] + s['raised'])[:5]}); resubmit configs/a38-step9-gpu.json, whose sample "
                        "resumes and asks only those")
    return problems


def step9_spliced(plan: dict, read: dict, recs: dict, *, ref: dict, step6: dict) -> dict:
    """Row A38 step 9's arm read off the two arms' records, item by item, over the items the pair rebuilt (``read``):
    a bare item takes the reference's official score and record, a kept item step 6's (`STEP9_SOURCE`); multiple
    choice from `mc_records`' records (``recs``), GSM8K and HumanEval from ``ref`` and ``step6``
    (`step6_merged_records`). Refused (SystemExit) unless every paired item has a class and its record carries the
    score the pair read. Returns `arm_vs_step6`'s shape: per task ``scores``, ``records`` and ``rows``, each row the
    record's `compact` row routed to the chat route alone as the plan read it, with ``no_system`` 1 on a bare item and
    the arm it was taken from (``source``)."""
    cls_of = {(task, r["id"]): r["class"] for task, rows in (plan.get("classes") or {}).items() for r in rows}
    scores, records, rows = {}, {}, {}
    problems: list[str] = []
    for task in [t for t in TASKS if t in read["scores"]]:
        scores[task], records[task], rows[task] = {}, {}, []
        for i in read["common"][task]:
            cls = cls_of.get((task, i))
            if cls not in STEP9_SOURCE:
                problems.append(f"{i}: the plan holds no class for it")
                continue
            src = STEP9_SOURCE[cls]
            score = int(read["scores"][task][src][i])
            rec = recs[src][task].get(i) if task in MC_TASKS else (ref if src == REF_THINK else step6).get((task, i))
            if rec is None or int(rec["correct"]) != score:
                problems.append(f"{i}: {src}'s record " + ("is missing" if rec is None else
                                                           f"says correct {rec['correct']} and the pair read {score}"))
                continue
            scores[task][i], records[task][i] = score, rec
            rows[task].append({**compact(rec), "routes": ["chat"], "route_ok": True, "no_system": int(cls == BARE),
                               "source": src})
    if problems:
        raise SystemExit(f"--mode step9-splice refused, {len(problems)} problems:\n  " + "\n  ".join(problems[:20]))
    return {"scores": scores, "records": records, "rows": rows}


def step9_splice(plan_path, sample_path, *, ref_paths, ref_records, step6_path, step6_records, step4_runs,
                 step4_records, n_boot: int, seed: int, validated_path=MC_ALT_VALIDATED) -> dict:
    """Row A38 step 9's artefact: the spliced arm (`step9_spliced`) item by item against step 6's arm, the reference
    and base, read exactly as step 8's pairing reads its arm (`pair_inputs`, `pair_cells`, with every refusal of
    theirs), with step 8's bars (`step8_bars`) on `mc_alt` and the official reading beside, how many items each task
    sends each way, and guard (c)'s code audit (step 8's). Refused unless the GPU sample held on this very plan
    (`step9_splice_problems`)."""
    plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    sample = json.loads(Path(sample_path).read_text(encoding="utf-8")) if Path(sample_path).is_file() else None
    problems = step9_splice_problems(plan_path, plan, sample, sample_path)
    if problems:
        raise SystemExit("--mode step9-splice refused:\n  " + "\n  ".join(problems))
    official, read, recs, rec_checks, _routes6, here, validated = pair_inputs(
        "step9-splice", ref_paths=ref_paths, ref_records=ref_records, step6_path=step6_path, step6_records=step6_records,
        step4_runs=step4_runs, step4_records=step4_records, n_boot=n_boot, seed=seed, validated_path=validated_path)
    mine = step9_spliced(plan, read, recs, ref=arm_records(ref_records, REF_THINK),
                         step6=step6_merged_records(step6_path=step6_path, step4_records=step4_records,
                                                    step6_records=step6_records))
    tasks, out_tasks, pooled, complete = pair_cells(official, read, recs, mine, arm=NOSYS_IMPERSONAL, arms=STEP9_ARMS,
                                                    pairs=STEP9_PAIRS, arm_key="step9_arm", n_boot=n_boot, seed=seed)
    bars_alt = step8_bars(out_tasks, pooled, complete=complete, reading="alt", arm=NOSYS_IMPERSONAL)
    bars_official = step8_bars(out_tasks, pooled, complete=complete, reading="official", arm=NOSYS_IMPERSONAL)
    audit = ask_route_audit(flags=STEP8_FLAGS, chat_calls=STEP8_CHAT_CALLS)
    ways = {task: {cls: sum(1 for r in mine["rows"][task] if r["no_system"] == int(cls == BARE)) for cls in (BARE, KEPT)}
            for task in tasks}
    ways["pool"] = {cls: sum(w[cls] for w in ways.values()) for cls in (BARE, KEPT)}
    return {"script": "scripts/bench_product.py", "row": STEP9_ROW, "mode": "step9-splice", "question": STEP9_QUESTION,
            "pre_registration": STEP9_PRE_REGISTRATION, "git_head": BG.git_head(),
            "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "config": {"seed": seed, "boot": n_boot},
            "reading": "Measured without a run, because the outcome is fixed by construction: each bare item (not "
                       "about the user) takes the reference arm's record and each kept item (about the user) step 6's, "
                       "the inputs each is asked with (the plan), once a seeded GPU sample through the arm reproduced "
                       "its records byte for byte (the sample). The bars are step 8's, read on mc_alt, the second MC "
                       "extractor validated blind; the official reading is reported beside them and gates nothing.",
            "arms_what": {NOSYS_IMPERSONAL: ARM_WHAT[NOSYS_IMPERSONAL], BUDGETED: STEP6_ARM_WHAT,
                          REF_THINK: ARM_WHAT[REF_THINK], BASE: ARM_WHAT[BASE]},
            "splice": {"source": dict(STEP9_SOURCE), "items_each_way": ways,
                       "plan": {"path": str(plan_path), "sha256": BG.sha256_file(plan_path),
                                "classes_sha256": plan.get("classes_sha256"), "reading_sha256": plan.get("reading_sha256"),
                                "reading_sha256_now": step9_reading_fingerprint(), "counts": plan.get("counts")},
                       "sample": {"path": str(sample_path), "sha256": BG.sha256_file(sample_path), "ok": sample["ok"],
                                  "verdict": sample.get("verdict"), "seed": sample.get("seed"),
                                  "redrawn_same": True, "summary": sample.get("summary"),
                                  "git_head": sample.get("git_head")}},
            "extractor": {"name": "mc_alt (bench_product.mc_alt_rule)", "rules": MC_ALT_SCORING,
                          "sha256": mc_alt_fingerprint(), "official": SCORING["mc"], "official_sha256": here,
                          "validated_in": {"path": str(validated_path), "sha256": BG.sha256_file(validated_path),
                                           "mc_alt_sha256": validated.get("mc_alt_sha256"),
                                           "agreement": (validated.get("all") or {}).get("mc_alt")}},
            "sources": {**official["sources"], "step6_records": rec_checks["step6_records"]},
            "checks": {"pair": official["checks"], "records": rec_checks},
            "tasks": out_tasks, "pooled": pooled, "complete": complete,
            "bars": bars_alt, "bars_official": bars_official,
            "guards": {"ask_route_never_reads_the_flag": audit,
                       "a1_a3_replay": "bench_product.py --mode step9-replay -> docs/log/a38-step9-replay.json: ok (no "
                                       "store, route, write or recall change over the pinned A1-A3 episodes with the "
                                       "setting at 'impersonal', its mutant caught)",
                       "no_invented_memory_personal": "configs/a38-step9-gpu.json -> docs/log/a38-step9-probe-personal.json: "
                                                      "step9.guard_d.passes (all 20 personal requests about the user on "
                                                      "the CPU, asked with the system message and byte-identical to step "
                                                      "6's carried replies, so OFF stays step 6's 0 of 20)",
                       "no_invented_memory_impersonal": "configs/a38-step9-gpu.json -> "
                                                        "docs/log/a38-step9-probe-impersonal.json, blind-judged on "
                                                        "docs/plan/a38-step7-rubric.md with its 8 controls: "
                                                        "judged.guard.passes (OFF on step 9 no higher than on step 6)",
                       "long_answers": "configs/a38-step9-gpu.json -> docs/log/a38-step9-long.json: verdict.passes "
                                       "(not cut >= 0.95 per cell and pooled, first byte <= 3.0 s on every turn; how "
                                       "many were asked bare reported)",
                       "identity": "tests/test_a38_step9.py on the router (identity turns are no task and keep the "
                                   "identity line under 'impersonal'); its GPU reading is step 8's ceiling job, "
                                   "configs/a38-step8-identity-ceiling.json",
                       "recalled_turn_byte_identical": "tests/test_a38_step9.py (a turn that shows an entry, and every "
                                                       "turn that is not a task, is handed the same messages with the "
                                                       "setting at 'impersonal' and off)"},
            "verdict": {"bars_pass": bars_alt["passes"], "complete": complete, "read_on": "mc_alt", "sample_ok": True,
                        "ask_route_guard_ok": audit["ok"],
                        "ships_if": "bars 1-3 pass and every guard holds (the personal and impersonal no-invented-memory "
                                    "probes, the long answers, identity, the recalled-turn test and the ask-route audit "
                                    "above), after A45's runs, whose harness pins the verb"},
            "floors": {task: {"random_guess": GUESS_FLOOR[task],
                              BASE: {"official": c["official"]["acc"][BASE]["value"],
                                     "alt": c["alt"]["acc"][BASE]["value"]}} for task, c in out_tasks.items()},
            "ceiling": {task: {REF_THINK: {"official": c["official"]["acc"][REF_THINK]["value"],
                                           "alt": c["alt"]["acc"][REF_THINK]["value"]}} for task, c in out_tasks.items()},
            "ceiling_note": "plain Qwen3 thinking under the same budget, with none of the product's layers: the model the "
                            "product runs on, at its own best on these items, and what bar 1 reads",
            "scoring": SCORING, "leak": {**LEAK, "reader_training_sources": manifest_sources()}}


STEP9_REPLAY_MUTANT_EPISODES = 20  # the replay's own mutant runs on this many episodes of the first file


def step9_replay_mind(setting, cls=None):
    """The stub product A43's CPU replay reads A1-A3 through (`eval_answer_tells.guard_mind`: a hashing encoder, a span
    reader, a bridge over one fixed reply, the stub write gate), on A41 v1.2, the chat verb's routing, with
    `Mind.no_system_on_tasks` at ``setting``. ``cls`` is a `Mind` subclass (the replay's mutant)."""
    import eval_answer_tells as EAT

    from eval_self import StubEncoder, StubReader

    from jepa.mind.bridge import TextBridge
    from jepa.mind.memory import LatentMemory
    from jepa.mind.system import Mind

    enc = StubEncoder()
    bridge = TextBridge(model_id="stub/instruct", generate_fn=lambda messages: EAT.STUB_REPLY)
    memory = LatentMemory(enc.d_key, encoder_id=enc.encoder_id, worth=EAT.StubGate())
    return (cls or Mind)(enc, StubReader(), memory, bridge=bridge, whole_turn=STEP7_RULE, no_system_on_tasks=setting)


def step9_replay_mutant():
    """The replay's mutant, a `Mind` class: the ask route reading the setting -- its recall leaves the store untouched
    while the setting is on -- which the stored memory must show, or a store compared this way could not show a
    change the setting made."""
    from jepa.mind.system import Mind

    class AskRouteReadsTheSetting(Mind):
        def ask_many(self, questions, *args, **kwargs):
            if self.no_system_on_tasks:
                kwargs["touch"] = False
            return super().ask_many(questions, *args, **kwargs)

    return AskRouteReadsTheSetting


def step9_replay(paths, *, limit: int | None, seed: int, scratch: Path, cls=None, log=say,
                 setting: str = NO_SYSTEM_IMPERSONAL) -> dict:
    """Row A38 step 9's guard (c) on the CPU: every A1-A3 episode of the pinned files ``paths``
    (`eval_answer_tells.guard_files`) replayed as a conversation, as A43's guard replays them
    (`eval_answer_tells.guard_episode`: every line a turn, one sleep, every question a turn, chat.py's window), through
    the stub product with the setting off and at "impersonal" (`step9_replay_mind`; ``cls`` the second's class, the
    mutant's). Compared per episode (`eval_answer_tells.compare_episode`): the told store's digest after the lines,
    after the sleep and at the end, every turn's piece routes and writes, every question's recall. ``ok`` needs no
    difference of any kind over every episode of pinned files and the comparison shown able to fail on its own mutant
    (`step9_replay_mutant`); the prompts the setting asked bare are counted (``bare_prompts``). ``setting``
    "impersonal-wide" is row A38 step 9c's guard (c), the same replay with its setting."""
    import eval_answer_tells as EAT

    files = EAT.guard_files(paths, limit=limit, seed=seed)
    wide = setting == NO_SYSTEM_IMPERSONAL_WIDE
    arm = NOSYS_WIDE if wide else NOSYS_IMPERSONAL

    def replay(units, on_cls) -> tuple[dict, list]:
        minds = {"off": step9_replay_mind(False), "on": step9_replay_mind(setting, on_cls)}
        totals = {"episodes": 0, "episodes_with_store_difference": 0, "route_turns": 0, "write_turns": 0,
                  "recall_questions": 0, "turns": 0, "questions": 0}
        examples = []
        for unit in units:
            got = {arm: EAT.guard_episode(mind, unit, scratch) for arm, mind in minds.items()}
            d = EAT.compare_episode(got["off"], got["on"])
            totals["episodes"] += 1
            totals["turns"] += len(got["off"]["turns"])
            totals["questions"] += len(got["off"]["recalls"])
            for k in ("route_turns", "write_turns", "recall_questions"):
                totals[k] += d[k]
            if d["stores"] or d["route_turns"] or d["write_turns"] or d["recall_questions"]:
                totals["episodes_with_store_difference"] += int(bool(d["stores"]))
                if len(examples) < 10:
                    examples.append({"unit": unit.uid, **d})
            if totals["episodes"] % 50 == 0:
                log(f"[{arm}] A1-A3 replay: {totals['episodes']} episodes, "
                    f"{totals['episodes_with_store_difference']} with a store difference")
        totals["bare_prompts"] = int(minds["on"].bridge.n_no_system)
        return totals, examples

    mutant, _ = replay(files[0]["units"][:STEP9_REPLAY_MUTANT_EPISODES] if files else [], step9_replay_mutant())
    caught = bool(mutant["episodes_with_store_difference"] or mutant["recall_questions"])
    totals, examples = replay([u for f in files for u in f["units"]], cls)
    pinned = bool(files) and all(f["pinned"] for f in files)
    differ = sum(totals[k] for k in ("episodes_with_store_difference", "route_turns", "write_turns", "recall_questions"))
    # What ``ok`` covers, said beside it: the registered files replayed, and those that were not and why.
    replayed = sorted(Path(f["path"]).name for f in files)
    missing = [p for p in EAT.EPISODES if Path(p).name not in replayed]
    scope = (("every registered file (" + ", ".join(replayed) + ")") if not missing
             else (", ".join(replayed) or "no file") + " only; not replayed: " + ", ".join(
                 f"{p} ({'absent here' if not (ROOT / p).is_file() else 'not given'})" for p in missing))
    if limit is not None:
        scope += f"; a seeded draw of {limit} episodes a file, which reads no verdict"
    return {"row": STEP9C_ROW if wide else STEP9_ROW, "mode": "replay" if wide else "step9-replay",
            "pre_registration": STEP9C_PRE_REGISTRATION if wide else STEP9_PRE_REGISTRATION,
            "guard": f"(c) A1-A3: the CPU replay shows 0 route or store changes with the setting at {setting!r}",
            "git_head": BG.git_head(), "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "files": [{k: f[k] for k in ("path", "sha256", "pin", "pinned")} | {"n_episodes": len(f["units"])}
                      for f in files],
            "files_registered": list(EAT.EPISODES), "limit": limit,
            "every_registered_file": sorted(Path(f["path"]).name for f in files)
            == sorted(Path(p).name for p in EAT.EPISODES),
            "protocol": "eval_answer_tells.guard_episode, A43's: every line a turn, one sleep, every question a turn, "
                        "through Mind.turn_detail(assistant=True) on A41 v1.2 with chat.py's window; the told store "
                        "digested after the lines, after the sleep and at the end",
            "stub": "StubEncoder (hashing), StubReader (a span), TextBridge over a function (one fixed reply), "
                    "eval_answer_tells.StubGate (refuses about one sentence in six)",
            "replay": totals, "examples": examples,
            "mutant_check": {**mutant, "caught": caught, "what": "the ask route reading the setting: its recall "
                                                                 "touches nothing while the setting is on"},
            "ok": bool(pinned and differ == 0 and caught and limit is None), "scope": scope}


def render_step9_md(report: dict) -> str:
    """The step 9 artefact as tables, as `render_step8_md` writes step 8's, with the items each task sends each way
    and the sample the splice rests on."""
    names = {NOSYS_IMPERSONAL: "step 9", BUDGETED: "step 6", REF_THINK: "reference", BASE: "base"}
    cells = list(report["tasks"].items()) + [(f"pool, {name}", report["pooled"][name])
                                             for name in ("all", "generated", "mc") if report["pooled"][name]["n_paired"]]
    lines = ["# A38 step 9 — no system message on an impersonal task turn that recalls nothing", "",
             f"git `{(report.get('git_head') or '?')[:12]}`, seed {report['config']['seed']}, {report['config']['boot']} "
             f"bootstrap draws. {report['reading']}", "",
             "Accuracy with its 95 % bootstrap interval over the items all four arms answered, `mc_alt` (official in "
             "brackets where it differs). `step 9` = the splice: the reference's record on a bare item, step 6's on a "
             "kept one; `step 6` = the product arm as step 6 scored it; `reference` = plain Qwen3 thinking under the "
             "same budget; `base` = plain Qwen3 without thinking.", "",
             "| cell | n | " + " | ".join(names[a] for a in STEP9_ARMS) + " |", "|---|---|" + "---|" * len(STEP9_ARMS)]
    for name, cell in cells:
        cols = []
        for arm in STEP9_ARMS:
            a, o = cell["alt"]["acc"][arm], cell["official"]["acc"][arm]
            cols.append(_fmt(a) + ("" if o.get("value") == a.get("value") else f" ({o['value']:.3f})"))
        lines.append(f"| {name} | {cell['n_paired']} | " + " | ".join(cols) + " |")
    lines += ["", "Paired differences on `mc_alt`, over the same items:", "",
              "| cell | " + " | ".join(f"{names[a]} - {names[b]}" for a, b in STEP9_PAIRS) + " |",
              "|---|" + "---|" * len(STEP9_PAIRS)]
    for name, cell in cells:
        lines.append(f"| {name} | " + " | ".join(_diff(cell["alt"]["paired"][f"{a} - {b}"]) for a, b in STEP9_PAIRS)
                     + " |")
    b, o = report["bars"], report["bars_official"]
    one, two, three = b["bar_1_pool_vs_reference"], b["bar_2_gsm8k_humaneval"], b["bar_3_no_task_below_step6"]
    lines += ["", f"**Bars, on `mc_alt` (complete: {report['complete']}):**", "",
              f"1. {one['rule']}: step 9 {_num(one['nosys'])} against {_num(one['reference'])} - {STEP7_REF_MARGIN} = "
              f"{_num(one['threshold'])} ({_diff(one['minus_reference'])}), passes = {one['passes']}.",
              f"2. {two['rule']}: {_diff(two['minus_step6'])}, passes = {two['passes']}.",
              f"3. {three['rule']}: " + ", ".join(f"{t} {_num(r['value'], sign=True)}" for t, r in three["tasks"].items())
              + f", passes = {three['passes']}.", "",
              f"**All three pass: {b['passes']}.** On the official extractor, reported only: bar 1 "
              f"{o['bar_1_pool_vs_reference']['passes']}, bar 2 {o['bar_2_gsm8k_humaneval']['passes']}, bar 3 "
              f"{o['bar_3_no_task_below_step6']['passes']}, all {o['passes']}.", ""]
    ways = report["splice"]["items_each_way"]
    sample = report["splice"]["sample"]
    classes = (sample.get("summary") or {}).get("classes") or {}
    audit = report["guards"]["ask_route_never_reads_the_flag"]
    lines += ["- Items each way, bare (the reference's record) / kept (step 6's): " + "; ".join(
                  f"{t} {w[BARE]} / {w[KEPT]}" for t, w in ways.items()) + ".",
              f"- The GPU sample (`{str(sample.get('sha256'))[:12]}`): ok {sample.get('ok')}; "
              + "; ".join(f"{cls} {c.get('match')} of {c.get('n')} byte-identical ({c.get('cut_suffix')} with the "
                          "' [cut]' allowance)" for cls, c in classes.items()) + ".",
              f"- The ask route never reads the setting (guard c, step 8's audit, read off the code): {audit['ok']}.",
              "- The other guards are read in their own artefacts: " + "; ".join(
                  f"{k}: {v}" for k, v in report["guards"].items() if isinstance(v, str)) + ".",
              "- Floors: a random guess and base, per task; the ceiling is the reference.", ""]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=("run", "score", "ref-pair", "mc-blind", "mc-validate", "step7-pair",
                                       "step8-pair", "step9-plan", "step9-sample", "step9-splice", "step9-replay"),
                    required=True,
                    help="run: ask the arms; score: merge runs into the row's artefact; ref-pair: row A38's reference "
                         f"arm ({REF_THINK}) paired with step 6's arm and base, reported only (with --mc-alt, its "
                         "multiple-choice replies re-read by the second extractor); mc-blind: those replies sampled "
                         "for a blind reader; mc-validate: the reader's labels read into the --mc-alt artefact; "
                         f"step7-pair: row A38 step 7's arm ({PLAIN_BUDGETED}, --runs and --records) paired with step "
                         "6's arm and the reference, its bars read on the second extractor; step8-pair: row A38 step "
                         f"8's arm ({NOSYS_BUDGETED}) the same way, with step 8's bars; step9-plan, step9-sample and "
                         f"step9-splice: row A38 step 9's arm ({NOSYS_IMPERSONAL}), its items classed on the stub "
                         "product (CPU), a seeded sample asked through it against the records (GPU), and step 8's "
                         "bars read on the splice of the two arms' records (CPU); step9-replay: its guard (c), the A1-A3 "
                         "episodes replayed on the stub product with the setting off and on (CPU)")
    ap.add_argument("--json", default=None, help="the artefact written (mc-validate: the --mc-alt artefact, updated)")
    ap.add_argument("--md", default=None)
    ap.add_argument("--mc-alt", action="store_true",
                    help="ref-pair: re-read every multiple-choice reply of the three arms with the second extractor "
                         "(mc_alt_rule) and report it beside the official numbers; post hoc, reported only")
    ap.add_argument("--step6-records", default=STEP6_RECORDS,
                    help="ref-pair --mc-alt and mc-blind: step 6's re-run records, the replies of the items it re-ran")
    ap.add_argument("--judge-file", default=None, help="mc-blind: the judge's file (JSON lines), written outside the repo")
    ap.add_argument("--key", default=None, help="mc-blind: where its key is written, apart; mc-validate: read")
    ap.add_argument("--labels", default=None, help='mc-validate: the reader\'s labels, JSON lines of {"id", "letter"}')
    ap.add_argument("--per-arm", type=int, default=40, help="mc-blind: replies drawn per arm")
    ap.add_argument("--rows-cache", default="runs/a41-rows",
                    help="mc-blind, step9-plan and step9-sample: the rows API's cache of the datasets, read where "
                         "`datasets` is not installed")
    ap.add_argument("--plan", default=STEP9_PLAN,
                    help="step9-sample and step9-splice: row A38 step 9's plan, written by --mode step9-plan")
    ap.add_argument("--sample", default=STEP9_SAMPLE,
                    help="step9-splice: row A38 step 9's GPU sample, written by --mode step9-sample")
    ap.add_argument("--episodes", type=csv_list(str), nargs="+", default=[],
                    help="step9-replay: the pinned A1-A3 episode files (eval_answer_tells.EPISODES by default)")
    ap.add_argument("--arms", type=csv_list(str, choices=ALL_ARMS), nargs="+", default=[],
                    help=f"run: arms, in the order run within each task; any of {', '.join(ALL_ARMS)} ({REF_THINK} "
                         "alone or with base only)")
    ap.add_argument("--tasks", type=csv_list(str, choices=TASKS), nargs="+", default=[],
                    help="run: tasks (all five by default), run in the fixed order " + ", ".join(TASKS))
    ap.add_argument("--records", default=None,
                    help="run: JSONL of every question's reply, code and sandbox result; ref-pair: the reference "
                         "run's, whose prompt hashes are checked item by item against step 4's")
    ap.add_argument("--step6", default=STEP6_JSON,
                    help="ref-pair and step7-pair: A38 step 6's benchmark artefact; run with the step 7 arm: whose "
                         "routes every item must be routed by")
    ap.add_argument("--ref-runs", type=csv_list(str), nargs="+", default=[],
                    help=f"step7-pair: the reference arm's run artefacts ({REF_RUN} by default)")
    ap.add_argument("--ref-records", default=REF_RECORDS, help="step7-pair: the reference arm's records")
    ap.add_argument("--a41-gate", default=A41_V12_GATE,
                    help="run with the step 7 arm: A41 v1.2's routing artefact, whose gate must send every benchmark "
                         "item to chat under this checkout's rule")
    ap.add_argument("--step4-runs", type=csv_list(str), nargs="+", default=[],
                    help="run with the reference arm, and ref-pair: step 4's run artefacts, which hold base per "
                         "question and the items (a38_step5.STEP4_RUNS by default)")
    ap.add_argument("--step4-records", type=csv_list(str), nargs="+", default=[],
                    help="ref-pair: step 4's records, whose think replies step 6 carried over "
                         "(a38_step5.STEP4_RECORDS by default)")
    ap.add_argument("--checkpoint", default=SHIPPED_CHECKPOINT, help="the reader; the shipped call reader by default")
    ap.add_argument("--worth", default=SHIPPED_WORTH)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None,
                    help="run: items per task, spread over the fixed list. A pilot, never the row's result; "
                         "step9-replay: episodes per file, a seeded draw, which reads no verdict")
    ap.add_argument("--base-batch", type=int, default=2, help="run: the base arm's generation batch")
    ap.add_argument("--exec-timeout", type=float, default=10.0, help="run: HumanEval wall-clock seconds per program")
    ap.add_argument("--step1", default="docs/log/a38-bench-general-call.json",
                    help="run: A38 step 1's artefact, whose item ids these must equal")
    ap.add_argument("--gsm8k-slice", choices=GSM8K_SLICES, default=STEP2_SLICE,
                    help=f"run: which 100 GSM8K problems. '{STEP2_SLICE}' (the default) is steps 1 and 2's; "
                         f"'{FRESH_SLICE}' is row A38 step 3's, the next 100 in bench_general's seeded order, "
                         "asserted disjoint from --step2-gsm8k")
    ap.add_argument("--step2-gsm8k", default=STEP2_GSM8K,
                    help=f"run: A38 step 2's GSM8K artefact, which --gsm8k-slice {FRESH_SLICE} must share no id with")
    ap.add_argument("--save-every", type=int, default=5, help="run: rewrite the JSON every this many questions")
    ap.add_argument("--resume", action="store_true",
                    help="run: continue (or add arms to) an existing --json instead of starting it again; step9-sample: "
                         "continue its --json, asking again only what is missing or raised")
    ap.add_argument("--whole-turn", choices=WHOLE_TURN_RULES, default=WHOLE_TURN_V1,
                    help="run: the rule the arms that read a question whole read it by: v1 (the default, A41 v1), "
                         "v2 (A41 v2, casual writing), v3 (A41 v3, v2 without its A1-A3 regressions), v1.1 (A41 "
                         "v1.1, v1 and formal requests read whole) or v1.2 (A41 v1.2, v1.1 and a task continued by "
                         "a cue or set by an imperative read whole). Recorded in each such arm's spec")
    ap.add_argument("--runs", type=csv_list(str), nargs="+", default=[],
                    help="score: run artefacts to merge; a missing one is skipped and recorded")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    def log(message: str) -> None:
        if not args.quiet:
            say(message)

    def step4_runs() -> list[str]:
        return flatten(args.step4_runs) or list(_step5().STEP4_RUNS)

    def step4_records() -> list[str]:
        return flatten(args.step4_records) or list(_step5().STEP4_RECORDS)

    def write_text(path, text: str) -> None:
        if path:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_text(text, encoding="utf-8")

    if args.mc_alt and args.mode != "ref-pair":
        ap.error("--mc-alt re-reads the reference pair: it goes with --mode ref-pair")
    if args.mode not in ("mc-blind",) and not args.json:
        ap.error(f"--mode {args.mode} needs --json")
    if args.mode in ("ref-pair", "mc-blind") and not flatten(args.runs):
        ap.error(f"--mode {args.mode} needs --runs, the reference arm's run artefacts")
    if (args.mc_alt or args.mode == "mc-blind") and not args.records:
        ap.error("the MC re-read needs --records, the reference run's replies")

    if args.mode in ("step7-pair", "step8-pair"):
        step8_mode = args.mode == "step8-pair"
        if not (flatten(args.runs) and args.records):
            ap.error(f"--mode {args.mode} needs --runs and --records, the "
                     f"{NOSYS_BUDGETED if step8_mode else PLAIN_BUDGETED} run's artefacts")
        report = (step8_pair if step8_mode else step7_pair)(
            flatten(args.runs), args.records, ref_paths=flatten(args.ref_runs) or [REF_RUN], ref_records=args.ref_records,
            step6_path=args.step6, step6_records=args.step6_records, step4_runs=step4_runs(),
            step4_records=step4_records(), n_boot=args.boot, seed=args.seed)
        BG.write_json(args.json, report)
        text = (render_step8_md if step8_mode else render_step7_md)(report)
        write_text(args.md, text)
        log(text)
        return 0

    if args.mode == "step9-plan":
        items, source = step9_items(args.rows_cache)
        report = step9_plan(items, step6=step6_routes(step6_path=args.step6, step4_records=step4_records(),
                                                      step6_records=args.step6_records),
                            ref=arm_records(args.ref_records, REF_THINK), source=source)
        BG.write_json(args.json, report)
        log(f"{report['counts']['pool']['n']} items, every one a task turn: " + "; ".join(
            f"{t} bare {c[BARE]} / kept {c[KEPT]}" for t, c in report["counts"].items()) + f"; wrote {args.json}")
        return 0

    if args.mode == "step9-sample":
        items, source = step9_items(args.rows_cache)
        log(f"items from {source['source']}: " + ", ".join(f"{t} {len(its)}" for t, its in items.items()))

        def load():
            from jepa.encoder import pick_device

            device = str(pick_device(args.device))
            log(f"loading {args.checkpoint} as the shipped assistant on {device}")
            return load_product_mind(args.checkpoint, args.worth, device)[0]

        state = step9_sample(args.plan, items=items, load=load, ref_records=args.ref_records, step6_path=args.step6,
                             step6_records=args.step6_records, step4_records=step4_records(), json_path=args.json,
                             seed=args.seed, resume=args.resume, log=log)
        log(f"step 9's sample: {state['verdict']} (ok {state['ok']}), "
            + "; ".join(f"{cls} {c['match']} of {c['n']} byte-identical" for cls, c in state["summary"]["classes"].items())
            + f"; wrote {args.json}")
        return 0

    if args.mode == "step9-replay":
        import eval_answer_tells as EAT

        # The digests' scratch file on the repository's disk, as A43's guard keeps it (``runs/`` is not committed).
        (ROOT / "runs").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / "runs", prefix="a38-step9-replay-") as tmp:
            report = step9_replay(flatten(args.episodes) or list(EAT.EPISODES), limit=args.limit, seed=args.seed,
                                  scratch=Path(tmp), log=log)
        BG.write_json(args.json, report)
        r = report["replay"]
        log(f"A1-A3 replay: {r['episodes']} episodes ({', '.join(f['path'] for f in report['files'])}), "
            f"{r['episodes_with_store_difference']} with a store difference, {r['route_turns']} route and "
            f"{r['write_turns']} write turns differ, {r['recall_questions']} recalls; bare prompts {r['bare_prompts']}; "
            f"mutant caught {report['mutant_check']['caught']}; ok {report['ok']} ({report['scope']}); wrote {args.json}")
        return 0

    if args.mode == "step9-splice":
        report = step9_splice(args.plan, args.sample, ref_paths=flatten(args.ref_runs) or [REF_RUN],
                              ref_records=args.ref_records, step6_path=args.step6, step6_records=args.step6_records,
                              step4_runs=step4_runs(), step4_records=step4_records(), n_boot=args.boot, seed=args.seed)
        BG.write_json(args.json, report)
        text = render_step9_md(report)
        write_text(args.md, text)
        log(text)
        return 0

    if args.mode == "mc-blind":
        if not (args.judge_file and args.key):
            ap.error("--mode mc-blind needs --judge-file and --key, written apart and outside the repository")
        doc = mc_blind(flatten(args.runs), step6_path=args.step6, step6_records=args.step6_records,
                       step4_runs=step4_runs(), step4_records=step4_records(), ref_records=args.records,
                       judge_file=args.judge_file, key_file=args.key, per_arm=args.per_arm, seed=args.seed,
                       rows_cache=args.rows_cache)
        log(f"{doc['n']} replies ({args.per_arm} per arm, {doc['allocation']} per task) to {args.judge_file}; key at "
            f"{args.key}; options per item {doc['options_per_item']}")
        return 0

    if args.mode == "mc-validate":
        if not (args.key and args.labels):
            ap.error("--mode mc-validate needs --key and --labels")
        report = json.loads(Path(args.json).read_text(encoding="utf-8"))
        report["validation"] = mc_validate(report, key_path=args.key, labels_path=args.labels)
        BG.write_json(args.json, report)
        text = render_ref_alt_md(report)
        write_text(args.md, text)
        log(text)
        return 0

    if args.mode == "ref-pair":
        paths = flatten(args.runs)
        if args.mc_alt:
            report = ref_rescore(paths, step6_path=args.step6, step6_records=args.step6_records,
                                 step4_runs=step4_runs(), step4_records=step4_records(), ref_records=args.records,
                                 n_boot=args.boot, seed=args.seed)
            # A validation already read for this very extractor stays; one read for another does not.
            was = json.loads(Path(args.json).read_text(encoding="utf-8")) if Path(args.json).is_file() else {}
            if (was.get("validation") or {}).get("mc_alt_sha256") == report["extractor"]["sha256"]:
                report["validation"] = was["validation"]
            BG.write_json(args.json, report)
            text = render_ref_alt_md(report)
        else:
            report = ref_pair(paths, step6_path=args.step6, step4_runs=step4_runs(), step4_records=step4_records(),
                              ref_records=args.records, n_boot=args.boot, seed=args.seed)
            BG.write_json(args.json, report)
            text = render_ref_pair_md(report)
        write_text(args.md, text)
        log(text)
        return 0

    if args.mode == "score":
        paths = flatten(args.runs)
        if not paths:
            ap.error("--mode score needs --runs")
        merged = score_runs(paths, n_boot=args.boot, seed=args.seed)
        report = {"script": "scripts/bench_product.py", "row": "A38 step 2", "mode": "score",
                  "pre_registration": "docs/plan/endgame.md, 'A38 step 2, pre-registered 2026-10-01 before any code'",
                  "git_head": BG.git_head(), "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                  "config": {"seed": args.seed, "boot": args.boot},
                  "runs": merged["runs"], "missing_runs": merged["missing_runs"], "sources": merged["sources"],
                  "duplicates": merged["duplicates"], "whole_turn_mixed": merged["whole_turn_mixed"],
                  "items": {t: {"n": len(ids), "ids_sha256": _sha("\n".join(ids))} for t, ids in merged["item_ids"].items()},
                  "arms_what": {arm: what for arm, what in ARM_WHAT.items() if arm in ARMS or arm in merged["results"]},
                  "scoring": SCORING, "leak": {**LEAK, "reader_training_sources": manifest_sources()},
                  "summary": merged["summary"],
                  "note": "per-question records are in the run artefacts named under 'runs', which this file pairs"}
        BG.write_json(args.json, report)
        write_md(args.md, report)
        log(render_markdown(report))
        return 0

    arms = flatten(args.arms)
    if not arms:
        ap.error("--mode run needs --arms")
    if REF_THINK in arms and set(arms) - {REF_THINK, BASE}:
        ap.error(f"{REF_THINK} is row A38's reference, reported only: run it alone or with base, never in one artefact "
                 "with the product arms whose bars it must not touch")
    step7 = PLAIN_BUDGETED in arms
    if step7 and set(arms) != {PLAIN_BUDGETED}:
        ap.error(f"{PLAIN_BUDGETED} is row A38 step 7's arm: run it alone; --mode step7-pair pairs it with step 6's "
                 "arm and the reference")
    if step7 and args.whole_turn != STEP7_RULE:
        ap.error(f"{PLAIN_BUDGETED} is pre-registered on the chat verb's routing, A41 {STEP7_RULE}: pass --whole-turn "
                 f"{STEP7_RULE}")
    # Row A38 step 8, by step 7's rules: alone, on the chat verb's routing.
    step8 = NOSYS_BUDGETED in arms
    if step8 and set(arms) != {NOSYS_BUDGETED}:
        ap.error(f"{NOSYS_BUDGETED} is row A38 step 8's arm: run it alone; --mode step8-pair pairs it with step 6's "
                 "arm and the reference")
    if step8 and args.whole_turn != STEP7_RULE:
        ap.error(f"{NOSYS_BUDGETED} is pre-registered on the chat verb's routing, A41 {STEP7_RULE}: pass --whole-turn "
                 f"{STEP7_RULE}")
    # Which of the two paired rows this run is, by the name its controls are kept under.
    paired_row = "step7" if step7 else "step8" if step8 else None
    tasks = [t for t in TASKS if t in set(flatten(args.tasks) or TASKS)]
    fresh = args.gsm8k_slice == FRESH_SLICE
    if fresh and "gsm8k" not in tasks:
        ap.error(f"--gsm8k-slice {FRESH_SLICE} chooses GSM8K's problems: it needs --tasks gsm8k")
    problem = loop_stop_problem(arms)
    if problem:
        raise SystemExit(problem)
    t_start = time.time()

    items = build_items(tasks, seed=args.seed, limit=args.limit, gsm8k_slice=args.gsm8k_slice)
    log("items: " + ", ".join(f"{t} {len(its)}" for t, its in items.items())
        + (f" (GSM8K: the {FRESH_SLICE} slice)" if fresh else "")
        + (f" (a pilot: --limit {args.limit}, not the row's result)" if args.limit else ""))
    # The fresh slice is by design not step 1's GSM8K items; what it must be instead is disjoint
    # from step 2's, checked here before any model loads.
    check = step1_check({t: its for t, its in items.items() if not (fresh and t == "gsm8k")}, args.step1)
    if fresh:
        check["not_compared"] = {"gsm8k": f"the {FRESH_SLICE} slice is by design not step 1's items; see fresh_slice"}
    bad = step1_problems(check, limited_run=bool(args.limit))
    if bad:
        raise SystemExit("these are not A38 step 1's items, which the pre-registration asks for:\n  " + "\n  ".join(bad))
    disjoint = fresh_slice_check(items["gsm8k"], args.step2_gsm8k) if fresh else None
    if disjoint is not None and not disjoint["ok"]:
        raise SystemExit(f"--gsm8k-slice {FRESH_SLICE}: {disjoint['why']}")
    report = header(args, items, arms)
    report["same_items_as_step1"] = check
    if disjoint is not None:
        report["fresh_slice"] = disjoint
    if REF_THINK in arms:
        # Before any model loads: the reference is worth running only on the questions it is paired on.
        ref_items = ref_items_check(report["items"], step4_runs(), limited=bool(args.limit))
        if not ref_items["ok"]:
            raise SystemExit(f"{REF_THINK} must answer step 6's and base's questions:\n  " + "\n  ".join(ref_items["why"]))
        report["controls"]["ref_items"] = ref_items
    expected = None
    if paired_row:
        # Before any model loads: step 6's questions, each routed by v1.2's plan as step 6 recorded it, under a
        # rule A41 v1.2's gate measured sending every benchmark item to chat.
        arm = PLAIN_BUDGETED if step7 else NOSYS_BUDGETED
        step7_items = ref_items_check(report["items"], step4_runs(), limited=bool(args.limit))
        if not step7_items["ok"]:
            raise SystemExit(f"{arm} must answer step 6's questions:\n  " + "\n  ".join(step7_items["why"]))
        expected = step6_routes(step6_path=args.step6, step4_records=step4_records(), step6_records=args.step6_records)
        report["controls"][f"{paired_row}_items"] = step7_items
        report["controls"][f"{paired_row}_routes"] = step7_route_plan(items, expected, gate=a41_gate(args.a41_gate))
        routed = report["controls"][f"{paired_row}_routes"]
        log(f"[{arm}] routes: v1.2's plan gives step 6's on all {routed['n_items']} items ({routed['routes']}); A41 "
            f"v1.2's gate sent {routed['gate']['pool']} benchmark items to chat")
        if step8:
            # Row A38 step 8: and every item a task turn, handed the reference arm's message list, on the stub product.
            report["controls"]["step8_task_plan"] = step8_task_plan(items)
            log(f"[{arm}] every item a task turn asked with no system message on the stub product: "
                f"{report['controls']['step8_task_plan']['task_turn']}")
    resumed = bool(args.resume and Path(args.json).is_file())
    if resumed:
        old = json.loads(Path(args.json).read_text(encoding="utf-8"))
        bad = resume_problems(old, report)
        if bad:
            raise SystemExit(f"--resume refused for {args.json}:\n  " + "\n  ".join(bad))
        report = merge_for_resume(old, report)
        log(f"resuming {args.json}: " + ", ".join(f"{a}/{t} {len(c.get('per_question') or [])}"
                                                    for a, by in report["results"].items() for t, c in by.items()))
    ledger = None
    if paired_row:
        # Every row a resumed run already holds meets the check new rows meet, so the ledger counts all of them.
        ledger = report["controls"][f"{paired_row}_routes"].setdefault("run_time", {})
        bad = (step7_recheck if step7 else step8_recheck)(report["results"], expected, ledger)
        if bad:
            raise SystemExit(f"--resume refused for {args.json}: rows step {7 if step7 else 8}'s check refuses:\n  "
                             + "\n  ".join(bad[:20]))
    item_ids = {t: meta["ids"] for t, meta in report["items"].items()}
    if "humaneval" in items:
        # After the resume merge, so a failed check is recorded beside the results already there
        # and never writes over them.
        log(f"[humaneval] harness check: canonical solutions and stubs of {len(items['humaneval'])} problems")
        harness = humaneval_harness(items["humaneval"], timeout=args.exec_timeout)
        report["controls"]["humaneval_harness"] = harness
        if not harness["ok"]:
            BG.write_json(args.json, report)
            raise SystemExit(f"the HumanEval harness is broken: canonical pass rate {harness['canonical_pass_rate']}, "
                             f"stub pass rate {harness['stub_pass_rate']} (failed: {harness['canonical_failed'][:5]})")

    from jepa.encoder import pick_device

    device = str(pick_device(args.device))
    log(f"loading {args.checkpoint} as the shipped assistant on {device}")
    mind, kwargs, provenance = load_product_mind(args.checkpoint, args.worth, device)
    report["product"]["mind_load"] = {k: v for k, v in kwargs.items()}
    report["product"]["resolved_from"] = provenance
    report["product"]["bridge"] = mind.bridge.info
    report["controls"]["adapter_liveness"] = BG.adapter_liveness(mind.reader)
    if MUTANT in arms:
        report["controls"]["chat_adapter_liveness"] = chat_adapter_liveness(mind)
    if THINK in arms or BUDGETED in arms:
        report["controls"]["thinking_liveness"] = thinking_liveness(mind.reader.model.tok)
    if REF_THINK in arms:
        log(f"[{REF_THINK}] liveness: the template thinks and a {REF_LIVENESS_BUDGET}-token budget closes a block")
        report["controls"]["ref_think_liveness"] = ref_think_liveness(mind.reader.model)
    if paired_row:
        # Step 6's own controls, read on the flag path the arm thinks through and in the loaded tokenizer.
        S6 = _step6()
        report["controls"]["flag_thinking"] = S6.flag_thinking_control(mind.bridge)
        report["controls"]["early_stop"] = S6.early_stop_control(mind.bridge._tokenizer)
    specs = arm_specs(args.whole_turn)
    for arm in arms:
        if specs[arm].product:
            report["arm_settings"][arm]["effective"] = effective_settings(mind, specs[arm])
    report["loop_stop_per_arm"] = loop_stop_per_arm(report["arm_settings"])

    def save() -> None:
        report["seconds_total"] = round(time.time() - t_start, 1)
        write_run(args.json, report, item_ids, n_boot=args.boot, seed=args.seed, md=args.md)

    save()
    records = None
    if args.records:
        Path(args.records).parent.mkdir(parents=True, exist_ok=True)
        # Appended to on a resume, so a question cut off between its record and the next save of the
        # JSON can appear twice here; the JSON, which is what is scored, holds it once.
        records = open(args.records, "a" if resumed else "w", encoding="utf-8")
    try:
        run_all(report, items, arms, specs=specs, mind=mind,
                base_fn={BASE: lambda prompts: base_generate(mind.reader.model, prompts,
                                                             max_new_tokens=BASE_MAX_NEW_TOKENS),
                         REF_THINK: lambda prompts: base_think_generate(mind.reader.model, prompts)},
                base_batch=args.base_batch, exec_timeout=args.exec_timeout, records=records, save=save,
                save_every=max(1, args.save_every), log=log,
                checks=({PLAIN_BUDGETED: step7_assertion(expected, ledger)} if step7 else
                        {NOSYS_BUDGETED: step8_assertion(expected, ledger)} if step8 else None))
    except KeyboardInterrupt:
        save()
        log(f"interrupted: {args.json} holds every question finished; --resume continues it")
        return 130
    finally:
        if records is not None:
            records.close()
    report["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    save()
    log(render_markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
