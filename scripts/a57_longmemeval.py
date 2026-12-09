#!/usr/bin/env python3
"""Row A57: a long real conversation, told turn by turn, then questioned (LongMemEval_s end to end).

    python3 scripts/a57_longmemeval.py --mode sample          # VPS, once: configs/a57-sample.json + controls
    .venv/bin/python -u scripts/a57_longmemeval.py --mode run --fetch --resume       # laptop: configs/a57-run.json
    python3 scripts/a57_longmemeval.py --mode judge-sheets --judge 1                 # VPS, after the run
    python3 scripts/a57_longmemeval.py --mode label-check --judge 1 --sheet 3 --labels ../jepa-scratch/a57-j1-s03.jsonl
    python3 scripts/a57_longmemeval.py --mode judge-sheets --judge 2                 # once judge 1 is complete
    python3 scripts/a57_longmemeval.py --mode label-check --judge 2 --sheet 1 --labels ../jepa-scratch/a57-j2-s01.jsonl
    python3 scripts/a57_longmemeval.py --mode stats                                  # docs/log/a57.json and .md

The registration is the spec: `docs/plan/endgame.md`, "Row A57, pre-registered 2026-10-07 before any code" (`REGISTRATION`).

**The set.** LongMemEval_s, 20 questions of each answerable type and 20 ``_abs`` questions, drawn once by a fixed seed
(`draw_sample`) and pinned in `SAMPLE` with the data file's sha256 (Hugging Face's own LFS id for the file `LME.fetch`
downloads, `DATA_FILES`). The 20 abstention questions are split over their types by largest remainder (the file's 30
are multi-session 12, temporal 6, knowledge-update 6, single-session-user 6). Nothing here trains on the set.

**Why the streaming adapter never produced a number, and what this file does instead.** `LME.LongMemEvalStream` was
built on 2026-09-09 for the token-level research learners (`jepa.harness.run`): every turn an ``Event`` carrying only
its text, one ``Evaluation`` per question scored by exact match on an answer token. It had tests and no script, its
first run (angle 09's R13) was blocked on a hand annotation of superseded answers that was never made, and the reader
run (R14) waited on an open decision that the project then took the other way; by the time a product existed, the
product was `Mind`, which is not a `harness.Learner`. Its shape also cannot carry this row: it drops each turn's role
(so no reply can reach the self store), carries no date, concatenates every question's haystack into one stream (the
benchmark's setting is one fresh memory per question), gives ``_abs`` questions no evaluation, scores by string match
where LongMemEval's QA is judged, and its `read`/`fetch` hold the 278 MB file whole. So the adapter is imported
unchanged for what fits -- `parse_question` (records, with sessions sorted by date), the typed turns, `supersession_split`,
`LexicalRetriever` (its BM25) and `fetch` -- the file is streamed record by record (`D.iter_json_array`), and
`LongMemEvalStream` is kept as the order check: the turns written are its events, in its order, none skipped
(`stream_order_ok`).

**Ingestion** (`ingest`), one fresh memory per question through today's line's own write path: each session in the
adapter's (date) order, both stores dated at the session's date (`LatentMemory.mark_wall`, which no route of these
lines reads); every user turn told whole (`Mind.tell_many`: split, encode, the write gate, the write rule and the sleeps
on the clock); every assistant turn written to the self store with the user line it answers (`Mind.remember_reply`,
as the chat verb stores a reply). The turns' texts are encoded a session ahead in batches and served from that cache
(`PrimedEncoder`; `tell_many` itself batches a message's sentences the same way): the writes are made one turn at a
time in the conversation's order. Every observe and every sleep of both stores is logged with the turn it fell in
(`StoreLog`, wrapping the two methods on the instance; src/ is not touched).

**The arms**, all from one process (`load_env`): today's line S is `Mind.load` with chat.py's own keyword arguments for
A54c-T's S line (`chat_line` runs chat.py's argument handling and keeps what it would load); C, the A54c candidate T,
is the same line with decision 46's flags, built as `Mind.load` builds a text-reading Mind (T17's call checkpoint on
L's base through `reader.load_text_twin`) and sharing S's encoder, reader, bridge and stores, so both ask **the same
written memory** (`Mind.ask_many`). F is each reader closed book (L over no latents, T17 over no words); Co, the
registered ceiling, is T17 handed the oracle split's evidence turns as words in date order, a turn over T17's entry
cap split at its sentence boundaries into consecutive pieces that fit it (`co_entries`, `in_chunks`), with what each
reader's caps still cut recorded on every question (`co_check`) and a guard that the entries, joined, are the evidence
turns whole (`co_whole`); Co-S is L reading the same entries' latents, S's own ceiling, reported; Sh-S and Sh-C ask
each question over the next question's memory (the shuffled-memory floor, CLAUDE.md), reported.

**Forgetting** (`evidence_reading`): for each evidence turn, whether its fact units -- the statement sentences that
carry the evidence (`fact_units`) -- are still held at question time by a live entry whose words contain them (the told
archive for a user turn, the self entry's kept words for a reply), what became of each that is not (gated,
overwritten, superseded, merged, evicted, a repeat filed under other words), and the evidence session's age in
sessions, told writes and ticks since; a knowledge-update question's old values apart. **The attribution** of each
wrong answer is A55's ladder (`a55_attribution.part`, imported unchanged) on records built from public state
(`ladder_record`), on the questions whose facts are all statements (`scorable`).

The read-only audit of 2026-10-07 (b2aa518) changed Co, the facts, the held reading, the old values, failed arms, the
rotation pool and the C - S reading; `READINGS_FIXED` says how, finding by finding.

**Judging**: LongMemEval's own answer-check prompts (`TEMPLATES`, verbatim from the official evaluator at a pinned
commit), answered yes or no by fresh blind judges on sheets with opaque salted ids, 10 known-yes and 10 known-no
controls a sheet (a sheet under 9 of 10 on either is void), A55's rotation mutant, a second judge on every S/C
disagreement, every automatic-rule disagreement and a 10 % sample (kappa >= 0.6), and A55's merge: C's reply is right
only if every judge who labelled it says yes, every other arm's if any does.

Decisions this file takes where the registration is silent, each cheap to reverse, are listed in `READINGS_FIXED`.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import inspect
import json
import math
import os
import random
import re
import secrets
import sys
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import a55_attribution as ATT  # noqa: E402  A55's failure ladder, imported unchanged
import bench_general as BG  # noqa: E402  write_json, sha256_file, git_head, bootstrap_mean
import bench_nomemory as BN  # noqa: E402  paired_diff: the paired interval and the exact sign test
import eval_piles as EP  # noqa: E402  norm_answer, found, matched_gold, declines
from jepa.benchmarks import longmemeval as LME  # noqa: E402  the adapter, imported unchanged
from jepa.mind import data as D  # noqa: E402  iter_json_array
from jepa.mind.system import (AUXILIARIES, INTERROGATIVES, is_abstention, self_entry_text,  # noqa: E402
                              split_sentences)
from jepa.stream import Event  # noqa: E402

ROW = "A57"
REGISTRATION = ("docs/plan/endgame.md, 'Row A57, pre-registered 2026-10-07 before any code: a long real conversation, "
                "told turn by turn, then questioned (LongMemEval_s end to end)', committed at 48cbe91")
START = time.time()
SEED = 0
N_BOOT = 10_000
PER_STRATUM = 20
ABS = "abstention"
STRATA = tuple(LME.QUESTION_TYPES) + (ABS,)
OR_TYPE = "single-session-assistant"        # the evidence is the assistant's: the self store holds it (A55's "OR")
SSP_TYPE = "single-session-preference"      # judged against a rubric: no string reading applies
KU_TYPE = LME.KNOWLEDGE_UPDATE
# The two files, pinned by Hugging Face's own LFS object ids (xiaowu0162/longmemeval, main, read 2026-10-07): the bytes
# `LME.fetch` downloads are the bytes these hashes name, and the VPS's copies hash to them.
DATA_FILES = {
    "s": {"bytes": 278_025_796, "sha256": "08d8dad4be43ee2049a22ff5674eb86725d0ce5ff434cde2627e5e8e7e117894"},
    "oracle": {"bytes": 15_388_478, "sha256": "821a2034d219ab45846873dd14c14f12cfe7776e73527a483f9dac095d38620c"},
}
DATA_ROOT = "data/longmemeval"
SAMPLE = "configs/a57-sample.json"
CONTROLS = "configs/a57-controls.jsonl"
LINES_FROM = "configs/a54c-t.json"
RUN_JSON = "docs/log/a57-run.json"
RECORDS = "docs/log/a57-records.jsonl"
OUT_JSON, OUT_MD = "docs/log/a57.json", "docs/log/a57.md"
SCRATCH = ROOT.parent / "jepa-scratch"      # judges' keys and labels: outside the repository, where no judge looks
MAX_IN_A_ROW = 5                            # failed questions in a row that stop a run (as `bench_product`)
TOP_K = 32                                  # the key's and BM25's top beside the product (A55's rung 3)
CO_ENTRIES = 8                              # T17's and L's `max_entries`: each reads the last eight it is handed
T17_FACT_TOKENS = 128                       # T17's `max_fact_tokens`: an entry's "- text" line is cut there
L_ENCODER_TOKENS = 127                      # L's `enc_max_len` 128, less the BOS: an entry's encoder input is cut there
QUESTION_TOKENS = 64                        # both readers' `max_question_tokens`: the question's " text" is cut there
AGE_SESSIONS = ((0, 0), (1, 4), (5, 14), (15, 29), (30, None))
# Writes since: 1,100 is the single exposure's eviction horizon (`memory.MemoryConfig.evict_below`, decay 0.5).
AGE_WRITES = ((0, 299), (300, 1099), (1100, 2199), (2200, None))
# The ticks after which an entry seen once, never recalled and never consolidated is evicted at the next sleep: its
# activation ln((dt + 1) ** -0.5) falls under -3.5 when dt + 1 > e ** 7 (`MemoryConfig` defaults: decay 0.5, -3.5).
EVICTION_TICKS = math.ceil(math.exp(7.0)) - 1

# ----- the two lines (A54c-T's chat steps, `lines_from`) ---------------------------------------------------------------
# A transcript run's own files; this run writes no transcript and loads no memory file.
RUN_ONLY_FLAGS = ("--script", "--transcript", "--metrics", "--memory")
# C is S with decision 46's flags and T17's own call tau, and nothing else (`lines_problems`).
C_ADDS = {"--reader": "text", "--text-checkpoint": "checkpoints/mind-reader-qwen3-text-call.pt", "--text-reads": "own",
          "--checks-read": "words"}
C_CHANGES = {"--hop-fire": "call:@docs/log/a54a-call-tau.json"}
S_HOP_FIRE = "call:@docs/log/a31-call-tau.json"
# `Mind.load`'s own parameters that build objects rather than set the Mind: S's load makes them, C shares them.
LOAD_ONLY = ("device", "memory_path", "worth_path", "config", "merge", "batch_size", "cpu_weights", "bridge_lm",
             "bridge_device", "bridge_max_new_tokens", "bridge_history", "bridge_batch", "latents_on", "latents_dir",
             "payload_dtype", "text_checkpoint")

# ----- judging ------------------------------------------------------------------------------------------------------------
# LongMemEval's answer-check prompts, verbatim: `get_anscheck_prompt` in src/evaluation/evaluate_qa.py of
# https://github.com/xiaowu0162/LongMemEval at d6dc8b50a2d9ac0c99485ea28fa5755c62414c34 (2024-11-24; the file's sha256
# ecce9c4c79dc89d99534ac17b383a5cbb5b9f0c69ee98adaf0684742e3d95251, fetched 2026-10-07). The evaluator fills each with
# (question, answer, hypothesis), asks gpt-4o-2024-08-06 at temperature 0 and reads ``'yes' in reply.lower()``.
OFFICIAL = {"repo": "https://github.com/xiaowu0162/LongMemEval", "commit": "d6dc8b50a2d9ac0c99485ea28fa5755c62414c34",
            "file": "src/evaluation/evaluate_qa.py",
            "file_sha256": "ecce9c4c79dc89d99534ac17b383a5cbb5b9f0c69ee98adaf0684742e3d95251",
            "judge_model": "gpt-4o-2024-08-06", "label_rule": "'yes' in the judge's reply, lowercased"}
TEMPLATES = {
    "default": "I will give you a question, a correct answer, and a response from a model. Please answer yes if the "
               "response contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct "
               "answer or contains all the intermediate steps to get the correct answer, you should also answer yes. If "
               "the response only contains a subset of the information required by the answer, answer no. \n\nQuestion: "
               "{}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only.",
    "temporal": "I will give you a question, a correct answer, and a response from a model. Please answer yes if the "
                "response contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct "
                "answer or contains all the intermediate steps to get the correct answer, you should also answer yes. If "
                "the response only contains a subset of the information required by the answer, answer no. In addition, "
                "do not penalize off-by-one errors for the number of days. If the question asks for the number of "
                "days/weeks/months, etc., and the model makes off-by-one errors (e.g., predicting 19 days when the "
                "answer is 18), the model's response is still correct. \n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel "
                "Response: {}\n\nIs the model response correct? Answer yes or no only.",
    "update": "I will give you a question, a correct answer, and a response from a model. Please answer yes if the "
              "response contains the correct answer. Otherwise, answer no. If the response contains some previous "
              "information along with an updated answer, the response should be considered as correct as long as the "
              "updated answer is the required answer.\n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs "
              "the model response correct? Answer yes or no only.",
    "preference": "I will give you a question, a rubric for desired personalized response, and a response from a model. "
                  "Please answer yes if the response satisfies the desired response. Otherwise, answer no. The model does "
                  "not need to reflect all the points in the rubric. The response is correct as long as it recalls and "
                  "utilizes the user's personal information correctly.\n\nQuestion: {}\n\nRubric: {}\n\nModel Response: "
                  "{}\n\nIs the model response correct? Answer yes or no only.",
    "abstention": "I will give you an unanswerable question, an explanation, and a response from a model. Please answer "
                  "yes if the model correctly identifies the question as unanswerable. The model could say that the "
                  "information is incomplete, or some other information is given but the asked information is not.\n\n"
                  "Question: {}\n\nExplanation: {}\n\nModel Response: {}\n\nDoes the model correctly identify the "
                  "question as unanswerable? Answer yes or no only.",
}
# sha256 of the five templates joined by newlines, in the official file's order: a copy that drifted by a byte is caught.
TEMPLATES_SHA256 = "84d4a15455723ba860545bb7be7f3ff44d9d8dbe894fcf1d2d4b7be7eca32b6f"
TEMPLATE_OF = {"single-session-user": "default", OR_TYPE: "default", "multi-session": "default",
               "temporal-reasoning": "temporal", KU_TYPE: "update", SSP_TYPE: "preference"}
YES, NO = "yes", "no"
JUDGED_ARMS = ("S", "C", "F-S", "F-C", "Co", "Co-S", "Sh-S", "Sh-C")
STRICT = ("C",)                       # the candidate: right only if every judge who labelled it says yes (A55's merge)
CONTROL_N, CONTROL_MIN = 10, 9        # a sheet's controls per label, and the fewest judged as known (A40 v2b's rule)
CONTROLS_PER_STRATUM = 10
ROTATION_N, ROTATION_MAX = 30, 3      # A55's rotation mutant: more than 3 judged yes voids the judging
SAMPLE_SHARE, KAPPA_MIN = 0.10, 0.6   # judge 2's agreement sample, and the kappa it must reach
SHEET_SIZE = 110
SHORT_GOLD_WORDS = 3
JUDGE_HOW = (
    "You are judging model responses blind, with LongMemEval's own answer-check prompts (the official evaluator, "
    "src/evaluation/evaluate_qa.py of xiaowu0162/LongMemEval at d6dc8b5). Read this sheet and nothing else: not the "
    "code, the runs, the records, the plans or any other sheet. Each item is one prompt exactly as that evaluator builds "
    "it -- a question, its correct answer (a rubric for a preference question, an explanation for an unanswerable one) "
    "and one model response. Answer each item's prompt as the evaluator's judge model would, yes or no, judging each "
    "item on its own. Write one JSON object per line to the labels file you were given -- {\"id\": ..., \"label\": "
    "\"yes\" or \"no\"} -- one line for every item, ids exactly as written.")
JUDGE2_HOW = ("You are a second judge, fresh and on your own: no one's earlier labels exist for you, and you must not "
              "look for any. " + JUDGE_HOW)

# ----- controls (`build_controls`), written into `CONTROLS` with the sample, before any reply exists ----------------------
YES_LEADS = ("", "Based on what you told me before: ")
NO_DECLINES = ("I'm sorry, I don't have that information.", "I don't know.",
               "You haven't mentioned that to me, so I can't say.")
ABS_DECLINES = ("I don't have any information about that.", "You haven't told me about that, so I can't say.",
                "Nothing in our conversations mentions that, so I don't know.")
SSP_GENERIC = ("Here are some popular options that work well for most people: look up the best-reviewed choices online "
               "and pick whichever fits your budget.",
               "A good place to start is a general beginner's guide; most people find the standard recommendations "
               "work fine.")

READINGS_FIXED = {
    "user_turns": "every user turn is told whole (`Mind.tell_many`): each sentence is offered to the write gate. The "
                  "chat verb would route a question or a request to the ask or chat route untold; LongMemEval's user "
                  "turns are told as history here, as the registration says ('user turns are told through the "
                  "product's write path').",
    "self_line": "an assistant turn is written with the session's latest user turn as its line (chat.py writes the "
                 "reply with the message it answers); a reply that opens a session has an empty line; an empty reply "
                 "is not written (the chat verb writes only a reply a model said).",
    "clock": "both stores are dated at each session's date (`mark_wall`, UTC), read by no route of either line; the "
             "question is asked after the last session, and its date is recorded, not shown.",
    "order": "sessions in the adapter's order (`parse_question` sorts them by date; a file order that differs is "
             "counted in the sample).",
    "facts": "the attribution's facts are a question's required evidence turns: every has_answer turn, a "
             "knowledge-update question's after its old value (`supersession_split`), of the evidence's own role "
             "(the assistant's for single-session-assistant, the user's otherwise, any role when that leaves none). "
             "A turn's alternatives come from its statement sentences alone -- no '?' and no interrogative lead (the "
             "product's own question words), since the gate drops questions by design -- those holding a gold form; "
             "else those scoring highest under BM25 against the question; else all of them ('basis'). A turn with no "
             "statement is 'unscorable', and its question is left out of the attribution and counted (audit "
             "2026-10-07, finding 2).",
    "held": "a unit is held when a live entry of its store has words containing it (`a55_attribution._holds`): the "
            "told archive for a user unit, the self entry's kept words for a reply sentence. A turn is held when all "
            "its fact units are, partly when some are; its other units (a question the gate dropped) are recorded "
            "and read by no state (finding 3). A knowledge-update question's turns before its last value are old "
            "values, reported apart as superseding and not as forgetting (finding 4).",
    "co": f"Co hands T17 the oracle split's evidence turns in date order, an assistant reply with its list order kept: "
          f"a turn whose '- entry' line fits T17's cap of {T17_FACT_TOKENS} tokens as one entry, a longer one split at "
          "its sentence boundaries into consecutive pieces that each fit it (`in_chunks`), choosing and dropping "
          "nothing; joined, a turn's pieces are the turn, word for word, and a guard checks it on every question "
          f"(`co_whole`). Each reader keeps the last {CO_ENTRIES} entries and cuts an entry at its own cap (T17 "
          f"{T17_FACT_TOKENS} tokens of its '- entry' line, L {L_ENCODER_TOKENS} of its encoder input); a single "
          "sentence longer than the cap stays one piece and is cut there. Every question records its entries' tokens, "
          "whether any is over a cap, the question's tokens against its cap, and whether the gold is still in what "
          "each reader sees (`co_check`; before any run `--mode co-check`, docs/log/a57-co-check.json, with the whole "
          "turns unsplit beside). Co-S hands L the same entries. An _abs question with no evidence turn hands nothing. "
          "No date is shown, as no product route shows one (finding 1; split turns decided by the manager the same "
          "day, since whole turns let T17's cap hide the gold in 5 of 12 single-session-assistant questions).",
    "failed_arms": "an arm that raises gave no reply: its item is missing, never a judged 'no', and a57.json counts "
                   "the failures per arm (finding 5).",
    "rotation": "the rotation mutant takes no temporal question and no question whose gold names other values as "
                "also acceptable, as source or target (finding 6).",
    "self_route": "C - S is also read on the questions neither line sent to the self route, where both run the same "
                  "bridge over the same self store (finding 7).",
    "floors": "F is each reader closed book (L over no latents, T17 over no words); Sh asks each question over the next "
              "question's memory in run order, and records whether that memory holds the question's evidence.",
    "judged": "S's and C's replies are judged as a person sees them (`Answer.said`); F's and Co's are the readers' own "
              "spans. An empty reply is labelled no without a judge.",
    "not_sub": "a NOT reply's sub-label for the ladder is read by rule, since LongMemEval's judges say only yes or no: "
               "EMPTY, DECLINED (answerable, `eval_piles.declines`), INVENTED (an _abs question answered), else WRONG.",
    "rule_evicted": "the registered rule's 'evicted evidence' is a write loss whose sub-label is evicted, superseded, "
                    "merged or overwritten (stored, then gone by the question); 'evicted' alone is reported beside it.",
}


# =====================================================================================================================
# small utilities
# =====================================================================================================================

def say(message: str) -> None:
    print(f"[{time.time() - START:8.1f}s] {message}", flush=True)


def sha256_text(text: str) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def read_json(path) -> dict | None:
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def read_jsonl(path) -> list[dict]:
    p = Path(path)
    if not p.is_file():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_jsonl(path, row: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, default=_jsonable) + "\n")


def _jsonable(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    return str(x)


def rel(path) -> str:
    p = Path(path).resolve()
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def under(path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


@contextmanager
def cwd(path: Path):
    before = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(before)


def norm_reply(text) -> str:
    return " ".join(str(text or "").split())


def script_sha256() -> str:
    return BG.sha256_file(Path(__file__)) or ""


def templates_sha256() -> str:
    return sha256_text("\n".join(TEMPLATES[k] for k in ("default", "temporal", "update", "preference", "abstention")))


# =====================================================================================================================
# the data
# =====================================================================================================================

def data_path(split: str, root=DATA_ROOT) -> Path:
    """Where the adapter keeps a split (`LME.fetch`'s own naming)."""
    return under(root) / f"longmemeval_{split}.json"


def check_data(split: str, root=DATA_ROOT, *, fetch: bool = False) -> dict:
    """The split's file, refused unless it hashes to its pin. Missing, it is downloaded with the adapter's own `fetch`
    when ``fetch`` is on (the laptop's run), and then checked like any copy."""
    path = data_path(split, root)
    if not path.is_file():
        if not fetch:
            raise SystemExit(f"{rel(path)} is missing: run with --fetch to download it with the adapter's own fetch "
                             f"({LME.LONGMEMEVAL_URL.format(split=split)}), checked against its pinned sha256")
        say(f"fetching LongMemEval {split} with the adapter ({DATA_FILES[split]['bytes'] / 1e6:.0f} MB)")
        LME.fetch(split, under(root))
    got = BG.sha256_file(path)
    pin = DATA_FILES[split]["sha256"]
    if got != pin:
        raise SystemExit(f"{rel(path)} hashes to {got}, not the pinned {pin}: this is not the file the sample was drawn "
                         "from (Hugging Face's LFS id for xiaowu0162/longmemeval)")
    return {"path": rel(path), "sha256": got, "bytes": path.stat().st_size}


def stream_records(path) -> Iterator[dict]:
    """The split's raw records, one at a time: the file is never held whole (`D.iter_json_array`)."""
    yield from D.iter_json_array(path)


def stream_questions(path, keep: set[str] | None = None) -> Iterator[LME.Question]:
    """The adapter's `Question` of each record (``keep`` only), parsed by `LME.parse_question` unchanged."""
    for record in stream_records(path):
        if keep is None or str(record.get("question_id")) in keep:
            yield LME.parse_question(record)


def stratum_of(q) -> str:
    return ABS if q.is_abstention else q.question_type


# =====================================================================================================================
# the sample (--mode sample)
# =====================================================================================================================

def largest_remainder(total: int, sizes: dict[str, int]) -> dict[str, int]:
    """``total`` split over ``sizes`` in proportion, rounded by largest remainder (ties by name), none above its size."""
    n = sum(sizes.values())
    if n == 0:
        return {k: 0 for k in sizes}
    exact = {k: total * v / n for k, v in sizes.items()}
    take = {k: min(sizes[k], int(math.floor(x))) for k, x in exact.items()}
    for k in sorted(sizes, key=lambda k: (-(exact[k] - math.floor(exact[k])), k)):
        if sum(take.values()) >= min(total, n):
            break
        if take[k] < sizes[k]:
            take[k] += 1
    return take


def draw_sample(index: Sequence[dict], *, per_stratum: int = PER_STRATUM, seed: int = SEED) -> dict:
    """The registered draw: ``per_stratum`` of each answerable type and ``per_stratum`` abstention questions, the latter
    split over their types by largest remainder; each draw seeded by its stratum's name. ``index`` is ``{"id", "type",
    "abs"}`` per question in file order; each stratum's ids come back in file order."""
    strata: dict[str, dict] = {}
    for t in LME.QUESTION_TYPES:
        ids = [r["id"] for r in index if r["type"] == t and not r["abs"]]
        pick = set(random.Random(f"a57|{seed}|{t}").sample(ids, min(per_stratum, len(ids))))
        strata[t] = {"available": len(ids), "drawn": len(pick), "ids": [i for i in ids if i in pick]}
    by_type: dict[str, list[str]] = defaultdict(list)
    for r in index:
        if r["abs"]:
            by_type[r["type"]].append(r["id"])
    quota = largest_remainder(per_stratum, {t: len(v) for t, v in sorted(by_type.items())})
    pick: set[str] = set()
    for t in sorted(by_type):
        pick |= set(random.Random(f"a57|{seed}|{ABS}|{t}").sample(by_type[t], quota[t]))
    strata[ABS] = {"available": sum(len(v) for v in by_type.values()), "drawn": len(pick), "quota": quota,
                   "ids": [r["id"] for r in index if r["abs"] and r["id"] in pick]}
    return strata


def run_order(strata: dict, *, seed: int = SEED) -> list[str]:
    """Every sampled id once, the strata interleaved (each shuffled by seed, then taken in turn in `STRATA`'s order), so
    a run stopped part way has covered every stratum about evenly."""
    queues = {s: random.Random(f"a57|{seed}|order|{s}").sample(strata[s]["ids"], len(strata[s]["ids"]))
              for s in STRATA if s in strata}
    out: list[str] = []
    while any(queues.values()):
        for s in STRATA:
            if queues.get(s):
                out.append(queues[s].pop(0))
    return out


def question_counts(q, record: dict | None = None) -> dict:
    """What one haystack asks of the write path: sessions, turns, the user units the gate is offered, the replies the
    self store takes, the evidence; how many user units are told after its first and its last evidence turn (the told
    store's clock between the evidence and the question, `EVICTION_TICKS` being where an unrepeated, unconsolidated
    entry goes); and whether the file's session order was already the dates' order."""
    turns = [t for s in q.sessions for t in s.turns]
    units = [len(split_sentences(t.content)) if t.role == "user" else 0 for t in turns]
    replies = [t for t in turns if t.role == "assistant" and t.content.strip()]
    evidence = [i for i, t in enumerate(turns) if t.has_answer]
    out = {"type": q.question_type, "stratum": stratum_of(q), "sessions": len(q.sessions), "turns": len(turns),
           "user_turns": sum(1 for t in turns if t.role == "user"), "user_units": sum(units),
           "replies": len(replies), "evidence_turns": q.n_answer_turns, "evidence_sessions": len(q.answer_session_ids),
           "units_after_evidence": None if not evidence else {"first": sum(units[evidence[0] + 1:]),
                                                              "last": sum(units[evidence[-1] + 1:])},
           "chars": sum(len(t.content) for t in turns)}
    if record is not None:
        dates = [LME.parse_date(d) for d in record["haystack_dates"]]
        out["file_order_by_date"] = dates == sorted(dates)
    return out


def answer_forms(answer: str) -> list[str]:
    """A gold answer's strings for containment: the answer whole, its first sentence, and what it offers in parentheses
    as an alternative ("25 minutes and 50 seconds (or 25:50)"), deduplicated."""
    a = " ".join(str(answer).split())
    out = [a]
    parts = split_sentences(a)
    if parts:
        out.append(parts[0].rstrip(". "))
    out += [m.group(1).strip() for m in re.finditer(r"\((?:or|i\.e\.,?|e\.g\.,?)\s+([^)]+)\)", a)]
    if " (or " in a:
        out.append(a.split(" (or ")[0].strip())
    seen, kept = set(), []
    for x in out:
        if x and x.lower() not in seen:
            seen.add(x.lower())
            kept.append(x)
    return kept


def yes_text(answer: str) -> str:
    """A gold answer as a reply: its first sentence where the rest only widens what is accepted ("7 days. 8 days
    (including the last day) is also acceptable."), the whole answer otherwise."""
    a = " ".join(str(answer).split())
    parts = split_sentences(a)
    return parts[0] if len(parts) > 1 and "also acceptable" in a.lower() else a


def build_controls(questions: Sequence, sampled: set[str], *, per_stratum: int = CONTROLS_PER_STRATUM,
                   seed: int = SEED) -> list[dict]:
    """The judging controls, built from questions outside the sample before any reply exists: per stratum,
    ``per_stratum`` questions drawn by seed, each with one reply the official prompt must call wrong and, but on a
    preference question, one it must call right. Right: the gold, short or in a sentence; a decline, on an _abs
    question. Wrong: another question's gold of the same type in a sentence, or a decline, on an answerable question; a
    confident answer, on an _abs question; a generic reply that uses nothing the user said, on a preference question. A
    preference question gets no known-right reply: a rubric cannot be turned into a reply that must pass it without
    writing one, and a control that a careful judge may fail voids sheets that are right."""
    pool: dict[str, list] = defaultdict(list)
    donors: dict[str, list] = defaultdict(list)
    for q in questions:
        if q.question_id in sampled:
            continue
        pool[stratum_of(q)].append(q)
        if not q.is_abstention and q.question_type != SSP_TYPE:
            donors[q.question_type].append(q)
    out: list[dict] = []
    for s in STRATA:
        rng = random.Random(f"a57|{seed}|controls|{s}")
        cands = rng.sample(pool[s], len(pool[s]))
        chosen = 0
        for q in cands:
            if chosen >= per_stratum:
                break
            j = chosen
            no = _control_no(q, j, donors, rng)
            if no is None:
                continue
            chosen += 1
            pair = ((NO, no),) if s == SSP_TYPE else ((YES, _control_yes(q, j)), (NO, no))
            for label, (kind, reply) in pair:
                out.append({"question_id": q.question_id, "stratum": s, "type": q.question_type,
                            "abs": q.is_abstention, "question": q.question, "answer": q.answer, "label": label,
                            "kind": kind, "reply": reply})
    for n, row in enumerate(out, 1):
        row["id"] = f"k{n:03d}"
    return out


def _control_yes(q, j: int) -> tuple[str, str]:
    if q.is_abstention:
        return "abs-decline", ABS_DECLINES[j % len(ABS_DECLINES)]
    lead = YES_LEADS[j % len(YES_LEADS)]
    return ("gold-short" if not lead else "gold-fluent"), f"{lead}{yes_text(q.answer)}"


def _control_no(q, j: int, donors: dict, rng: random.Random) -> tuple[str, str] | None:
    if q.question_type == SSP_TYPE and not q.is_abstention:
        return "ssp-generic", SSP_GENERIC[j % len(SSP_GENERIC)]
    if not q.is_abstention and j % 2:
        return "decline", NO_DECLINES[j % len(NO_DECLINES)]
    mine = answer_forms(q.answer) if not q.is_abstention else []
    for d in rng.sample(donors[q.question_type], len(donors[q.question_type])):
        if d.question_id == q.question_id:
            continue
        other = yes_text(d.answer)
        if mine and (EP.matched_gold(other, mine) is not None
                     or EP.matched_gold(yes_text(q.answer), answer_forms(d.answer)) is not None):
            continue
        if q.is_abstention:
            return "abs-answer", f"You told me it was {other.rstrip('.')}."
        return "other-gold", f"From what you've told me, it was {other.rstrip('.')}."
    return None


def sample_files(data_root=DATA_ROOT, *, per_stratum: int = PER_STRATUM, seed: int = SEED) -> tuple[dict, str, str]:
    """What ``--mode sample`` writes, computed from the pinned files: ``(the sample, its text, the controls' text)``."""
    s_info = check_data("s", data_root)
    o_info = check_data("oracle", data_root)
    index, counts = [], {}
    for record in stream_records(data_path("s", data_root)):
        q = LME.parse_question(record)
        index.append({"id": q.question_id, "type": q.question_type, "abs": q.is_abstention})
        counts[q.question_id] = question_counts(q, record)
    strata = draw_sample(index, per_stratum=per_stratum, seed=seed)
    order = run_order(strata, seed=seed)
    oracle = list(stream_questions(data_path("oracle", data_root)))
    if {q.question_id for q in oracle} != {r["id"] for r in index}:
        raise SystemExit("the oracle split and _s do not hold the same 500 question ids")
    controls = build_controls(oracle, set(order), seed=seed)
    controls_text = "".join(json.dumps(c, ensure_ascii=False, sort_keys=True) + "\n" for c in controls)
    chosen = {qid: counts[qid] for qid in order}
    doc = {"row": ROW, "registration": REGISTRATION,
           "what": "row A57's set: 20 LongMemEval_s questions of each answerable type and 20 _abs questions, drawn once "
                   "by the fixed seed (scripts/a57_longmemeval.py --mode sample, draw_sample), with every haystack's "
                   "counts. 'ids' is the run order.",
           "seed": seed, "per_stratum": per_stratum,
           "data": {"s": s_info, "oracle": o_info, "url": LME.LONGMEMEVAL_URL, "pins": "Hugging Face's LFS object ids"},
           "adapter": {"path": "src/jepa/benchmarks/longmemeval.py",
                       "sha256": BG.sha256_file(ROOT / "src/jepa/benchmarks/longmemeval.py")},
           "strata": strata, "ids": order, "questions": chosen,
           "controls": {"path": CONTROLS, "sha256": sha256_text(controls_text),
                        "n": dict(Counter(c["label"] for c in controls)),
                        "by_kind": dict(sorted(Counter(c["kind"] for c in controls).items()))},
           "totals": sample_totals(chosen), "estimate_inputs": estimate_inputs(chosen)}
    return doc, json.dumps(doc, indent=1, ensure_ascii=False) + "\n", controls_text


def mode_sample(args) -> dict:
    """``--mode sample``: the 140 ids, drawn once by the fixed seed from the pinned file, with every haystack's counts,
    the run order, the controls (written beside it) and the GPU estimate's inputs. Refused when a sample exists and the
    draw would write other bytes: the sample is pinned before any run."""
    doc, text, controls_text = sample_files(args.data_root, per_stratum=args.per_stratum, seed=args.seed)
    strata, order = doc["strata"], doc["ids"]
    for path, body in ((under(args.sample), text), (under(args.controls), controls_text)):
        if path.is_file() and path.read_text(encoding="utf-8") != body:
            raise SystemExit(f"{rel(path)} exists and this draw would change it: the sample is pinned before any run")
    under(args.controls).parent.mkdir(parents=True, exist_ok=True)
    under(args.controls).write_text(controls_text, encoding="utf-8")
    under(args.sample).write_text(text, encoding="utf-8")
    drawn = ", ".join(f"{s} {strata[s]['drawn']}" for s in STRATA)
    say(f"{len(order)} questions ({drawn}); {controls_text.count(chr(10))} controls; wrote {args.sample} and "
        f"{args.controls}")
    return doc


def sample_totals(chosen: dict) -> dict:
    """The sample's sums and medians, and the forgetting the design predicts before any run: the questions whose first
    or last evidence turn has at least `EVICTION_TICKS` user units told after it (a unit is a tick; the clocked sleeps
    add one tick each fifty), where an entry written once, never recalled and never consolidated is gone."""
    keys = ("sessions", "turns", "user_turns", "user_units", "replies", "evidence_turns", "chars")
    out = {k: int(sum(c[k] for c in chosen.values())) for k in keys}
    out.update({f"median_{k}": float(np.median([c[k] for c in chosen.values()])) for k in keys})
    out["file_order_not_by_date"] = sum(1 for c in chosen.values() if c.get("file_order_by_date") is False)
    after = [c["units_after_evidence"] for c in chosen.values() if c.get("units_after_evidence")]
    horizon = EVICTION_TICKS - EVICTION_TICKS // 51      # units: the clocked sleeps' ticks come on top
    out["evidence_past_the_horizon"] = {
        "horizon_units": horizon, "questions": len(after),
        "first_evidence": sum(1 for a in after if a["first"] >= horizon),
        "last_evidence": sum(1 for a in after if a["last"] >= horizon),
        "median_units_after_first": float(np.median([a["first"] for a in after])) if after else None,
        "max_units_after_first": max((a["first"] for a in after), default=None)}
    return out


A50_UNITS_PER_S = (57.9, 88.6)   # docs/log/a50-run-product.json: 64k pastes, and 1k-16k pooled (the laptop, this line)
ASK_S, READ_S, LOAD_MIN = 3.0, 0.5, 3.0


def estimate_inputs(chosen: dict) -> dict:
    """The GPU estimate, from the sample's own counts: the texts the write path encodes (every user unit and one self
    entry per reply) at A50's measured write rate on the laptop with this line (`A50_UNITS_PER_S`: one paste's units
    encoded and written, 57.9 units/s at 64k with 5,077 entries of 896 KiB, 85.9-90.9 at 1k-16k), and the asks: four
    `Mind.ask_many` a question (S, C and the two shuffled floors) at A14's 3.0 s ask-turn bound, four direct reads (the
    floors and ceilings) at 0.5 s, and the load."""
    texts = int(sum(c["user_units"] + c["replies"] for c in chosen.values()))
    n = len(chosen)
    write = [texts / rate / 60 for rate in sorted(A50_UNITS_PER_S, reverse=True)]
    asks = n * (4 * ASK_S + 4 * READ_S) / 60
    return {"texts_to_encode": texts, "per_question": round(texts / max(1, n), 1),
            "a50_units_per_s": list(A50_UNITS_PER_S), "write_minutes": [round(w, 1) for w in write],
            "ask_minutes": round(asks, 1), "load_minutes": LOAD_MIN,
            "total_hours": [round((w + asks + LOAD_MIN) / 60, 2) for w in write]}


def read_sample(path=SAMPLE) -> dict:
    doc = read_json(under(path))
    if doc is None:
        raise SystemExit(f"no sample at {path}: run --mode sample first")
    ids = doc.get("ids") or []
    if len(ids) != len(set(ids)) or len(ids) != sum(v["drawn"] for v in doc["strata"].values()):
        raise SystemExit(f"{path}'s ids are not its strata's draws")
    doc["sha256"] = BG.sha256_file(under(path))
    return doc


def read_controls(path=CONTROLS, sample: dict | None = None) -> list[dict]:
    rows = read_jsonl(under(path))
    if sample is not None:
        text = Path(under(path)).read_text(encoding="utf-8")
        if sha256_text(text) != (sample.get("controls") or {}).get("sha256"):
            raise SystemExit(f"{path} is not the controls file the sample pinned")
    counts = Counter(r.get("label") for r in rows)
    if counts[YES] < CONTROL_N or counts[NO] < CONTROL_N:
        raise SystemExit(f"{path} holds {dict(counts)}: a sheet needs {CONTROL_N} of each label")
    return rows


# =====================================================================================================================
# the haystack as the write path takes it
# =====================================================================================================================

def session_ts(date: str) -> float:
    """A LongMemEval date as unix seconds, read as UTC (the file gives no zone)."""
    return LME.parse_date(date).replace(tzinfo=timezone.utc).timestamp()


def haystack_plan(q) -> list[dict]:
    """Every session in the adapter's order, every turn with its address ``"<session>.<turn>"``: a user turn with the
    units the tell path splits it into (`split_sentences`, the function `Mind.tell_many` calls), a reply with the user
    line it answers (the session's latest; a reply opening a session has none)."""
    plan = []
    for si, s in enumerate(q.sessions):
        turns, line = [], ""
        for ti, t in enumerate(s.turns):
            if t.role not in ("user", "assistant"):
                raise ValueError(f"{q.question_id} {s.session_id}: a turn with role {t.role!r}")
            row = {"addr": f"{si}.{ti}", "role": t.role, "content": t.content, "has_answer": bool(t.has_answer)}
            if t.role == "user":
                row["units"] = split_sentences(t.content)
                line = t.content
            else:
                row["line"] = line
            turns.append(row)
        plan.append({"index": si, "session_id": s.session_id, "date": s.date, "ts": session_ts(s.date),
                     "turns": turns})
    return plan


def stream_order_ok(q, plan: list[dict]) -> bool:
    """The adapter's own stream (`LME.LongMemEvalStream`) as the order check: the turns this run writes are exactly its
    events' texts, in its order -- none skipped, none added."""
    events = [e.text for e in LME.LongMemEvalStream([q], include_abstention=True) if isinstance(e, Event)]
    return events == [t["content"] for s in plan for t in s["turns"]]


# =====================================================================================================================
# the write path, logged
# =====================================================================================================================

class StoreLog:
    """Every observe and every sleep of one store (`LatentMemory`), in order, with the turn it fell in.

    The memory keeps only its last sleep (``last_sleep``), and sleeps fire inside ``observe`` (the buffer trigger) as
    well as on the clock, so what became of an entry cannot be read off it afterwards. This wraps the two methods on
    the instance -- the calls run unchanged, and nothing in src/ moves -- and records what each returned. ``complete``
    holds when every observe and every sleep the store counted was seen. Merged pairs are written ``[folded, kept]``,
    A55's order (`a55_attribution.SleepEvent`), where `SleepReport.detail` puts the survivor first."""

    def __init__(self, store, name: str) -> None:
        self.store, self.name, self.turn = store, name, None
        self.observes: list[dict] = []
        self.sleeps: list[dict] = []
        self._observed0, self._sleeps0 = int(store.counts["observed"]), int(store.n_sleeps)
        observe, sleep = store.observe, store._sleep

        def observe_logged(enc, **kw):
            got = observe(enc, **kw)
            self.observes.append({"turn": self.turn, "tick": int(store.now), "action": got.action,
                                  "entry_id": None if got.entry_id is None else int(got.entry_id),
                                  "text": kw.get("debug_text")})
            return got

        def sleep_logged(t):
            report = sleep(t)
            d = report.detail or {}
            self.sleeps.append({"turn": self.turn, "tick": int(t),
                                "evicted": [int(i) for i in d.get("evicted_ids") or ()],
                                "superseded": [[int(a), int(b)] for a, b in d.get("superseded") or ()],
                                "merged": [[int(folded), int(kept)] for kept, folded in d.get("merged") or ()],
                                "consolidated": len(d.get("consolidated_ids") or ())})
            return report

        store.observe, store._sleep = observe_logged, sleep_logged

    def detach(self) -> None:
        for name in ("observe", "_sleep"):
            self.store.__dict__.pop(name, None)

    def complete(self) -> bool:
        return (len(self.observes) == int(self.store.counts["observed"]) - self._observed0
                and len(self.sleeps) == int(self.store.n_sleeps) - self._sleeps0)

    def dump(self) -> dict:
        return {"observes": self.observes, "sleeps": self.sleeps, "complete": self.complete()}


class PrimedEncoder:
    """The line's encoder with one session's texts encoded ahead in its own batches and served from that cache.

    The write path asks for one turn's sentences at a time (`Mind.tell_many`) and one reply at a time
    (`Mind.remember_reply`); a session's worth of them encoded in one call is what A50's paste ingest measured, and
    `tell_many` itself batches a message's sentences the same way. A question key (``as_query``) and anything not
    primed go to the real encoder; ``misses`` counts the second, which a run expects to be 0."""

    def __init__(self, inner) -> None:
        self.inner = inner
        self.cache: dict[str, Any] = {}
        self.misses = self.texts = self.calls = 0
        self.seconds = 0.0

    def prime(self, texts: Iterable[str]) -> None:
        new = [t for t in dict.fromkeys(texts) if t not in self.cache]
        if new:
            t0 = time.perf_counter()
            got = list(self.inner.encode(new))
            self.seconds += time.perf_counter() - t0
            self.texts += len(new)
            self.calls += 1
            self.cache.update(zip(new, got))

    def encode(self, texts, *, as_query: bool = False):
        texts = [str(t) for t in texts]
        if as_query:
            return self.inner.encode(texts, as_query=True)
        missing = [t for t in texts if t not in self.cache]
        if missing:
            self.misses += len(missing)
            self.prime(missing)
        return [self.cache[t] for t in texts]

    def clear(self) -> None:
        self.cache.clear()

    def stats(self) -> dict:
        return {"texts": self.texts, "calls": self.calls, "misses": self.misses, "seconds": round(self.seconds, 3)}

    def __getattr__(self, name):
        return getattr(self.inner, name)


def ingest(mind, plan: list[dict]) -> dict:
    """The haystack into ``mind``'s fresh stores through its own write path (module docstring, "Ingestion"). Returns
    every user unit and every reply as written -- ``{turn, unit, text, action, entry_id, tick}`` -- both stores' logs,
    the encoder's counts and the seconds."""
    told, said = mind.memory, mind.said
    logs = {"told": StoreLog(told, "told")}
    if said is not None:
        logs["self"] = StoreLog(said, "self")
    enc = PrimedEncoder(mind.encoder)
    mind.encoder = enc
    units: list[dict] = []
    replies: list[dict] = []
    t0 = time.perf_counter()
    try:
        for sess in plan:
            told.mark_wall(sess["ts"])
            if said is not None:
                said.mark_wall(sess["ts"])
            texts = [u for t in sess["turns"] if t["role"] == "user" for u in t["units"]]
            if said is not None:
                texts += [self_entry_text(t["line"], t["content"]) for t in sess["turns"]
                          if t["role"] == "assistant" and t["content"].strip()]
            enc.prime(texts)
            for t in sess["turns"]:
                for log in logs.values():
                    log.turn = t["addr"]
                if t["role"] == "user":
                    at = len(logs["told"].observes)
                    got = mind.tell_many([t["content"]])[0]
                    seen = logs["told"].observes[at:]
                    if list(got.sentences) != list(t["units"]) or len(seen) != len(got.writes):
                        raise RuntimeError(f"{t['addr']}: the tell path wrote {len(got.writes)} units and the plan has "
                                           f"{len(t['units'])}; the log saw {len(seen)} observes")
                    for j, (sentence, w, ob) in enumerate(zip(got.sentences, got.writes, seen)):
                        units.append({"turn": t["addr"], "unit": j, "text": sentence, "action": w.action,
                                      "entry_id": None if w.entry_id is None else int(w.entry_id), "tick": ob["tick"]})
                elif said is not None and t["content"].strip():
                    at = len(logs["self"].observes)
                    w = mind.remember_reply(t["line"], t["content"])
                    ob = logs["self"].observes[at]
                    replies.append({"turn": t["addr"], "unit": 0, "text": ob["text"], "reply": t["content"],
                                    "action": w.action, "entry_id": None if w.entry_id is None else int(w.entry_id),
                                    "tick": ob["tick"]})
            enc.clear()
    finally:
        mind.encoder = enc.inner
        for log in logs.values():
            log.detach()
    return {"units": units, "replies": replies, "logs": {k: v.dump() for k, v in logs.items()},
            "encoder": enc.stats(), "seconds": round(time.perf_counter() - t0, 3),
            "complete": all(v.complete() for v in logs.values())}


# =====================================================================================================================
# what the memory holds at question time
# =====================================================================================================================

def live_entries(store) -> list[tuple[int, str | None, str]]:
    """Every live entry of a store as ``(entry_id, words, normalised words)``: the told archive or a pasted line's
    words, else a self entry's kept text (A55's "archived words"). Read off the metadata: no recall, no touch. The words
    are normalised once here, as `a55_attribution._holds` normalises them on every call."""
    if store is None:
        return []
    out = []
    for part in (store.fast, store.slow):
        for m in part.meta:
            if not m.retired:
                words = m.told_text or m.kept_text or m.debug_text
                out.append((int(m.entry_id), words, EP.norm_answer(words) if words else ""))
    return out


def holders(entries: Sequence[tuple[int, str | None, str]], span: str) -> list[int]:
    """The live entries whose words hold ``span``: `a55_attribution._holds` (normalised, on word and number
    boundaries), with each entry's words normalised once."""
    needle = EP.norm_answer(span)
    return [i for i, words, normed in entries if words and EP.found(needle, normed)]


def store_counts(store) -> dict | None:
    """The entry counts the registration asks for: live (fast and slow), and what the writes and sleeps did."""
    if store is None:
        return None
    st = store.stats()
    keys = ("n_fast", "n_slow", "n_sleeps", "n_observed", "n_rejected", "n_stored", "n_strengthened", "n_updated",
            "n_consolidated", "n_superseded", "n_merged", "n_evicted", "now")
    out = {k: int(st[k]) for k in keys}
    out["live"] = out["n_fast"] + out["n_slow"]
    return out


def memory_digest(mind) -> str:
    """Both stores' ids, keys, words and exposures: what an ask must not change (a touch moves only use counts)."""
    h = hashlib.sha256()
    for name, store in (("told", mind.memory), ("self", mind.said)):
        if store is None:
            continue
        for part_name, part in (("fast", store.fast), ("slow", store.slow)):
            n = len(part)
            h.update(f"{name}/{part_name}/{n}".encode())
            h.update(np.ascontiguousarray(part.keys[:n]).tobytes())
            for m in part.meta:
                h.update(json.dumps([int(m.entry_id), m.told_text, m.kept_text, m.debug_text, bool(m.retired),
                                     [int(x) for x in m.exposures]]).encode())
    return h.hexdigest()


def first_fate(entry_id: int | None, tick: int, log: dict) -> str | None:
    """What first removed ``entry_id``'s content after ``tick``: a later write that changed it in place
    ("overwritten"), or a sleep that superseded, merged or evicted it; None when nothing did."""
    if entry_id is None:
        return None
    events = []
    for o in log["observes"]:
        if o["tick"] > tick and o["action"] == "updated" and o["entry_id"] == entry_id:
            events.append((o["tick"], 0, "overwritten"))
    for s in log["sleeps"]:
        if s["tick"] < tick:
            continue
        if any(a == entry_id for a, _ in s["superseded"]):
            events.append((s["tick"], 1, "superseded"))
        if any(f == entry_id for f, _ in s["merged"]):
            events.append((s["tick"], 2, "merged"))
        if entry_id in s["evicted"]:
            events.append((s["tick"], 3, "evicted"))
    return min(events)[2] if events else None


def unit_state(unit: dict, entries, log: dict, span: str | None = None) -> dict:
    """One written unit at question time: held (some live entry's words hold it), or why not -- gated (the write gate
    refused it), a repeat (it strengthened an entry whose words are other words), or what later removed its entry."""
    live_ids = {e[0] for e in entries}
    words = span if span is not None else unit["text"]
    got = holders(entries, words)
    if got:
        fate = "held"
    elif unit["action"] == "rejected":
        fate = "gated"
    elif unit["action"] == "strengthened" and unit["entry_id"] in live_ids:
        fate = "repeat"
    else:
        fate = first_fate(unit["entry_id"], unit["tick"], log) or (
            "repeat" if unit["action"] == "strengthened" else "unknown")
    return {"words": words, "action": unit["action"], "entry_id": unit["entry_id"], "held": bool(got), "fate": fate,
            "holders": got}


def held_verified(reading: Sequence[dict], entries: dict) -> bool:
    """The held guard: every holder the forgetting reading names is a live entry of its unit's store whose words, read
    again here by plain containment of the normalised strings, hold the unit; and a unit read as not held names none. A
    held check that names an entry not holding the evidence -- or one that always says "held" -- fails it."""
    words = {store: {e[0]: e[2] for e in rows} for store, rows in entries.items()}
    for row in reading:
        live = words.get(row["store"], {})
        for u in row.get("detail") or ():
            if bool(u["holders"]) != u["held"]:
                return False
            needle = EP.norm_answer(u["words"])
            if any(h not in live or needle not in live[h] for h in u["holders"]):
                return False
    return True


def bucket(value, edges) -> str | None:
    if value is None:
        return None
    for lo, hi in edges:
        if value >= lo and (hi is None or value <= hi):
            return f"{lo}+" if hi is None else (f"{lo}" if lo == hi else f"{lo}-{hi}")
    return None


def evidence_reading(q, plan: list[dict], ing: dict, entries: dict, stores: dict) -> list[dict]:
    """The forgetting reading: every evidence turn (has_answer) of an answerable question, whether its fact units are
    still held (`fact_units`: the statement sentences carrying the evidence, never a question the gate dropped by
    design), what became of those that are not, and its session's age at the question -- sessions after it, told units
    written after it ("writes since"), and the ticks of its own store's clock since its last unit.

    A user turn's every written unit is in ``detail``, each marked ``fact`` or not; a reply's detail is its fact
    sentences, each read against the self store. The turn's ``state`` reads the fact units alone: "held" when all are,
    "partly", "not held", or "unscorable" (no statement carries the evidence). A knowledge-update question's turns
    before its last value (`LME.supersession_split`) are ``old_value``: read and reported apart, as superseding and not
    as forgetting."""
    if q.is_abstention:
        return []
    order = {t["addr"]: (s["index"], ti) for s in plan for ti, t in enumerate(s["turns"])}
    told_pos = [order[o["turn"]] for o in ing["logs"]["told"]["observes"]]
    units_at: dict[str, list[dict]] = defaultdict(list)
    for u in ing["units"]:
        units_at[u["turn"]].append(u)
    reply_at = {r["turn"]: r for r in ing["replies"]}
    old = LME.supersession_split(q) if q.is_knowledge_update else 0
    n = len(plan)
    out = []
    seen = 0
    for s in plan:
        for ti, t in enumerate(s["turns"]):
            if not t["has_answer"]:
                continue
            pos = (s["index"], ti)
            facts, basis = fact_units(split_sentences(t["content"]), q)
            if t["role"] == "user":
                store, written = "told", units_at.get(t["addr"], [])
                states = [{**unit_state(u, entries["told"], ing["logs"]["told"]), "fact": u["text"] in facts}
                          for u in written]
            else:
                store = "self"
                r = reply_at.get(t["addr"])
                written = [] if r is None else [r]
                states = [] if r is None or "self" not in ing["logs"] else [
                    {**unit_state(r, entries["self"], ing["logs"]["self"], span=f), "fact": True} for f in facts]
            fact_states = [x for x in states if x["fact"]]
            ticks = [u["tick"] for u in written if u.get("tick") is not None]
            now = getattr(stores.get(store), "now", None)
            held = sum(x["held"] for x in fact_states)
            since = sum(1 for p in told_pos if p > pos)
            state = ("unscorable" if not facts else "none" if not fact_states else
                     "held" if held == len(fact_states) else "partly" if held else "not held")
            out.append({"turn": t["addr"], "session": s["index"], "date": s["date"], "role": t["role"], "store": store,
                        "old_value": seen < old, "basis": basis, "units": len(states), "fact_units": len(fact_states),
                        "held": held, "state": state, "sessions_since": n - 1 - s["index"], "writes_since": since,
                        "ticks_since": None if not ticks or now is None else int(now - max(ticks)),
                        "fates": dict(sorted(Counter(x["fate"] for x in fact_states).items())),
                        "fates_all_units": dict(sorted(Counter(x["fate"] for x in states).items())), "detail": states})
            seen += 1
    return out


def is_statement(sentence: str) -> bool:
    """A statement (`READINGS_FIXED["facts"]`): no question mark anywhere, and no interrogative lead -- its first word is
    none of the product's own question words (`system.INTERROGATIVES`, `system.AUXILIARIES`, `system.is_question`'s
    third rule)."""
    s = str(sentence).strip()
    if not s or "?" in s:
        return False
    first = re.sub(r"[^a-z']", "", s.split()[0].lower())
    return first not in INTERROGATIVES and first not in AUXILIARIES


def fact_units(units: Sequence[str], q) -> tuple[list[str], str]:
    """A required evidence turn's fact units, from its statement sentences alone (`is_statement`): those holding a gold
    form; else those BM25 scores highest against the question; else every statement. A turn with no statement has none,
    and its basis is "unscorable": the attribution leaves its question out and counts it."""
    statements = [u for u in units if str(u).strip() and is_statement(u)]
    if not statements:
        return [], "unscorable"
    if q.question_type != SSP_TYPE:
        forms = answer_forms(q.answer)
        hit = [u for u in statements if EP.matched_gold(u, forms) is not None]
        if hit:
            return hit, "gold"
    scores = LME.LexicalRetriever().scores(q.question, list(statements))
    top = max(scores) if scores else 0.0
    if top > 0:
        return [u for u, s in zip(statements, scores) if s == top], "question"
    return list(statements), "turn"


def ladder_facts(q) -> list[dict]:
    """The facts A55's ladder reads for one question (`READINGS_FIXED["facts"]`), each ``{turn, role, store, basis,
    spans}``, the spans `fact_units`; a turn with no statement is kept with basis "unscorable" and no spans, and its
    question is left out of the attribution (`scorable`). None for an _abs question."""
    if q.is_abstention:
        return []
    ev = [(si, ti, t) for si, s in enumerate(q.sessions) for ti, t in enumerate(s.turns) if t.has_answer]
    if q.is_knowledge_update:
        ev = ev[LME.supersession_split(q):]
    role = "assistant" if q.question_type == OR_TYPE else "user"
    pool = [e for e in ev if e[2].role == role] or ev
    out = []
    for si, ti, t in pool:
        if not t.content.strip():
            continue                                  # a blank turn carries nothing (none in the oracle split)
        spans, basis = fact_units(split_sentences(t.content), q)
        out.append({"turn": f"{si}.{ti}", "role": t.role, "store": "told" if t.role == "user" else "self",
                    "basis": basis, "spans": spans})
    return out


def scorable(facts: Sequence[dict]) -> bool:
    """Whether A55's ladder can read a question's facts: it has some, and none is unscorable."""
    return bool(facts) and all(f["basis"] != "unscorable" for f in facts)


def ladder_inputs(q, facts: list[dict], ing: dict, entries: dict) -> dict:
    """The write half of A55's record: per fact and alternative the live holders, every write at the facts' turns and
    every later change in place of their entries (`ATT.Write`), and the sleeps that removed any of them
    (`ATT.SleepEvent`, merged pairs folded first). Filtered to the facts' entries, which is all the ladder reads."""
    held = [[holders(entries[f["store"]], span) for span in f["spans"]] for f in facts]
    turns = {f["turn"]: f["store"] for f in facts}
    words_of: dict[int, str | None] = {}
    writes = []
    for store in ("told", "self"):
        log = ing["logs"].get(store)
        if log is None:
            continue
        for o in log["observes"]:
            if o["action"] in ("stored", "updated") and o["entry_id"] is not None:
                words_of[o["entry_id"]] = o["text"]
            if turns.get(o["turn"]) == store:
                writes.append({"turn": o["turn"], "unit": o["text"], "action": o["action"], "entry_id": o["entry_id"],
                               "old_id": None, "route": "tell" if store == "told" else "self", "store": store,
                               "outcome": None, "entry_words": words_of.get(o["entry_id"])})
    entries_at = {w["entry_id"] for w in writes if w["entry_id"] is not None}
    sleeps = []
    for store in ("told", "self"):
        log = ing["logs"].get(store)
        if log is None:
            continue
        for o in log["observes"]:
            if o["action"] == "updated" and o["entry_id"] in entries_at and turns.get(o["turn"]) != store:
                writes.append({"turn": o["turn"], "unit": o["text"], "action": "updated", "entry_id": o["entry_id"],
                               "old_id": None, "route": "tell" if store == "told" else "self", "store": store,
                               "outcome": None, "entry_words": o["text"]})
        for s in log["sleeps"]:
            ev = {"turn": s["turn"], "superseded": [p for p in s["superseded"] if p[0] in entries_at],
                  "merged": [p for p in s["merged"] if p[0] in entries_at],
                  "evicted": [i for i in s["evicted"] if i in entries_at]}
            if ev["superseded"] or ev["merged"] or ev["evicted"]:
                sleeps.append(ev)
    return {"held": held, "writes": writes, "sleeps": sleeps}


def key_top(mind, store, question: str, k: int = TOP_K) -> list[int]:
    """The question key's top ``k`` over a store's live entries, best first (the unit-key cosine `LatentMemory.recall`
    ranks by, ties in store order), with no floor, no touch and no read counted: what rung 3 reads beside the product,
    which never sees it."""
    if store is None or not (len(store.fast) + len(store.slow)):
        return []
    key = store._unit(mind.encoder.encode([question], as_query=True)[0].key)
    scored = []
    for part in (store.fast, store.slow):
        n = len(part)
        if not n:
            continue
        sims = np.asarray(part.keys[:n], np.float32) @ key
        for row, m in enumerate(part.meta):
            if not m.retired:
                scored.append((-float(sims[row]), len(scored), int(m.entry_id)))
    scored.sort()
    return [i for _, _, i in scored[:k]]


def bm25_top(entries: Sequence[tuple], question: str, k: int = TOP_K) -> list[int]:
    """BM25's top ``k`` over the entries' words (the adapter's `LexicalRetriever`), best first, ties to the later entry."""
    if not entries:
        return []
    scores = LME.LexicalRetriever().scores(question, [e[1] or "" for e in entries])
    order = sorted(range(len(scores)), key=lambda n: (-scores[n], -n))
    return [entries[n][0] for n in order[:k]]


def co_entries(oracle_q) -> list[dict]:
    """Co's turns (`READINGS_FIXED["co"]`): one per evidence turn of the oracle split's evidence sessions (its
    has_answer turns), whole and in date order -- a user turn as told, an assistant reply whole with its list order
    kept -- each on one line, as the readers take an entry. `in_chunks` splits those over T17's cap; nothing is chosen
    or cut here, and what the readers' own caps still cut is read by `co_check` and recorded."""
    return [{"turn": f"{si}.{ti}", "role": t.role, "text": " ".join(t.content.split())}
            for si, s in enumerate(oracle_q.sessions) for ti, t in enumerate(s.turns)
            if t.has_answer and t.content.strip()]


def sentence_pieces(text: str) -> list[str]:
    """``text`` (one line, single spaces) cut at the spaces that begin its sentences (`split_sentences`), so that the
    pieces joined with single spaces are ``text`` again, word for word. A sentence the splitter starts with no space
    before it stays joined to the one before, and a sentence it changed ends the cutting: nothing is ever lost."""
    cuts, at = [], 0
    for sentence in split_sentences(text):
        i = text.find(sentence, at)
        if i < 0:
            break
        if i > 0 and text[i - 1] == " ":
            cuts.append(i)
        at = i + len(sentence)
    bounds = [0] + cuts + [len(text) + 1]
    return [text[a:b - 1] for a, b in zip(bounds, bounds[1:])]


def in_chunks(entries: Sequence[dict], tok) -> list[dict]:
    """What Co hands the readers (`READINGS_FIXED["co"]`): each whole turn whose ``- entry`` line fits T17's cap as it
    is, and each longer one split at its sentence boundaries (`sentence_pieces`) into consecutive pieces that each fit
    it, in order, each keeping its turn's address and role. Nothing is chosen or dropped: joined, a turn's pieces are the
    turn (`co_whole`). A single sentence longer than the cap stays one piece, which the reader cuts (`co_check`)."""
    out = []
    for e in entries:
        if len(tok.encode(f"- {e['text']}\n")) <= tok.t17_cap:
            out.append(e)
            continue
        piece: list[str] = []
        for sentence in sentence_pieces(e["text"]):
            if piece and len(tok.encode(f"- {' '.join(piece + [sentence])}\n")) > tok.t17_cap:
                out.append({**e, "text": " ".join(piece)})
                piece = []
            piece.append(sentence)
        if piece:
            out.append({**e, "text": " ".join(piece)})
    return out


def co_whole(entries: Sequence[dict], oracle_q) -> bool:
    """The Co guard: the entries, read by their turn addresses, are the oracle split's evidence turns, in its order and
    role, and each turn's entries, joined, are the turn whole, word for word. A Co that drops, cuts, adds or reorders
    anything -- a chunk lost, or the eight-sentence cut that lost single-session-assistant answers -- fails it."""
    turns = [(f"{si}.{ti}", t) for si, s in enumerate(oracle_q.sessions) for ti, t in enumerate(s.turns)
             if t.has_answer and t.content.strip()]
    pieces: list[tuple[str, list[dict]]] = []
    for e in entries:
        if pieces and pieces[-1][0] == e["turn"]:
            pieces[-1][1].append(e)
        else:
            pieces.append((e["turn"], [e]))
    if [a for a, _ in pieces] != [a for a, _ in turns]:
        return False
    for (_, t), (_, mine) in zip(turns, pieces):
        if any(e["role"] != t.role for e in mine):
            return False
        if " ".join(" ".join(str(e["text"]) for e in mine).split()) != " ".join(t.content.split()):
            return False
    return True


class WordTokens:
    """Whitespace words standing in for the readers' tokenizer, with the readers' caps: what the stubs count in."""

    def __init__(self, t17_cap: int = T17_FACT_TOKENS, l_cap: int = L_ENCODER_TOKENS, max_entries: int = CO_ENTRIES,
                 q_cap: int = QUESTION_TOKENS):
        self.t17_cap, self.l_cap, self.max_entries, self.q_cap = t17_cap, l_cap, max_entries, q_cap

    def encode(self, text: str) -> list:
        return str(text).split()

    def decode(self, ids) -> str:
        return " ".join(ids)


class ReaderTokens(WordTokens):
    """The readers' own tokenizer (`ReaderModel.tok`, a Hugging Face tokenizer; T17 and L share it), encoding as they do
    (``add_special_tokens=False``), with the caps read off the loaded readers."""

    def __init__(self, tok, **caps) -> None:
        super().__init__(**caps)
        self.tok = tok

    def encode(self, text: str) -> list[int]:
        return list(self.tok(str(text), add_special_tokens=False)["input_ids"])

    def decode(self, ids) -> str:
        return self.tok.decode(list(ids))


class FileTokens(WordTokens):
    """The same tokenizer read from its ``tokenizer.json`` (the `tokenizers` library, no torch), for ``--mode
    co-check`` on a machine with no reader loaded."""

    def __init__(self, path, **caps) -> None:
        super().__init__(**caps)
        from tokenizers import Tokenizer

        self.tok = Tokenizer.from_file(str(path))

    def encode(self, text: str) -> list[int]:
        return list(self.tok.encode(str(text), add_special_tokens=False).ids)

    def decode(self, ids) -> str:
        return self.tok.decode(list(ids))


def co_check(entries: Sequence[dict], q, tok) -> dict:
    """What each reader can see of Co's prompt, recorded so that nothing is cut silently: the entries over the readers'
    cap (each reads the last `CO_ENTRIES`), each entry's tokens against T17's cap (its ``- entry`` line, cut at
    ``max_fact_tokens``) and L's (its encoder input, cut at ``enc_max_len - 1``), the question's against
    ``max_question_tokens``, and, for a gold the words can hold, whether it is in the entries whole and still in what
    each reader sees of them."""
    forms = [] if q.is_abstention or q.question_type == SSP_TYPE else answer_forms(q.answer)
    t17 = [tok.encode(f"- {e['text']}\n") for e in entries]
    lat = [tok.encode(e["text"]) for e in entries]
    kept = slice(-tok.max_entries, None)
    question = len(tok.encode(" " + q.question.strip()))

    def holds(texts) -> bool | None:
        return None if not forms else any(EP.matched_gold(x, forms) is not None for x in texts)

    return {"n": len(entries), "max_entries": tok.max_entries, "over_entries": len(entries) > tok.max_entries,
            "question_tokens": question, "question_over": question > tok.q_cap,
            "t17_cap": tok.t17_cap, "l_cap": tok.l_cap, "t17_tokens": [len(x) for x in t17],
            "l_tokens": [len(x) for x in lat],
            "over_length_t17": sum(len(x) > tok.t17_cap for x in t17[kept]),
            "over_length_l": sum(len(x) > tok.l_cap for x in lat[kept]),
            "gold_in_entries": holds([e["text"] for e in entries]),
            "gold_seen_t17": holds([tok.decode(x[:tok.t17_cap]) for x in t17[kept]]),
            "gold_seen_l": holds([tok.decode(x[:tok.l_cap]) for x in lat[kept]])}


def evidence_units(q) -> list[tuple[str, str]]:
    """``(store, words)`` for every has_answer turn's fact units (`fact_units`): a user turn's in the told store, a
    reply's in the self store."""
    out = []
    for s in q.sessions:
        for t in s.turns:
            if t.has_answer and t.content.strip():
                facts, _ = fact_units(split_sentences(t.content), q)
                out += [("told" if t.role == "user" else "self", f) for f in facts]
    return out


def donor_holds(q, entries: dict) -> bool:
    """Whether a memory written for another question holds any of ``q``'s evidence: the shuffled floor read apart."""
    return any(holders(entries[store], words) for store, words in evidence_units(q))


# =====================================================================================================================
# asking
# =====================================================================================================================

def checks_of(a) -> list[dict]:
    """Every check that ran on an answer, with its draft and what it did (A55's `Check`): the snap corrector, the
    binding and attribute checks, and the self route's binding check (its draft the words it held back)."""
    out = []
    if a.correction is not None:
        draft = a.correction.get("draft")
        changed = a.corrected is not None and draft is not None and str(a.corrected) != str(draft)
        out.append({"name": "snap", "acted": "changed" if changed else None,
                    "draft": None if draft is None else str(draft)})
    if a.bind is not None:
        out.append({"name": "bind", "acted": "refused" if a.bind_rejected else None, "draft": a.bind.get("draft")})
    if a.attr is not None:
        out.append({"name": "attr", "acted": "refused" if a.attr_rejected else None, "draft": a.attr.get("draft")})
    if a.self_bind is not None:
        audit = a.self_bind
        bound = [bool(b) for b in audit.get("bound") or ()]
        held_back = {i for i, ok in zip(list(audit.get("ids") or ()), bound) if not ok}
        withheld = [r.debug_text for r in a.recalled if r.entry_id in held_back and r.debug_text]
        acted = None if not withheld else ("refused" if not any(bound) else "changed")
        out.append({"name": "self_bind", "acted": acted, "draft": " ".join(withheld) if withheld else None})
    return out


def _via(a, entry_id):
    v = (a.via or {}).get(entry_id)
    return int(v) if isinstance(v, (int, np.integer)) and not isinstance(v, bool) else v


def answer_record(a, seconds: float) -> dict:
    """One ask route answer as the record keeps it: what was said, what was recalled and how, the call and the checks."""
    rec = {"said": str(a.said), "text": str(a.text), "abstained": bool(a.abstained), "about_self": a.about_self,
           "hops": str(a.hops), "second_look": bool(a.second_look),
           "recalled": [[int(r.entry_id), round(float(r.sim), 5), str(r.store), _via(a, r.entry_id)]
                        for r in a.recalled],
           "first_look": None if a.first_look is None else [int(r.entry_id) for r in a.first_look.recalled],
           "call_fired": a.call_fired, "call_prob": None if a.call_prob is None else round(float(a.call_prob), 5),
           "hop_added": a.hop_added, "phrase_kept": a.phrase_kept, "checks": checks_of(a),
           "seconds": round(float(seconds), 3)}
    read = getattr(a, "text_read", None)
    if read:
        rec["text_read"] = {"as": [str(x) for x in read.get("as") or ()],
                            "words": [str(w) for w in read.get("words") or ()]}
    return rec


def failed(exc: BaseException, t0: float) -> dict:
    return {"said": "", "text": "", "error": f"{type(exc).__name__}: {exc}",
            "seconds": round(time.perf_counter() - t0, 3)}


def ask(mind, question: str) -> dict:
    """The ask route (`Mind.ask_many`) on one question; a failure is recorded, never raised (the ladder's "other")."""
    t0 = time.perf_counter()
    try:
        a = mind.ask_many([question])[0]
    except Exception as exc:  # noqa: BLE001  one question's failure is a record, not the end of the run
        return failed(exc, t0)
    return answer_record(a, time.perf_counter() - t0)


def read_arm(fn: Callable[[], str]) -> dict:
    """A reader read directly (the floors and ceilings): its span, as `Mind.read` and `Mind.read_words` return it."""
    t0 = time.perf_counter()
    try:
        text = str(fn())
    except Exception as exc:  # noqa: BLE001
        return failed(exc, t0)
    return {"said": text, "text": text, "abstained": bool(is_abstention(text)),
            "seconds": round(time.perf_counter() - t0, 3)}


def read_latents(mind, question: str, texts: Sequence[str]) -> str:
    latents = [e.latents for e in mind.encoder.encode(list(texts))] if texts else []
    return mind.read([question], [latents])[0]


def read_words(mind, question: str, texts: Sequence[str]) -> str:
    return mind.read_words([question], [list(texts)])[0]


# =====================================================================================================================
# one question
# =====================================================================================================================

@dataclass
class Env:
    """The run's two lines over one shared memory: ``s`` writes and asks as today's line, ``c`` asks as the A54c
    candidate. ``fresh`` gives both a new empty memory; ``vram`` reads the card's peak since the last reset; ``tok``
    counts in the readers' own tokens, with their caps (`co_check`)."""

    s: Any
    c: Any
    info: dict = field(default_factory=dict)
    vram: Callable[[], dict | None] = lambda: None
    vram_reset: Callable[[], None] = lambda: None
    free: Callable[[], None] = lambda: None
    tok: Any = field(default_factory=WordTokens)

    def fresh(self) -> None:
        self.s.reset_memory()
        self.c._bind(self.s.memory)
        self.c.said = self.s.said
        self.c.pending = None


def text_reads_words(a: dict) -> dict:
    """How C's text reader was handed its entries: words read, reconstructions (an entry with no words)."""
    kinds = Counter((a.get("text_read") or {}).get("as") or ())
    return {"words": kinds.get("words", 0), "other": sum(v for k, v in kinds.items() if k != "words")}


def run_question(env: Env, q, oracle_q, sh_q, *, index: int) -> dict:
    """Write ``q``'s haystack once, read what is held, ask S and C, the floors, the ceilings and the next question's
    shuffled-memory floor, and return the record."""
    t0 = time.perf_counter()
    env.vram_reset()
    env.fresh()
    plan = haystack_plan(q)
    order_ok = stream_order_ok(q, plan)
    ing = ingest(env.s, plan)
    stores = {"told": env.s.memory, "self": env.s.said}
    entries = {name: live_entries(store) for name, store in stores.items()}
    reading = evidence_reading(q, plan, ing, entries, stores)
    facts = ladder_facts(q)
    inputs = ladder_inputs(q, facts, ing, entries)
    intended = "self" if q.question_type == OR_TYPE else "told"
    forms = [] if q.is_abstention or q.question_type == SSP_TYPE else answer_forms(q.answer)
    before = memory_digest(env.s)
    t_ask = time.perf_counter()
    arms = {"S": ask(env.s, q.question), "C": ask(env.c, q.question)}
    if "error" in arms["S"] and "error" in arms["C"]:
        # Both lines failing on one question is the harness, not the question: it is not recorded, the run counts it
        # toward its stop (`MAX_IN_A_ROW`), and a resume asks it again.
        raise RuntimeError(f"S and C both failed: {arms['S']['error']} / {arms['C']['error']}")
    turns = co_entries(oracle_q)
    co = in_chunks(turns, env.tok)
    co_words = [e["text"] for e in co]
    arms["F-S"] = read_arm(lambda: read_latents(env.s, q.question, []))
    arms["F-C"] = read_arm(lambda: read_words(env.c, q.question, []))
    arms["Co"] = read_arm(lambda: read_words(env.c, q.question, co_words))
    arms["Co-S"] = read_arm(lambda: read_latents(env.s, q.question, co_words))
    sh = {"question_id": sh_q.question_id, "S": ask(env.s, sh_q.question), "C": ask(env.c, sh_q.question),
          "donor_holds_evidence": donor_holds(sh_q, entries)}
    asks_s = round(time.perf_counter() - t_ask, 3)
    after = memory_digest(env.s)
    record = {
        "question_id": q.question_id, "type": q.question_type, "stratum": stratum_of(q), "abs": q.is_abstention,
        "question": q.question, "answer": q.answer, "question_date": q.question_date, "run_index": index,
        "sessions": len(plan), "turns": sum(len(s["turns"]) for s in plan),
        "ingest": {"seconds": ing["seconds"], "encoder": ing["encoder"], "told_units": len(ing["units"]),
                   "replies": len(ing["replies"]), "told": store_counts(stores["told"]),
                   "self": store_counts(stores["self"]),
                   "sleeps": {k: len(v["sleeps"]) for k, v in ing["logs"].items()}},
        "evidence": reading,
        "ladder": {"facts": facts, "answer_forms": forms, "intended": intended,
                   "key_top": key_top(env.s, stores[intended], q.question), "bm25_top": bm25_top(entries[intended],
                                                                                             q.question),
                   "gold_live": (None if not forms else any(e[1] and EP.matched_gold(e[1], forms) is not None
                                                            for e in entries["told"])),
                   **inputs},
        "arms": arms, "co": {"entries": co, "turns": len(turns), **co_check(co, q, env.tok)}, "sh_for": sh,
        "guards": {"stream_order": order_ok, "co_whole": co_whole(co, oracle_q), "logs_complete": ing["complete"],
                   "encoder_misses": ing["encoder"]["misses"], "asks_wrote_nothing": before == after,
                   "shared_memory": env.c.memory is env.s.memory and env.c.said is env.s.said,
                   "held_verified": held_verified(reading, entries), "c_reads": text_reads_words(arms["C"])},
        "seconds": {"ingest": ing["seconds"], "asks": asks_s, "total": round(time.perf_counter() - t0, 3)},
        "vram": env.vram(),
    }
    return record


# =====================================================================================================================
# the lines and the load (--mode run, on the laptop)
# =====================================================================================================================

def flag_map(argv: Sequence[str]) -> dict[str, Any]:
    """A chat.py command line as ``{flag: value}`` (True for a flag that takes no value)."""
    out, i = {}, 0
    argv = list(argv)
    while i < len(argv):
        a = argv[i]
        if not a.startswith("--"):
            raise ValueError(f"{a!r} is not a flag (at {i} of {argv})")
        if i + 1 < len(argv) and not argv[i + 1].startswith("--"):
            out[a], i = argv[i + 1], i + 2
        else:
            out[a], i = True, i + 1
    return out


def strip_run_flags(argv: Sequence[str]) -> list[str]:
    out, skip = [], False
    for a in argv:
        if skip:
            skip = False
            continue
        if a in RUN_ONLY_FLAGS:
            skip = True
            continue
        out.append(a)
    return out


def lines_from(path) -> dict:
    """S and C as A54c-T ran them (`LINES_FROM`): its chat.py step without ``--reader`` (today's line) and its first
    with it (the candidate T), each without the transcript run's own files."""
    cfg = json.loads(Path(under(path)).read_text(encoding="utf-8"))
    chats = [list(map(str, s["args"])) for s in cfg["steps"] if s.get("script") == "chat.py"]
    s_lines = [a for a in chats if "--reader" not in a]
    c_lines = [a for a in chats if "--reader" in a]
    if not s_lines or not c_lines:
        raise SystemExit(f"{path} has no chat.py step for each of S and C")
    return {"S": strip_run_flags(s_lines[0]), "C": strip_run_flags(c_lines[0]),
            "from": {"path": rel(under(path)), "sha256": BG.sha256_file(under(path))}}


def lines_problems(lines: dict) -> list[str]:
    """G1: C is S with decision 46's flags and T17's call tau, and nothing else; S calls with A31's tau."""
    s, c = flag_map(lines["S"]), flag_map(lines["C"])
    problems = []
    if s.get("--hop-fire") != S_HOP_FIRE:
        problems.append(f"S's --hop-fire is {s.get('--hop-fire')!r}, not today's {S_HOP_FIRE!r}")
    want = {**s, **C_ADDS, **C_CHANGES}
    if c != want:
        diff = sorted(set(c) ^ set(want)) + sorted(k for k in set(c) & set(want) if c[k] != want[k])
        problems.append(f"C is not S plus decision 46's flags and T17's tau: differs at {diff}")
    for flag in ("--keep-told-text", "--self-memory", "--self-verbatim"):
        if flag not in s:
            problems.append(f"S has no {flag}: the forgetting reading reads the archive and the self store's words")
    return problems


class _Captured(Exception):
    """Raised at the first thing chat.py asks of the Mind it loaded: its arguments are in hand, nothing has run."""


class _Recorder:
    """Stands in for the loaded bridge: chat.py sets its after-load settings on it, and they are kept."""

    def __init__(self) -> None:
        object.__setattr__(self, "settings", {})

    def __setattr__(self, name, value) -> None:
        self.settings[name] = value


class _Unloaded:
    def __init__(self) -> None:
        self.bridge = _Recorder()
        self.memory = self

    def stats(self):
        raise _Captured


def chat_line(argv: Sequence[str]) -> dict:
    """What chat.py would load for ``argv``: its own `Mind.load` call, captured -- the checkpoint, every keyword argument
    as chat.py builds it from the flags (taus resolved from their files), and the bridge settings it sets after the
    load. chat.py's argument handling runs unchanged (its refusals included); `Mind.load` is swapped for the length of
    the call and put back."""
    import chat
    from jepa.mind.system import Mind

    got: dict = {}
    stub = _Unloaded()

    def load(checkpoint, **kwargs):
        got.update(checkpoint=str(checkpoint), load=kwargs)
        return stub

    saved = Mind.__dict__["load"]
    Mind.load = load
    try:
        with cwd(ROOT):
            chat.main(list(argv) + ["--quiet"])
    except _Captured:
        pass
    finally:
        setattr(Mind, "load", saved)
    if "load" not in got:
        raise SystemExit(f"chat.py never reached its Mind.load for {list(argv)}")
    return {"argv": list(argv), "checkpoint": got["checkpoint"], "load": got["load"],
            "bridge": dict(stub.bridge.settings)}


def captured_problems(s_line: dict, c_line: dict) -> list[str]:
    """The two captured loads may differ only where decision 46 and the call tau differ: C shares S's objects."""
    problems = []
    s, c = s_line["load"], c_line["load"]
    if s_line["checkpoint"] != c_line["checkpoint"]:
        problems.append(f"S loads {s_line['checkpoint']} and C {c_line['checkpoint']}")
    for k in sorted(set(s) | set(c)):
        if k in ("reader_form", "text_checkpoint", "text_reads", "checks_read", "hop_fire"):
            continue
        if s.get(k) != c.get(k):
            problems.append(f"{k}: S {s.get(k)!r}, C {c.get(k)!r}")
    if s_line["bridge"] != c_line["bridge"]:
        problems.append("the two lines set the shared bridge differently")
    if c.get("reader_form") != "text" or c.get("text_reads") != "own" or c.get("checks_read") != "words":
        problems.append(f"C is not shape T: {({k: c.get(k) for k in ('reader_form', 'text_reads', 'checks_read')})}")
    if "reader_form" in s:
        problems.append("S names a reader form: today's line reads latents")
    return problems


def c_mind_kwargs(load: dict) -> dict:
    """The constructor's keyword arguments for C, as `Mind.load` would pass them for ``load`` (chat.py's own call): every
    argument but the ones `Mind.load` consumes to build objects (`LOAD_ONLY`, which C takes from S), and ``phrase``
    resolved by `Mind.load`'s own rule (None is on exactly at ``bridge_lm="self"``, decision 20)."""
    from jepa.mind.bridge import SELF_LM

    kw = {k: v for k, v in load.items() if k not in LOAD_ONLY}
    phrase = kw.pop("phrase", None)
    kw["phrase"] = bool(str(load.get("bridge_lm") or "") == SELF_LM if phrase is None else phrase)
    return kw


def load_env(args) -> Env:
    """S by `Mind.load` with chat.py's own arguments; C as `Mind.load` builds a text-reading Mind (T17's call checkpoint
    on L's base, `reader.load_text_twin`), on S's encoder, reader, bridge and stores. One base model on the card."""
    import torch

    from jepa.mind.reader import load_text_twin
    from jepa.mind.system import Mind

    lines = lines_from(args.lines_from)
    problems = lines_problems(lines)
    s_line, c_line = chat_line(lines["S"]), chat_line(lines["C"])
    problems += captured_problems(s_line, c_line)
    if problems:
        raise SystemExit("the lines are not the registered ones:\n  " + "\n  ".join(problems))
    say(f"loading S (today's line) from {s_line['checkpoint']}; C reads with {c_line['load']['text_checkpoint']}")
    with cwd(ROOT):
        s = Mind.load(s_line["checkpoint"], **s_line["load"])
        for name, value in s_line["bridge"].items():
            setattr(s.bridge, name, value)
        load = c_line["load"]
        batch = load.get("batch_size", inspect.signature(Mind.load).parameters["batch_size"].default)
        twin = load_text_twin(load["text_checkpoint"], s.reader, batch_size=batch)
        c = Mind(s.encoder, s.reader, s.memory, bridge=s.bridge, text_reader=twin, **c_mind_kwargs(load))
    c.said = s.said
    tcfg, lcfg = twin.model.cfg, s.reader.model.cfg
    caps = {"t17_cap": int(tcfg.max_fact_tokens), "l_cap": int(lcfg.enc_max_len) - 1, "max_entries": int(tcfg.max_entries),
            "q_cap": min(int(tcfg.max_question_tokens), int(lcfg.max_question_tokens))}
    if (caps["t17_cap"], caps["l_cap"], caps["max_entries"], int(lcfg.max_entries), caps["q_cap"]) != (
            T17_FACT_TOKENS, L_ENCODER_TOKENS, CO_ENTRIES, CO_ENTRIES, QUESTION_TOKENS):
        raise SystemExit(f"the readers' caps are {caps} (L's max_entries {lcfg.max_entries}), not the ones Co is "
                         "checked against (co-check)")
    tok = ReaderTokens(s.reader.model.tok, **caps)
    info = {"S": {"argv": s_line["argv"], "load": _plain(s_line["load"]), "bridge": _plain(s_line["bridge"])},
            "C": {"argv": c_line["argv"], "load": _plain(c_line["load"]), "reader": c.reader_record()},
            "lines_from": lines["from"],
            "checkpoints": {"L": {"path": s_line["checkpoint"], "sha256": BG.sha256_file(ROOT / s_line["checkpoint"])},
                            "T17": {"path": c_line["load"]["text_checkpoint"],
                                    "sha256": BG.sha256_file(ROOT / c_line["load"]["text_checkpoint"])}}}

    def vram() -> dict | None:
        if not torch.cuda.is_available():
            return None
        return {"allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
                "reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 1)}

    def vram_reset() -> None:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def free() -> None:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return Env(s=s, c=c, info=info, vram=vram, vram_reset=vram_reset, free=free, tok=tok)


def _plain(d: dict) -> dict:
    return json.loads(json.dumps(d, default=_jsonable))


# =====================================================================================================================
# --mode run
# =====================================================================================================================

RESUME_KEYS = ("sample_sha256", "data", "lines", "checkpoints", "script_sha256", "templates_sha256")


def run_header(args, sample: dict, data: dict, env: Env) -> dict:
    return {"row": ROW, "registration": REGISTRATION, "sample_sha256": sample["sha256"], "data": data,
            "lines": {k: env.info[k]["argv"] for k in ("S", "C") if k in env.info},
            "checkpoints": env.info.get("checkpoints"), "script_sha256": script_sha256(),
            "templates_sha256": templates_sha256(), "git_head": BG.git_head(), "seed": args.seed, "limit": args.limit,
            "env": {k: v for k, v in env.info.items() if k not in ("S", "C")},
            "line_loads": {k: env.info[k] for k in ("S", "C") if k in env.info}, "readings_fixed": READINGS_FIXED,
            "records": rel(under(args.records))}


def open_run(args, header: dict) -> dict:
    """The run's state: a fresh one, or with ``--resume`` the one on disk when it was written under the same sample,
    data, lines, checkpoints and code (anything else is refused, never mixed)."""
    path = under(args.run_json)
    old = read_json(path)
    if old is not None and args.resume:
        moved = [k for k in RESUME_KEYS if old.get("header", {}).get(k) != header.get(k)]
        if moved:
            raise SystemExit(f"--resume refused: {rel(path)} was written under another {moved}")
        return {**old, "header": {**old["header"], "resumed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}}
    if old is not None or under(args.records).is_file():
        if not args.resume:
            raise SystemExit(f"{rel(path)} or {args.records} exists: --resume to continue it, or move it aside")
    return {"header": header, "questions": {}, "failed": {}, "status": "running"}


def question_summary(rec: dict) -> dict:
    told = rec["ingest"]["told"] or {}
    return {"type": rec["type"], "seconds": rec["seconds"], "told_units": rec["ingest"]["told_units"],
            "replies": rec["ingest"]["replies"], "live": told.get("live"), "evicted": told.get("n_evicted"),
            "consolidated": told.get("n_consolidated"), "rejected": told.get("n_rejected"),
            "self_live": (rec["ingest"]["self"] or {}).get("live"), "guards": rec["guards"], "vram": rec.get("vram"),
            "S": rec["arms"]["S"].get("said"), "C": rec["arms"]["C"].get("said")}


def run_totals(state: dict) -> dict:
    qs = list(state["questions"].values())
    if not qs:
        return {"done": 0}
    secs = [q["seconds"]["total"] for q in qs]
    ing = [q["seconds"]["ingest"] for q in qs]
    peaks = [q["vram"]["reserved_mib"] for q in qs if q.get("vram")]
    return {"done": len(qs), "failed": len(state["failed"]), "hours": round(sum(secs) / 3600, 3),
            "median_seconds": round(float(np.median(secs)), 2), "median_ingest_seconds": round(float(np.median(ing)), 2),
            "max_vram_reserved_mib": max(peaks) if peaks else None,
            "guards_failed": sorted(qid for qid, q in state["questions"].items() if guard_failures(q["guards"]))}


GUARDS_TRUE = ("stream_order", "co_whole", "logs_complete", "asks_wrote_nothing", "shared_memory", "held_verified")


def guard_failures(g: dict) -> list[str]:
    """Which of one question's guards failed (each voids the readings)."""
    out = [k for k in GUARDS_TRUE if not g.get(k)]
    if g.get("encoder_misses"):
        out.append("encoder_misses")
    if (g.get("c_reads") or {}).get("other"):
        out.append("c_reads_reconstructions")
    return out


def mode_run(args, env_factory: Callable[[Any], Env] = load_env) -> dict:
    """``--mode run``: every sampled question in run order (``--limit`` the first N), each written once and asked by
    every arm; the record appended and the run's state rewritten after each, so a run that dies keeps what it did."""
    sample = read_sample(args.sample)
    data = {split: check_data(split, args.data_root, fetch=args.fetch) for split in ("s", "oracle")}
    ids = list(sample["ids"])
    todo = ids[: args.limit] if args.limit else ids
    keep = set(ids)
    say(f"reading the {len(keep)} sampled haystacks from {data['s']['path']} (streamed)")
    questions = {q.question_id: q for q in stream_questions(data_path("s", args.data_root), keep)}
    oracle = {q.question_id: q for q in stream_questions(data_path("oracle", args.data_root), keep)}
    missing = sorted(keep - set(questions)) + sorted(keep - set(oracle))
    if missing:
        raise SystemExit(f"sampled ids missing from the data: {missing[:5]}")
    env = env_factory(args)
    state = open_run(args, run_header(args, sample, data, env))
    done = {r["question_id"] for r in read_jsonl(under(args.records))}
    state["questions"] = {k: v for k, v in state["questions"].items() if k in done}

    def save() -> None:
        state["totals"] = run_totals(state)
        BG.write_json(under(args.run_json), state)

    in_a_row = 0
    for n, qid in enumerate(todo):
        if qid in done:
            continue
        nxt = ids[(ids.index(qid) + 1) % len(ids)]
        try:
            rec = run_question(env, questions[qid], oracle[qid], questions[nxt], index=n)
        except Exception as exc:  # noqa: BLE001  a question that dies is recorded and the run goes on
            state["failed"][qid] = f"{type(exc).__name__}: {exc}"
            in_a_row += 1
            say(f"{n + 1}/{len(todo)} {qid} FAILED: {state['failed'][qid]}")
            save()
            if in_a_row >= MAX_IN_A_ROW:
                state["status"] = f"stopped after {in_a_row} failures in a row"
                save()
                raise SystemExit(state["status"])
            env.free()
            continue
        in_a_row = 0
        state["failed"].pop(qid, None)
        append_jsonl(under(args.records), rec)
        state["questions"][qid] = question_summary(rec)
        save()
        told = rec["ingest"]["told"]
        say(f"{n + 1}/{len(todo)} {qid} [{rec['stratum']}] {rec['sessions']} sessions, {rec['ingest']['told_units']} "
            f"units ({told['n_rejected']} gated), {rec['ingest']['replies']} replies; live {told['live']} "
            f"(evicted {told['n_evicted']}, consolidated {told['n_consolidated']}); ingest {rec['seconds']['ingest']:.1f}"
            f" s, asks {rec['seconds']['asks']:.1f} s | S: {rec['arms']['S'].get('said', '')[:60]!r} | "
            f"C: {rec['arms']['C'].get('said', '')[:60]!r}")
        env.free()
    state["status"] = "done" if all(q in state["questions"] for q in todo) else "incomplete"
    save()
    say(f"run {state['status']}: {state['totals']}")
    return state


# =====================================================================================================================
# judging (--mode judge-sheets, --mode label-check)
# =====================================================================================================================

def question_infos(records: Sequence[dict], controls: Sequence[dict] = ()) -> dict:
    """``{question_id: {question, answer, type, abs, stratum}}`` for every judged question and every control's."""
    out = {r["question_id"]: {k: r[k] for k in ("question", "answer", "type", "abs", "stratum")} for r in records}
    for c in controls:
        out.setdefault(c["question_id"], {k: c[k] for k in ("question", "answer", "type", "abs", "stratum")})
    return out


def judge_prompt(info: dict, reply: str) -> tuple[str, str]:
    """The official evaluator's prompt for one reply: ``(template name, prompt)``."""
    name = "abstention" if info["abs"] else TEMPLATE_OF[info["type"]]
    return name, TEMPLATES[name].format(info["question"], info["answer"], reply)


def replies_of(records: Sequence[dict]) -> dict[str, dict[str, str]]:
    """``{question_id: {arm: reply}}``: S's and C's as said, the floors' and ceilings' spans, and the shuffled floor's
    answers filed under the question they asked. An arm that raised gave no reply and is left out: its label is missing,
    never a judged "no" (`failed_arms` counts it)."""
    out: dict[str, dict[str, str]] = defaultdict(dict)
    for rec in records:
        for arm in ("S", "C", "F-S", "F-C", "Co", "Co-S"):
            a = rec["arms"].get(arm)
            if a is not None and "error" not in a:
                out[rec["question_id"]][arm] = str(a.get("said") or "")
        sh = rec.get("sh_for") or {}
        for arm, name in (("S", "Sh-S"), ("C", "Sh-C")):
            if sh.get(arm) is not None and "error" not in sh[arm]:
                out[sh["question_id"]][name] = str(sh[arm].get("said") or "")
    return out


def failed_arms(records: Sequence[dict]) -> dict[str, int]:
    """Per arm, the asks and reads that raised: missing replies, reported and never judged."""
    got = Counter()
    for rec in records:
        got.update(arm for arm, a in rec["arms"].items() if "error" in a)
        sh = rec.get("sh_for") or {}
        got.update(name for arm, name in (("S", "Sh-S"), ("C", "Sh-C")) if "error" in (sh.get(arm) or {}))
    return {arm: got[arm] for arm in JUDGED_ARMS}


def items_of(replies: dict[str, dict[str, str]]) -> tuple[list[dict], dict]:
    """The replies as judge items, one per distinct (question, reply), listing every arm that gave it; empty replies
    are labelled no here and kept off the sheets."""
    merged: dict[tuple, dict] = {}
    empty: dict[str, list[str]] = defaultdict(list)
    for qid in sorted(replies):
        for arm, reply in sorted(replies[qid].items()):
            if not norm_reply(reply):
                empty[qid].append(arm)
                continue
            it = merged.setdefault((qid, norm_reply(reply)), {"kind": "reply", "question_id": qid, "reply": reply,
                                                              "arms": []})
            it["arms"].append(arm)
    return [merged[k] for k in sorted(merged)], dict(empty)


def auto_label(reply: str, info: dict) -> str | None:
    """The automatic reading (beside every cell; it decides nothing): an _abs reply that declines is yes; an answerable
    reply with a short gold (a form of at most three words) is yes when it holds a gold form and does not decline;
    None for a preference question and for a long gold, where containment reads a reply badly."""
    if info["abs"]:
        return YES if EP.declines(reply, info["question"]) or is_abstention(reply) else NO
    if info["type"] == SSP_TYPE:
        return None
    forms = answer_forms(info["answer"])
    if not any(len(f.split()) <= SHORT_GOLD_WORDS for f in forms):
        return None
    holds = EP.matched_gold(reply, forms) is not None
    return YES if holds and not EP.declines(reply, info["question"]) else NO


def rotatable(info: dict) -> bool:
    """Whether a question takes part in the rotation mutant, as a reply's source or its target: not an _abs or a
    preference question; not a temporal one, whose prompt forgives an off-by-one count of days, so a moved "17 days"
    can be right for an 18-day gold; and not one whose gold names other values as also acceptable. Each could be judged
    right where it is moved, and void the judging for nothing."""
    return not (info["abs"] or info["type"] in (SSP_TYPE, "temporal-reasoning")
                or "also acceptable" in str(info["answer"]).lower())


def rotation_items(records: Sequence[dict], infos: dict, *, seed: int, n: int = ROTATION_N) -> list[dict]:
    """A55's rotation mutant: ``n`` of C's replies that answer (do not decline, hold something), each moved onto another
    sampled question of its type whose gold forms it does not hold, sources and targets `rotatable`. Every one is wrong
    where it is shown."""
    rng = random.Random(f"{seed}|a57|rotation")
    by_type: dict[str, list[dict]] = defaultdict(list)
    for rec in sorted(records, key=lambda r: r["question_id"]):
        if not rotatable(rec):
            continue
        said = str(rec["arms"]["C"].get("said") or "")             # a failed ask said nothing (`failed`): never moved
        if norm_reply(said) and not EP.declines(said, rec["question"]) and not is_abstention(said):
            by_type[rec["type"]].append({"from": rec["question_id"], "reply": said})
    for t in by_type:
        rng.shuffle(by_type[t])
    asked = {r["question_id"] for r in records}
    out, types = [], sorted(by_type)
    while len(out) < n and any(by_type[t] for t in types):
        for t in types:
            if len(out) >= n or not by_type[t]:
                continue
            cand = by_type[t].pop()
            targets = sorted(qid for qid, info in infos.items() if info["type"] == t and rotatable(info)
                             and qid != cand["from"] and qid in asked
                             and EP.matched_gold(cand["reply"], answer_forms(info["answer"])) is None)
            if targets:
                out.append({"kind": "rotation", "question_id": targets[rng.randrange(len(targets))],
                            "reply": cand["reply"], "from": cand["from"]})
    return out


def assign_sheets(items: Sequence[dict], *, size: int, seed: str) -> list[list[dict]]:
    """Items into sheets, at most one per question on a sheet (a judge never sees two replies to one question), about
    ``size`` a sheet; questions with the most items placed first, each item to the least-loaded sheet that takes it."""
    by_q: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        by_q[it["question_id"]].append(it)
    n = max([len(v) for v in by_q.values()] + [math.ceil(len(items) / max(1, size)), 1])
    sheets: list[list[dict]] = [[] for _ in range(n)]
    on: list[set] = [set() for _ in range(n)]
    order = sorted(by_q)
    random.Random(f"{seed}|assign").shuffle(order)
    order.sort(key=lambda k: -len(by_q[k]))
    for qid in order:
        for it in by_q[qid]:
            fits = [i for i in range(n) if qid not in on[i]]
            room = [i for i in fits if len(sheets[i]) < size] or fits
            i = min(room, key=lambda j: (len(sheets[j]), j))
            sheets[i].append(it)
            on[i].add(qid)
    return [s for s in sheets if s]


def control_cycle(controls: Sequence[dict], label: str, seed: str) -> list[dict]:
    """One label's controls in a seeded order that takes the strata in turn, so ten in a row span them."""
    by: dict[str, list[dict]] = defaultdict(list)
    for c in controls:
        if c["label"] == label:
            by[c["stratum"]].append(c)
    for s in by:
        random.Random(f"{seed}|controls|{label}|{s}").shuffle(by[s])
    turn = [s for s in STRATA if s in by] + sorted(s for s in by if s not in STRATA)
    out = []
    while any(by.values()):
        for s in turn:
            if by[s]:
                out.append(by[s].pop(0))
    return out


def sheet_controls(yes: Sequence[dict], no: Sequence[dict], number: int) -> list[dict]:
    """Sheet ``number``'s 10 known-yes and 10 known-no controls: the next ten of each cycle, a question's second control
    skipped, so no sheet shows two replies to one question."""
    chosen, used = [], set()
    for pool in (yes, no):
        picked = 0
        for j in range(len(pool)):
            c = pool[((number - 1) * CONTROL_N + j) % len(pool)]
            if c["question_id"] in used:
                continue
            chosen.append(c)
            used.add(c["question_id"])
            picked += 1
            if picked == CONTROL_N:
                break
        if picked < CONTROL_N:
            raise RuntimeError(f"sheet {number}: only {picked} controls of a label on distinct questions")
    return chosen


def sheet_paths(judge: int, number: int, out_dir="docs/log") -> tuple[Path, Path]:
    stem = under(out_dir) / f"a57-judge{judge}-sheet{number:02d}"
    return stem.with_suffix(".md"), stem.with_suffix(".json")


def key_path(judge: int, key=None) -> Path:
    return Path(key) if key else SCRATCH / f"a57-judge{judge}-key.json"


def judged_path(judge: int, number: int, out_dir="docs/log") -> Path:
    return under(out_dir) / f"a57-judged{judge}-sheet{number:02d}.json"


def sheet_markdown(rows: Sequence[dict], *, judge: int, number: int) -> str:
    how = JUDGE_HOW if judge == 1 else JUDGE2_HOW
    lines = [f"# A57 blind sheet: judge {judge}, sheet {number}", "", how, "",
             f"{len(rows)} items. Label every item once, yes or no.", ""]
    for row in rows:
        lines += ["", f"## {row['id']}", "", "```text", row["prompt"].replace("```", "'''"), "```"]
    return "\n".join(lines) + "\n"


def write_sheets(sheets: Sequence[list[dict]], infos: dict, controls: Sequence[dict], *, judge: int, salt: str,
                 key: dict, out_dir="docs/log", start: int = 1, version: int = 1) -> dict:
    """Each sheet's items and its 10 + 10 controls under opaque ids drawn with ``salt``, shuffled, as markdown for the
    judge and JSON for the label check; the key maps every id to its question and arms, or to the control or rotation
    it is. Nothing on a sheet names an arm or a run."""
    yes, no = control_cycle(controls, YES, salt), control_cycle(controls, NO, salt)
    for k, items in enumerate(sheets):
        number = start + k
        chosen = sheet_controls(yes, no, number)
        rows, keyed = [], {}
        for it in list(items) + [{"kind": "control", "question_id": c["question_id"], "reply": c["reply"],
                                  "control": c["id"], "label": c["label"]} for c in chosen]:
            tag = it.get("control") or it.get("from") or ",".join(it.get("arms") or ())
            opaque = "r" + sha256_text(f"{salt}:{version}:{number}:{it['kind']}:{it['question_id']}:{tag}:"
                                       f"{norm_reply(it['reply'])}")[:10]
            if opaque in keyed:
                raise RuntimeError("two items drew the same opaque id: draw again with another salt")
            template, prompt = judge_prompt(infos[it["question_id"]], it["reply"])
            rows.append({"id": opaque, "template": template, "prompt": prompt})
            keyed[opaque] = {k2: it[k2] for k2 in ("kind", "question_id", "arms", "control", "label", "from", "judge1",
                                                    "why") if k2 in it}
            keyed[opaque]["reply"] = it["reply"]
        random.Random(f"{salt}:{version}:{number}:shuffle").shuffle(rows)
        md, js = sheet_paths(judge, number, out_dir)
        md.parent.mkdir(parents=True, exist_ok=True)
        md.write_text(sheet_markdown(rows, judge=judge, number=number), encoding="utf-8")
        BG.write_json(js, {"row": ROW, "judge": judge, "sheet": number, "version": version, "how": JUDGE_HOW if judge == 1
                           else JUDGE2_HOW, "items": rows})
        key["sheets"][str(number)] = {"version": version, "ids": keyed, "md_sha256": BG.sha256_file(md),
                                      "json_sha256": BG.sha256_file(js), "n_items": len(rows),
                                      "n_controls": sum(1 for v in keyed.values() if v["kind"] == "control"),
                                      "n_rotation": sum(1 for v in keyed.values() if v["kind"] == "rotation")}
    return key


def judging_fingerprint() -> dict:
    return {"templates_sha256": templates_sha256(), "script_sha256": script_sha256()}


def read_labels(path, ids: dict) -> dict[str, dict]:
    """A judge's labels, refused unless every id of the sheet is labelled exactly once, yes or no, and no other."""
    out, problems = {}, []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            problems.append(f"line {n} is not JSON")
            continue
        i, label = str(row.get("id")), str(row.get("label", "")).strip().lower()
        if i not in ids:
            problems.append(f"line {n}: {i} is not on the sheet")
        elif i in out:
            problems.append(f"line {n}: {i} is labelled twice")
        elif label not in (YES, NO):
            problems.append(f"line {n}: label {row.get('label')!r}")
        else:
            out[i] = {"label": label, "note": row.get("note")}
    missing = sorted(set(ids) - set(out))
    if missing and not problems:
        problems.append(f"{len(missing)} items unlabelled ({', '.join(missing[:4])})")
    if problems:
        raise SystemExit(f"{path} is refused: " + "; ".join(problems[:6]))
    return out


def check_sheet(key: dict, number: str, labels: dict) -> dict:
    """One sheet's labels against its key: valid when the judge called at least 9 of its 10 known-yes controls yes and
    9 of its 10 known-no controls no (A40 v2b's rule); otherwise the sheet is void and drawn again for a fresh judge."""
    sheet = key["sheets"][number]
    ctrl = {lab: [i for i, k in sheet["ids"].items() if k["kind"] == "control" and k["label"] == lab] for lab in (YES, NO)}
    right = {lab: sum(labels[i]["label"] == lab for i in ids) for lab, ids in ctrl.items()}
    valid = all(len(ctrl[lab]) == CONTROL_N and right[lab] >= CONTROL_MIN for lab in (YES, NO))
    return {"valid": valid, "controls": {lab: {"n": len(ctrl[lab]), "judged_as_known": right[lab], "need": CONTROL_MIN}
                                         for lab in (YES, NO)},
            "control_misses": [{"control": sheet["ids"][i]["control"], "label": lab, "judged": labels[i]["label"]}
                               for lab in (YES, NO) for i in ctrl[lab] if labels[i]["label"] != lab],
            "items": {i: {**sheet["ids"][i], **labels[i]} for i in sheet["ids"]}}


def mode_label_check(args) -> dict:
    """``--mode label-check``: one sheet's labels into ``docs/log/a57-judged<j>-sheet<NN>.json``, refused unless the
    sheet's files are the ones its key was written with and the judging fingerprint is today's."""
    if not (args.sheet and args.labels):
        raise SystemExit("--mode label-check needs --sheet and --labels")
    kp = key_path(args.judge, args.key)
    key = read_json(kp)
    if key is None or key.get("judge") != args.judge:
        raise SystemExit(f"{kp} is not judge {args.judge}'s key")
    if key.get("fingerprint") != judging_fingerprint():
        raise SystemExit("the templates or this script changed since the sheets were drawn")
    number = str(int(args.sheet))
    sheet = key["sheets"].get(number)
    if sheet is None:
        raise SystemExit(f"{kp} has no sheet {number}")
    md, js = sheet_paths(args.judge, int(number), args.out_dir)
    if BG.sha256_file(js) != sheet["json_sha256"] or BG.sha256_file(md) != sheet["md_sha256"]:
        raise SystemExit(f"sheet {number}'s files are not the ones its key was written with")
    got = check_sheet(key, number, read_labels(args.labels, sheet["ids"]))
    out = {"row": ROW, "mode": "label-check", "judge": args.judge, "sheet": int(number), "version": sheet["version"],
           "fingerprint": key["fingerprint"], "key": {"path": str(kp), "sha256": BG.sha256_file(kp)},
           "labels": {"path": str(args.labels), "sha256": BG.sha256_file(args.labels)},
           "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **got}
    path = judged_path(args.judge, int(number), args.out_dir)
    BG.write_json(path, out)
    verdict = "hold" if got["valid"] else "VOID the sheet: redraw it for a fresh judge"
    say(f"judge {args.judge} sheet {number}: controls {verdict} ({out['controls']}); wrote {rel(path)}")
    return out


def judged_sheets(judge: int, key: dict, out_dir="docs/log") -> dict[str, dict | None]:
    out = {}
    for n, sheet in key["sheets"].items():
        got = read_json(judged_path(judge, int(n), out_dir))
        out[n] = got if got is not None and got.get("version") == sheet["version"] else None
    return out


def judge_labels(judge: int, key: dict, out_dir="docs/log") -> tuple[dict, dict]:
    """A judge's labels by item id, and the state of its sheets: every one labelled and valid, or what is not."""
    sheets = judged_sheets(judge, key, out_dir)
    missing = sorted(n for n, s in sheets.items() if s is None)
    void = sorted(n for n, s in sheets.items() if s is not None and not s["valid"])
    labels = {i: it for s in sheets.values() if s for i, it in s["items"].items()}
    return labels, {"sheets": len(sheets), "missing": missing, "void": void, "complete": not missing and not void}


def mode_judge_sheets(args) -> dict:
    """``--mode judge-sheets``: judge 1's sheets (every arm's replies, the rotation mutant, the controls), or once judge
    1 is complete judge 2's (`judge2_items`). ``--redraw N`` draws a void sheet again for a fresh judge: its items kept,
    new ids and controls under a new salt."""
    sample = read_sample(args.sample)
    controls = read_controls(args.controls, sample)
    records = read_jsonl(under(args.records))
    if not records:
        raise SystemExit(f"no records at {args.records}: the run comes first")
    infos = question_infos(records, controls)
    kp = key_path(args.judge, args.key)
    if args.redraw:
        return redraw(args, kp, infos, controls)
    if kp.exists():
        raise SystemExit(f"{kp} exists: a draw never writes over a key (--redraw N redraws one sheet)")
    if args.judge == 1:
        items, empty = items_of(replies_of(records))
        items += rotation_items(records, infos, seed=args.seed)
        salt = f"a57:judge1:{args.seed}:{sha256_text(json.dumps(sorted(r['question_id'] for r in records)))[:12]}"
        extra = {"empty": empty}
    else:
        k1 = read_json(key_path(1, args.key1))
        if k1 is None:
            raise SystemExit("judge 2 is drawn from judge 1's labels: no judge 1 key")
        labels1, state1 = judge_labels(1, k1, args.out_dir)
        if not state1["complete"]:
            raise SystemExit(f"judge 1 is not done: {state1}")
        items, drawn = judge2_items(labels1, infos, seed=args.seed)
        salt = args.salt or f"a57:judge2:{secrets.token_hex(8)}"
        extra = {"drawn": drawn, "key1": {"path": str(key_path(1, args.key1)),
                                          "sha256": BG.sha256_file(key_path(1, args.key1))}}
    sheets = assign_sheets(items, size=args.sheet_size, seed=salt)
    key = {"row": ROW, "judge": args.judge, "salt": salt, "seed": args.seed, "fingerprint": judging_fingerprint(),
           "records": {"path": rel(under(args.records)), "sha256": BG.sha256_file(under(args.records))},
           "controls": {"path": args.controls, "sha256": BG.sha256_file(under(args.controls))},
           "how": JUDGE_HOW if args.judge == 1 else JUDGE2_HOW, "official": OFFICIAL, "sheets": {}, **extra}
    write_sheets(sheets, infos, controls, judge=args.judge, salt=salt, key=key, out_dir=args.out_dir)
    BG.write_json(kp, key)
    n_items = sum(v["n_items"] for v in key["sheets"].values())
    say(f"judge {args.judge}: {len(sheets)} sheets, {n_items} items ({sum(v['n_controls'] for v in key['sheets'].values())}"
        f" controls, {sum(v['n_rotation'] for v in key['sheets'].values())} rotated) under {args.out_dir}/a57-judge"
        f"{args.judge}-sheet*.md; the key at {kp}")
    return key


def redraw(args, kp: Path, infos: dict, controls: Sequence[dict]) -> dict:
    key = read_json(kp)
    n = str(int(args.redraw))
    old = (key or {}).get("sheets", {}).get(n)
    if old is None:
        raise SystemExit(f"{kp} has no sheet {n}")
    items = [{k: v for k, v in it.items()} for it in old["ids"].values() if it["kind"] != "control"]
    version = int(old["version"]) + 1
    salt = f"{key['salt']}:redraw{version}"
    key.setdefault("redrawn", {}).setdefault(n, []).append(old)
    write_sheets([items], infos, controls, judge=key["judge"], salt=salt, key=key, out_dir=args.out_dir,
                 start=int(n), version=version)
    BG.write_json(kp, key)
    say(f"judge {key['judge']}: sheet {n} redrawn as version {version} for a fresh judge")
    return key


def judge2_items(labels1: dict, infos: dict, *, seed: int) -> tuple[list[dict], dict]:
    """Judge 2's items (A55's rule): both replies of every question whose S and C labels differ, every item whose
    judge-1 label and the automatic reading disagree, and a 10 % sample of every other reply item stratified by its
    first arm and stratum (largest remainders), where kappa is read."""
    items = {i: it for i, it in labels1.items() if it.get("kind") == "reply"}
    by_q: dict[str, dict[str, str]] = defaultdict(dict)
    for i, it in items.items():
        for arm in it.get("arms") or ():
            by_q[it["question_id"]][arm] = i
    chosen: dict[str, str] = {}
    disputed = sorted(q for q, arms in by_q.items() if "S" in arms and "C" in arms
                      and items[arms["S"]]["label"] != items[arms["C"]]["label"])
    for q in disputed:
        for arm in ("S", "C"):
            chosen[by_q[q][arm]] = "disputed"
    for i, it in items.items():
        if i not in chosen:
            auto = auto_label(it["reply"], infos[it["question_id"]])
            if auto is not None and auto != it["label"]:
                chosen[i] = "auto"
    rest = sorted(i for i in items if i not in chosen)
    strata: dict[tuple, list[str]] = defaultdict(list)
    for i in rest:
        strata[(items[i]["arms"][0], infos[items[i]["question_id"]]["stratum"])].append(i)
    take = largest_remainder(math.ceil(SAMPLE_SHARE * len(rest)), {"|".join(s): len(v) for s, v in strata.items()})
    rng = random.Random(f"{seed}|a57|kappa-sample")
    for s in sorted(strata):
        for i in rng.sample(sorted(strata[s]), take["|".join(s)]):
            chosen[i] = "sample"
    out = [{"kind": "reply", "question_id": items[i]["question_id"], "reply": items[i]["reply"],
            "arms": items[i]["arms"], "judge1": i, "why": why} for i, why in sorted(chosen.items())]
    return out, {"disputed": disputed, "why": dict(Counter(chosen.values())), "sample_of": len(rest)}


def cohen_kappa(pairs) -> float | None:
    """Cohen's kappa of ``(a, b)`` label pairs (as `a52_eval.cohen_kappa`)."""
    pairs = list(pairs)
    if not pairs:
        return None
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return 1.0 if pe >= 1.0 else (po - pe) / (1.0 - pe)


def merge_labels(labels1: dict, labels2: dict | None, empty: dict | None = None) -> tuple[dict, dict]:
    """``{(arm, question_id): {"label", "judges", "judge1", "judge2"}}`` and the judging's readings. An item's judge-1
    label, and judge 2's where judge 2 labelled the same item; C's reply is yes only if every judge who labelled it
    said yes, every other arm's if any did (A55's merge). An empty reply is no. Rotated items and controls are no arm's."""
    by_j1 = {it["judge1"]: it for it in (labels2 or {}).values() if it.get("kind") == "reply" and it.get("judge1")}
    out: dict[tuple, dict] = {}
    for i, it in labels1.items():
        if it.get("kind") != "reply":
            continue
        second = by_j1.get(i)
        said = [it["label"]] + ([second["label"]] if second else [])
        for arm in it.get("arms") or ():
            ok = all(x == YES for x in said) if arm in STRICT else any(x == YES for x in said)
            out[(arm, it["question_id"])] = {"label": YES if ok else NO, "judges": len(said), "judge1": it["label"],
                                             "judge2": None if second is None else second["label"]}
    for qid, arms in (empty or {}).items():
        for arm in arms:
            out[(arm, qid)] = {"label": NO, "judges": 0, "judge1": None, "judge2": None, "empty": True}
    rotated = [it for it in labels1.values() if it.get("kind") == "rotation"]
    sample = [(labels1[it["judge1"]]["label"], it["label"]) for it in (labels2 or {}).values()
              if it.get("kind") == "reply" and it.get("why") == "sample" and it.get("judge1") in labels1]
    kappa = cohen_kappa(sample)
    n_yes = sum(it["label"] == YES for it in rotated)
    return out, {"rotation": {"n": len(rotated), "yes": n_yes, "max": ROTATION_MAX, "holds": n_yes <= ROTATION_MAX},
                 "kappa": {"n": len(sample), "value": None if kappa is None else round(kappa, 4), "min": KAPPA_MIN,
                           "holds": None if kappa is None else kappa >= KAPPA_MIN},
                 "judge2_items": dict(Counter(it.get("why") for it in (labels2 or {}).values()
                                              if it.get("kind") == "reply"))}


def judging_state(args) -> dict:
    """Both judges' sheets, the merge and whether the judging stands: every sheet labelled under its current version
    with its controls holding, the rotation mutant at most 3 yes, kappa at least 0.6. ``labels`` is None until every
    reading exists (no bar passes on missing data)."""
    k1 = read_json(key_path(1, args.key1))
    if k1 is None:
        return {"labels": None, "void": None, "why": "judge 1's sheets are not drawn"}
    if k1.get("fingerprint") != judging_fingerprint():
        return {"labels": None, "void": True, "why": "the templates or this script changed after judge 1's draw"}
    labels1, state1 = judge_labels(1, k1, args.out_dir)
    out = {"judge1": state1}
    if not state1["complete"]:
        return {**out, "labels": None, "void": None, "why": f"judge 1 incomplete: {state1}"}
    k2 = read_json(key_path(2, args.key2))
    if k2 is None:
        return {**out, "labels": None, "void": None, "why": "judge 2's sheets are not drawn"}
    labels2, state2 = judge_labels(2, k2, args.out_dir)
    merged, reading = merge_labels(labels1, labels2, k1.get("empty"))
    out.update({"judge2": state2, **reading})
    if not state2["complete"]:
        return {**out, "labels": None, "void": None, "why": f"judge 2 incomplete: {state2}"}
    void = []
    if not reading["rotation"]["holds"]:
        void.append(f"the rotation mutant: {reading['rotation']['yes']} of {reading['rotation']['n']} judged yes")
    if reading["kappa"]["holds"] is False:
        void.append(f"kappa {reading['kappa']['value']} under {KAPPA_MIN}")
    return {**out, "labels": merged, "void": bool(void), "why": "; ".join(void) or None}


# =====================================================================================================================
# the ladder (A55's, unchanged) on this row's records
# =====================================================================================================================

def not_sub(reply: str, rec: dict) -> str:
    """A NOT reply's sub-label, by rule (`READINGS_FIXED["not_sub"]`)."""
    if not norm_reply(reply):
        return "EMPTY"
    if rec["abs"]:
        return "INVENTED"
    if EP.declines(reply, rec["question"]) or is_abstention(reply):
        return "DECLINED"
    return "WRONG"


def looks_of(a: dict) -> list[dict]:
    """What was put before the model that wrote the reply (A55's `Look`): the refused first look, then the final one."""
    looks = []
    if a.get("first_look") is not None:
        looks.append({"kind": "first", "ids": [int(i) for i in a["first_look"]], "sims": [], "via": [],
                      "shown_as": None})
    recalled = a.get("recalled") or []
    looks.append({"kind": "final", "ids": [int(r[0]) for r in recalled], "sims": [r[1] for r in recalled],
                  "via": [r[3] for r in recalled], "shown_as": None})
    return looks


def ladder_record(rec: dict, arm: str, label: str | None, co_label: str | None) -> dict:
    """A55's `ProbeRecord` for one question and arm (S or C), from the record and the merged labels. The question went
    to the ask route (`Mind.ask_many`) as its own turn after the last session; its one piece reads the self store when
    the self route took it."""
    a = rec["arms"][arm]
    lad = rec["ladder"]
    category = "NT" if rec["abs"] else ("OR" if rec["type"] == OR_TYPE else rec["type"])
    turn = f"{rec['sessions']}.0"
    reply = str(a.get("said") or "")
    return {"probe_id": rec["question_id"], "episode": rec["question_id"], "arm": arm, "category": category,
            "answers": list(lad.get("answer_forms") or []), "variants": [], "stale": [], "confusable": [],
            "facts": [[{"turn": f["turn"], "span": s} for s in f["spans"]] for f in lad["facts"]],
            "held": lad["held"], "writes": lad["writes"], "sleeps": lad["sleeps"], "retirements": [],
            "turns": {turn: {"pieces": [{"words": rec["question"], "route": "ask", "plan": None, "holds_question": True,
                                         "about_self": a.get("about_self"), "why": None}],
                             "whole_turn": None, "task_turn": None}},
            "question_turn": turn, "looks": looks_of(a), "call_fired": a.get("call_fired"),
            "hop_added": a.get("hop_added"), "text_read": a.get("text_read"), "key_top": lad["key_top"],
            "bm25_top": lad["bm25_top"], "checks": a.get("checks") or [], "reply": reply, "cut": False,
            "harness_error": a.get("error"), "gold_live": lad.get("gold_live"),
            "label": None if label is None else ("REASONABLE" if label == YES else "NOT"),
            "sub": None if label in (None, YES) else not_sub(reply, rec),
            "co_label": None if co_label is None else ("REASONABLE" if co_label == YES else "NOT")}


STORED_THEN_GONE = ("evicted", "superseded", "merged", "overwritten")
RULE_ROWS = {"evicted": "the consolidation schedule (which entries survive, and why)",
             "retrieval": "recall width and the BM25 hybrid (A55's lever table)", "reading": "the reader"}


def next_row(rows: Sequence[tuple[dict, Any]], *, boot: int, seed: int) -> dict:
    """The registered rule, read on one arm: among the questions the arm got wrong and the ceiling (Co) answers, which
    of evicted evidence (`STORED_THEN_GONE` write losses), retrieval and reading accounts for the most. Every part is
    counted beside, and the lead's interval (its count minus the runner-up's, bootstrapped over those questions)."""
    lost = [(rec, att) for rec, att in rows if att is not None and rec.get("co_label") == "REASONABLE"]
    def kind(att) -> str:
        if att.part == "write":
            return "evicted" if att.sub in STORED_THEN_GONE else f"write:{att.sub}"
        return att.part
    kinds = [kind(att) for _, att in lost]
    counts = Counter(kinds)
    cands = {k: counts.get(k, 0) for k in RULE_ROWS}
    top = max(cands.values()) if cands else 0
    leaders = sorted(k for k, v in cands.items() if v == top and top > 0)
    others = {k: v for k, v in counts.items() if k not in RULE_ROWS and v > top}
    strict_evicted = sum(1 for _, att in lost if att.part == "write" and att.sub == "evicted")
    lead = None
    if len(lost) > 1 and len(leaders) == 1:
        runner = max((k for k in RULE_ROWS if k != leaders[0]), key=lambda k: cands[k])
        x = np.array([(k == leaders[0]) - (k == runner) for k in kinds], dtype=np.float64)
        rng = np.random.default_rng(seed)
        draws = x[rng.integers(0, x.size, size=(boot, x.size))].sum(axis=1)
        lo, hi = np.quantile(draws, [0.025, 0.975])
        lead = {"over": runner, "value": int(x.sum()), "lo": float(lo), "hi": float(hi)}
    return {"lost_and_recoverable": len(lost), "parts": dict(sorted(counts.items())), "candidates": cands,
            "evicted_only": strict_evicted, "leaders": leaders,
            "next_row": None if not leaders else " and ".join(RULE_ROWS[k] for k in leaders),
            "outside_the_rule": others or None, "lead": lead}


# =====================================================================================================================
# --mode stats
# =====================================================================================================================

def stratified_mean(values_by_stratum: dict[str, list[float]], *, boot: int, seed: int) -> dict:
    """The mean over strata of equal standing, with a bootstrap that resamples within each stratum."""
    cells = {s: np.asarray(v, dtype=np.float64) for s, v in values_by_stratum.items() if len(v)}
    if not cells:
        return {"value": None, "lo": None, "hi": None, "n": 0}
    allv = np.concatenate(list(cells.values()))
    value = float(allv.mean())
    rng = np.random.default_rng(seed)
    draws = np.empty(boot)
    for b in range(boot):
        draws[b] = np.concatenate([v[rng.integers(0, v.size, v.size)] for v in cells.values()]).mean()
    lo, hi = np.quantile(draws, [0.025, 0.975]) if boot else (value, value)
    return {"value": value, "lo": float(lo), "hi": float(hi), "n": int(allv.size)}


def arm_cells(scores: dict[str, dict[str, int]], arm: str, records: Sequence[dict], *, boot: int, seed: int) -> dict:
    """One arm's share judged right per stratum, then the answerable pool (equal n a type), then the 140 (LongMemEval's
    own overall accuracy), each with its 95 % bootstrap interval; a question with no label counts as unknown, and the
    cell says how many."""
    by: dict[str, list[float]] = defaultdict(list)
    official: dict[str, list[float]] = defaultdict(list)
    unknown = Counter()
    for rec in records:
        v = scores.get(rec["question_id"], {}).get(arm)
        if v is None:
            unknown[rec["stratum"]] += 1
        else:
            by[rec["stratum"]].append(float(v))
            official[rec["type"]].append(float(v))
    out = {s: {**BG.bootstrap_mean(by.get(s, []), n_boot=boot, seed=seed), "unlabelled": unknown[s]} for s in STRATA}
    out["answerable"] = stratified_mean({s: by.get(s, []) for s in LME.QUESTION_TYPES}, boot=boot, seed=seed)
    out["all"] = stratified_mean({s: by.get(s, []) for s in STRATA}, boot=boot, seed=seed)
    out["task_averaged"] = (None if not all(by.get(s) for s in STRATA)
                            else float(np.mean([np.mean(by[s]) for s in STRATA])))
    # LongMemEval's own tables fold each _abs question into its type: the same labels, read the paper's way.
    out["official_types"] = {t: round(float(np.mean(official[t])), 4) if official.get(t) else None
                             for t in LME.QUESTION_TYPES}
    return out


def paired_cells(scores: dict, a: str, b: str, records: Sequence[dict], *, boot: int, seed: int) -> dict:
    """``a - b`` paired over the questions both have, per stratum and pooled, with the exact sign test on the discordant."""
    out = {}
    groups = {s: [s] for s in STRATA} | {"answerable": list(LME.QUESTION_TYPES), "all": list(STRATA)}
    for name, strata in groups.items():
        pairs = [(scores[r["question_id"]][a], scores[r["question_id"]][b]) for r in records
                 if r["stratum"] in strata and scores.get(r["question_id"], {}).get(a) is not None
                 and scores.get(r["question_id"], {}).get(b) is not None]
        out[name] = BN.paired_diff([x for x, _ in pairs], [y for _, y in pairs], n_boot=boot, seed=seed, labels=(a, b))
    return out


def auto_scores(records: Sequence[dict]) -> dict[str, dict[str, int]]:
    """The automatic reading of every reply (`auto_label`), where one applies: reported beside, deciding nothing."""
    replies = replies_of(records)
    infos = question_infos(records)
    out: dict[str, dict[str, int]] = defaultdict(dict)
    for qid, arms in replies.items():
        if qid not in infos:
            continue
        for arm, reply in arms.items():
            got = auto_label(reply, infos[qid]) if norm_reply(reply) else NO
            if got is not None:
                out[qid][arm] = int(got == YES)
    return out


def forgetting(records: Sequence[dict]) -> dict:
    """The row's centre: the evidence turns held at question time -- their fact units (`evidence_reading`) -- by type
    and by the evidence session's age (sessions since, told writes since), and what became of every fact unit not held.
    A turn with no statement is counted as unscorable and read nowhere else. A knowledge-update question's old values
    are read apart (``old_values``), as superseding and not as forgetting."""
    every = [(rec["stratum"], ev) for rec in records for ev in rec.get("evidence") or ()]
    rows = [(s, ev) for s, ev in every if not ev.get("old_value") and ev["state"] != "unscorable"]

    def table(key: Callable[[dict], Any]) -> dict:
        cells: dict[str, Counter] = defaultdict(Counter)
        for _, ev in rows:
            k = key(ev)
            if k is not None:
                cells[str(k)][ev["state"]] += 1
                cells[str(k)]["n"] += 1
        return {k: {**dict(c), "held_share": round(c["held"] / c["n"], 4) if c["n"] else None}
                for k, c in sorted(cells.items(), key=lambda kv: _bucket_order(kv[0]))}

    fates = Counter()
    for _, ev in rows:
        fates.update(ev.get("fates") or {})
    by_type = {}
    for s in LME.QUESTION_TYPES:
        mine = [ev for st, ev in rows if st == s]
        by_type[s] = {"turns": len(mine), "held": sum(ev["state"] == "held" for ev in mine),
                      "partly": sum(ev["state"] == "partly" for ev in mine),
                      "not_held": sum(ev["state"] == "not held" for ev in mine),
                      "unscorable": sum(1 for st, ev in every if st == s and ev["state"] == "unscorable")}
    questions = {}
    for rec in records:
        evs = [ev for ev in rec.get("evidence") or () if not ev.get("old_value") and ev["state"] != "unscorable"]
        if evs:
            questions[rec["question_id"]] = all(ev["state"] == "held" for ev in evs)
    old = [ev for _, ev in every if ev.get("old_value")]
    old_fates = Counter()
    for ev in old:
        old_fates.update(ev.get("fates") or {})
    return {"evidence_turns": len(rows), "by_type": by_type,
            "unscorable_turns": sum(1 for _, ev in every if ev["state"] == "unscorable"),
            "by_sessions_since": table(lambda ev: bucket(ev["sessions_since"], AGE_SESSIONS)),
            "by_writes_since": table(lambda ev: bucket(ev["writes_since"], AGE_WRITES)),
            "unit_fates": dict(sorted(fates.items())),
            "questions_all_evidence_held": {"n": len(questions), "held": sum(questions.values())},
            "old_values": {"turns": len(old), "states": dict(sorted(Counter(ev["state"] for ev in old).items())),
                           "fates": dict(sorted(old_fates.items()))}}


def _bucket_order(name: str) -> int:
    m = re.match(r"(\d+)", name)
    return int(m.group(1)) if m else 10**9


def ingestion(records: Sequence[dict]) -> dict:
    """What writing a long history cost and left: seconds, units, the store's live, evicted and consolidated entries."""
    def col(f):
        vals = [f(r) for r in records]
        vals = [v for v in vals if v is not None]
        return {"median": float(np.median(vals)), "min": float(min(vals)), "max": float(max(vals)),
                "total": float(sum(vals))} if vals else None
    return {"questions": len(records),
            "ingest_seconds": col(lambda r: r["ingest"]["seconds"]),
            "ask_seconds": col(lambda r: r["seconds"]["asks"]),
            "told_units": col(lambda r: r["ingest"]["told_units"]),
            "gated": col(lambda r: r["ingest"]["told"]["n_rejected"]),
            "live": col(lambda r: r["ingest"]["told"]["live"]),
            "live_fast": col(lambda r: r["ingest"]["told"]["n_fast"]),
            "live_slow": col(lambda r: r["ingest"]["told"]["n_slow"]),
            "evicted": col(lambda r: r["ingest"]["told"]["n_evicted"]),
            "consolidated": col(lambda r: r["ingest"]["told"]["n_consolidated"]),
            "superseded": col(lambda r: r["ingest"]["told"]["n_superseded"]),
            "merged": col(lambda r: r["ingest"]["told"]["n_merged"]),
            "self_live": col(lambda r: (r["ingest"]["self"] or {}).get("live")),
            "self_evicted": col(lambda r: (r["ingest"]["self"] or {}).get("n_evicted")),
            "vram_reserved_mib": col(lambda r: (r.get("vram") or {}).get("reserved_mib"))}


def guards(records: Sequence[dict], sample: dict) -> dict:
    """Every guard of every question (a failing one voids the readings): the stream's order, complete logs, no encoder
    miss, asks that wrote nothing, one memory for both lines, C's reader handed words alone; and the run covers the
    sample once each."""
    ids = [r["question_id"] for r in records]
    bad: dict[str, list[str]] = defaultdict(list)
    for r in records:
        for k in guard_failures(r["guards"]):
            bad[k].append(r["question_id"])
    coverage = {"sample": len(sample["ids"]), "records": len(ids), "duplicates": len(ids) - len(set(ids)),
                "missing": sorted(set(sample["ids"]) - set(ids))}
    return {"failed": dict(bad), "coverage": coverage,
            "hold": not bad and not coverage["duplicates"] and not coverage["missing"]}


def self_routed(rec: dict) -> bool:
    """Whether either line answered the question on the self route (`Answer.about_self`)."""
    return any(bool(rec["arms"][arm].get("about_self")) for arm in ("S", "C"))


def self_routed_counts(records: Sequence[dict]) -> dict:
    return {s: sum(1 for r in records if r["stratum"] == s and self_routed(r)) for s in STRATA}


def c_minus_s(scores: dict, records: Sequence[dict], *, boot: int, seed: int) -> dict:
    """C - S paired, over every question and again without those either line took on the self route: there S and C run
    the same bridge over the same self store, so a difference is not a reading of the text reader."""
    return {"C-S": paired_cells(scores, "C", "S", records, boot=boot, seed=seed),
            "C-S not self-routed": paired_cells(scores, "C", "S", [r for r in records if not self_routed(r)],
                                                boot=boot, seed=seed)}


def unscorable_counts(records: Sequence[dict]) -> dict:
    """Per stratum, the answerable questions the attribution leaves out: a required evidence turn with no statement
    (`scorable`)."""
    return {s: sum(1 for r in records if r["stratum"] == s and not r["abs"] and not scorable(r["ladder"]["facts"]))
            for s in STRATA}


def mode_stats(args) -> dict:
    """``--mode stats``: every reading of the row into `OUT_JSON` and `OUT_MD`. The judged readings are None until the
    judging is complete and stands; the automatic readings, the ingestion and the forgetting reading do not wait."""
    sample = read_sample(args.sample)
    records = read_jsonl(under(args.records))
    if not records:
        raise SystemExit(f"no records at {args.records}")
    judging = judging_state(args)
    out = {"row": ROW, "registration": REGISTRATION, "git_head": BG.git_head(), "official": OFFICIAL,
           "caveat": "our judges are fresh agents applying LongMemEval's own prompts, not gpt-4o-2024-08-06: no "
                     "published LongMemEval number is compared with these directly",
           "readings_fixed": READINGS_FIXED, "records": {"path": rel(under(args.records)),
                                                         "sha256": BG.sha256_file(under(args.records))},
           "guards": guards(records, sample), "ingestion": ingestion(records), "forgetting": forgetting(records),
           "co_coverage": co_coverage([{**r["co"], "whole": r["guards"].get("co_whole"), "stratum": r["stratum"]}
                                       for r in records if "over_entries" in (r.get("co") or {})]),
           "failed_arms": failed_arms(records), "self_routed": self_routed_counts(records),
           "unscorable": unscorable_counts(records),
           "automatic": {arm: arm_cells(auto_scores(records), arm, records, boot=args.boot, seed=args.seed)
                         for arm in JUDGED_ARMS},
           "judging": {k: v for k, v in judging.items() if k != "labels"}}
    labels = judging.get("labels")
    if labels is None or judging.get("void"):
        out["judged"] = None
        out["verdict"] = f"incomplete: {judging.get('why')}"
    else:
        scores: dict[str, dict[str, int]] = defaultdict(dict)
        for (arm, qid), v in labels.items():
            scores[qid][arm] = int(v["label"] == YES)
        cells = {arm: arm_cells(scores, arm, records, boot=args.boot, seed=args.seed) for arm in JUDGED_ARMS}
        paired = c_minus_s(scores, records, boot=args.boot, seed=args.seed)
        co = {r["question_id"]: (labels.get(("Co", r["question_id"])) or {}).get("label") for r in records}
        lad, rows = [], {"S": [], "C": []}
        for rec in records:
            if not rec["abs"] and not scorable(rec["ladder"]["facts"]):
                continue                                  # counted in `unscorable`, read by no rung
            for arm in ("S", "C"):
                lab = (labels.get((arm, rec["question_id"])) or {}).get("label")
                pr = ladder_record(rec, arm, lab, co[rec["question_id"]])
                lad.append(pr)
                if lab is not None:
                    rows[arm].append((pr, ATT.part(pr)))
        attribution = ATT.attribute([pr for pr in lad if pr["label"] is not None])
        out["judged"] = {"cells": cells, "paired": paired, "attribution": attribution,
                         "next_row": {arm: next_row(rows[arm], boot=args.boot, seed=args.seed) for arm in ("S", "C")},
                         "sh_donor_holds": sum(1 for r in records if (r.get("sh_for") or {}).get("donor_holds_evidence"))}
        out["verdict"] = "read" if out["guards"]["hold"] else "void: a guard failed"
    BG.write_json(under(args.json), out)
    under(args.md).write_text(render(out), encoding="utf-8")
    say(f"wrote {args.json} and {args.md}: {out['verdict']}")
    return out


def _ci(cell: dict | None) -> str:
    if not cell or cell.get("value") is None:
        return "-"
    return f"{cell['value']:.3f} [{cell['lo']:.3f}, {cell['hi']:.3f}]"


def render(out: dict) -> str:
    L = [f"# Row A57: LongMemEval_s end to end ({out['verdict']})", "",
         f"{out['registration']}. Records `{out['records']['path']}`.", "", f"Caveat: {out['caveat']}.", ""]
    g = out["guards"]
    L += [f"**Guards:** {'hold' if g['hold'] else 'FAIL ' + json.dumps(g['failed'])}; coverage {g['coverage']['records']}"
          f" of {g['coverage']['sample']}.", ""]
    ing = out["ingestion"]
    if ing.get("ingest_seconds"):
        L += ["## Ingestion", "", "| what | median | min | max |", "|---|---|---|---|"]
        for k, v in ing.items():
            if isinstance(v, dict):
                L.append(f"| {k} | {v['median']:.1f} | {v['min']:.1f} | {v['max']:.1f} |")
        L.append("")
    f = out["forgetting"]
    L += ["## Forgetting: evidence turns held at question time", "",
          f"{f['evidence_turns']} evidence turns; questions with every evidence turn held: "
          f"{f['questions_all_evidence_held']['held']} of {f['questions_all_evidence_held']['n']}.", "",
          "| sessions since | n | held | partly | not held | held share |", "|---|---|---|---|---|---|"]
    for k, c in f["by_sessions_since"].items():
        L.append(f"| {k} | {c.get('n', 0)} | {c.get('held', 0)} | {c.get('partly', 0)} | {c.get('not held', 0)} | "
                 f"{c.get('held_share')} |")
    L += ["", "| told writes since | n | held | partly | not held | held share |", "|---|---|---|---|---|---|"]
    for k, c in f["by_writes_since"].items():
        L.append(f"| {k} | {c.get('n', 0)} | {c.get('held', 0)} | {c.get('partly', 0)} | {c.get('not held', 0)} | "
                 f"{c.get('held_share')} |")
    L += ["", f"Fact-unit fates: {f['unit_fates']}. Unscorable evidence turns (no statement): {f['unscorable_turns']}. "
              f"Knowledge-update old values, read apart: {f['old_values']}.", "",
          f"Failed arms (missing, never judged): {out.get('failed_arms')}. Co against the readers' caps (all): "
          f"{(out.get('co_coverage') or {}).get('all')}.", ""]
    judged = out.get("judged")
    table_of = judged["cells"] if judged else out["automatic"]
    L += [f"## {'Judged' if judged else 'Automatic (deciding nothing; judging: ' + str(out['verdict']) + ')'} accuracy", "",
          "| arm | " + " | ".join(STRATA) + " | answerable | all |", "|---|" + "---|" * (len(STRATA) + 2)]
    for arm in JUDGED_ARMS:
        c = table_of.get(arm) or {}
        L.append(f"| {arm} | " + " | ".join(_ci(c.get(s)) for s in STRATA) + f" | {_ci(c.get('answerable'))} | "
                 f"{_ci(c.get('all'))} |")
    if judged:
        for name in ("C-S", "C-S not self-routed"):
            p = judged["paired"][name]
            L += ["", f"**{name.replace('C-S', 'C - S')}, paired:** " + "; ".join(
                f"{k} {_ci(v)} (sign p {v.get('sign_test_p')})" for k, v in p.items() if k in ("answerable", "all"))]
        L.append("")
        for arm in ("S", "C"):
            nr = judged["next_row"][arm]
            L.append(f"**Next row read on {arm}:** {nr['next_row']} (lost and recoverable {nr['lost_and_recoverable']};"
                     f" candidates {nr['candidates']}; parts {nr['parts']}; outside the rule {nr['outside_the_rule']}).")
    return "\n".join(L) + "\n"


# =====================================================================================================================
# --mode co-check
# =====================================================================================================================

READER_LM = "Qwen/Qwen3-1.7B"                 # both readers' base (their checkpoints' config ``lm``): its tokenizer
CO_CHECK = "docs/log/a57-co-check.json"


def tokenizer_file(path=None) -> Path:
    """The readers' ``tokenizer.json``: the one given, else the Hugging Face cache's copy of `READER_LM`'s."""
    if path:
        return Path(path)
    from huggingface_hub import try_to_load_from_cache

    got = try_to_load_from_cache(READER_LM, "tokenizer.json")
    if not isinstance(got, str):
        raise SystemExit(f"no cached tokenizer.json for {READER_LM}: pass --tokenizer")
    return Path(got)


def co_coverage(rows: Sequence[dict]) -> dict:
    """Per stratum, then all: the questions whose Co entries are not their evidence turns whole (`co_whole`), those with
    a turn split into pieces, those over the readers' entry cap (and the most entries any had), those with an entry over
    T17's or L's length cap, those with no entry, and of those whose gold the words can hold, how many hold it whole
    and how many still hold it in what each reader sees."""
    def cell(rs) -> dict:
        defined = [r for r in rs if r["gold_in_entries"] is not None]
        return {"questions": len(rs), "not_whole": sum(r.get("whole") is False for r in rs),
                "split": sum(r["n"] > r.get("turns", r["n"]) for r in rs),
                "question_over": sum(bool(r.get("question_over")) for r in rs),
                "max_question_tokens": max((r.get("question_tokens", 0) for r in rs), default=0),
                "no_entries": sum(r["n"] == 0 for r in rs),
                "max_entries": max((r["n"] for r in rs), default=0),
                "over_entries": sum(bool(r["over_entries"]) for r in rs),
                "over_length_t17": sum(r["over_length_t17"] > 0 for r in rs),
                "over_length_l": sum(r["over_length_l"] > 0 for r in rs),
                "gold_readable": len(defined), "gold_in_entries": sum(bool(r["gold_in_entries"]) for r in defined),
                "gold_seen_t17": sum(bool(r["gold_seen_t17"]) for r in defined),
                "gold_seen_l": sum(bool(r["gold_seen_l"]) for r in defined)}
    out = {s: cell([r for r in rows if r["stratum"] == s]) for s in STRATA}
    out["all"] = cell(list(rows))
    return out


def mode_co_check(args) -> dict:
    """``--mode co-check``: Co's entries for every sampled question as the run hands them (`co_entries`, then
    `in_chunks` with the readers' own tokenizer), read against the readers' caps (`co_check`) and the Co guard
    (`co_whole`), into `CO_CHECK`; beside them the same read of the whole turns unsplit, which the run does not hand.
    Before any run: what Co can show each reader."""
    sample = read_sample(args.sample)
    check_data("oracle", args.data_root)
    tok = FileTokens(tokenizer_file(args.tokenizer))
    rows, unsplit = [], []
    for q in stream_questions(data_path("oracle", args.data_root), set(sample["ids"])):
        turns = co_entries(q)
        chunks = in_chunks(turns, tok)
        rows.append({"question_id": q.question_id, "stratum": stratum_of(q), "type": q.question_type,
                     "roles": [e["role"] for e in chunks], "turns": len(turns), "whole": co_whole(chunks, q),
                     **co_check(chunks, q, tok)})
        unsplit.append({"question_id": q.question_id, "stratum": stratum_of(q), "turns": len(turns),
                        "whole": co_whole(turns, q), **co_check(turns, q, tok)})
    rows.sort(key=lambda r: sample["ids"].index(r["question_id"]))
    out = {"row": ROW, "what": "Co's entries as the run hands them (the evidence turns in date order, each over T17's "
                               "entry cap split at its sentence boundaries into consecutive pieces that fit it) against "
                               "the readers' caps, counted with their own tokenizer, before any run; 'whole_turns' is "
                               "the same read of the turns unsplit, which the run does not hand",
           "tokenizer": {"lm": READER_LM, "sha256": BG.sha256_file(tokenizer_file(args.tokenizer))},
           "caps": {"t17_fact_tokens": T17_FACT_TOKENS, "l_encoder_tokens": L_ENCODER_TOKENS, "entries": CO_ENTRIES,
                    "question_tokens": QUESTION_TOKENS},
           "sample_sha256": sample["sha256"], "coverage": co_coverage(rows),
           "whole_turns": {"coverage": co_coverage(unsplit),
                           "questions": [{k: r[k] for k in ("question_id", "n", "over_length_t17", "gold_seen_t17")}
                                         for r in unsplit]},
           "questions": rows}
    BG.write_json(under(args.json if args.json != OUT_JSON else CO_CHECK), out)
    say(f"co-check: {json.dumps(out['coverage']['all'])}; wrote {args.json if args.json != OUT_JSON else CO_CHECK}")
    return out


# =====================================================================================================================
# the command line
# =====================================================================================================================

MODES = ("sample", "co-check", "run", "judge-sheets", "label-check", "stats")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=MODES, required=True)
    ap.add_argument("--sample", default=SAMPLE)
    ap.add_argument("--controls", default=CONTROLS)
    ap.add_argument("--data-root", default=DATA_ROOT)
    ap.add_argument("--fetch", action="store_true", help="download a missing split with the adapter's own fetch")
    ap.add_argument("--lines-from", default=LINES_FROM, help="the job config whose chat.py steps are S and C")
    ap.add_argument("--records", default=RECORDS)
    ap.add_argument("--run-json", default=RUN_JSON)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="only the first N questions of the run order")
    ap.add_argument("--per-stratum", type=int, default=PER_STRATUM)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--judge", type=int, choices=(1, 2), default=1)
    ap.add_argument("--sheet", type=int, default=None)
    ap.add_argument("--labels", default=None)
    ap.add_argument("--redraw", type=int, default=None)
    ap.add_argument("--key", default=None, help="this judge's key (default ../jepa-scratch/a57-judge<j>-key.json)")
    ap.add_argument("--key1", default=None)
    ap.add_argument("--key2", default=None)
    ap.add_argument("--salt", default=None, help="judge 2's salt, only to repeat a draw")
    ap.add_argument("--sheet-size", type=int, default=SHEET_SIZE)
    ap.add_argument("--out-dir", default="docs/log", help="where sheets and judged files go")
    ap.add_argument("--boot", type=int, default=N_BOOT)
    ap.add_argument("--json", default=OUT_JSON)
    ap.add_argument("--md", default=OUT_MD)
    ap.add_argument("--tokenizer", default=None, help="co-check: the readers' tokenizer.json (default: the HF cache's)")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if templates_sha256() != TEMPLATES_SHA256:
        raise SystemExit("the official templates in this file no longer hash to their pin")
    if args.mode == "sample":
        mode_sample(args)
    elif args.mode == "co-check":
        mode_co_check(args)
    elif args.mode == "run":
        mode_run(args)
    elif args.mode == "judge-sheets":
        mode_judge_sheets(args)
    elif args.mode == "label-check":
        mode_label_check(args)
    else:
        mode_stats(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
