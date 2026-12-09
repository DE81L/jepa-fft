"""``Mind``: the encoder, the memory and the reader as one thing that can be told and asked.

This is the assembly the project is named for (`docs/plan/endgame.md`, "What is being built").
Text becomes an address and a content at the edge (`encoder.py`), the memory gates, keeps,
consolidates and forgets vectors (`memory.py`), and a small reader turns what was recalled back
into words (`reader.py`). Nothing between the two edges sees a token.

What this file adds over the three parts, and why each rule is here:

* **Oldest first.** ``recall`` returns entries by similarity; the reader resolves a changed fact
  by recency and order is the only clock it is given (`types.Reader`), so every list handed to
  it is sorted by ``t_last`` ascending. When more entries come back than the reader has order
  vectors for, the *oldest* are dropped, which is the reader's own rule made visible here so
  that ``Answer.recalled`` is exactly what was read.
* **An empty recall never reaches the reader.** Nothing above ``recall_min_sim`` means the
  memory holds nothing about the question, and a reader asked to answer from no entries invents.
  The abstention string is returned without a forward pass, which is also why it is fast.
* **Two knobs on the reader's refusal, both off by default** (2026-09-19, row A9). The reader's
  abstention is a trained behaviour and the only thing that can be changed without retraining it
  is the decision at decoding time. ``abstain_threshold`` overrules a refusal the reader is not
  confident in (`reader.ReaderModel.generate_scored`); ``second_look`` asks once more, with the
  recall floor dropped and the reader's full context -- less ``hop_k`` of it at ``hops="learned"``,
  where the hop needs room to add anything (`_look_again`) -- when the first answer refused and
  the memory holds more than was recalled. Both cost nothing when they are not set: the threshold is
  a comparison at one decoding step, the second look is one extra reader call on refusals only.
* **Two hops, in key space only** (``hops=2``, acceptance row A8). One question's key finds the
  fact it is worded like and not the fact that fact points at: "Where does my sister live?" finds
  "My sister is called Anna." and never "Anna lives in Lisbon.", which is why two-hop questions
  read 0.26 end to end against a 0.77 gold-retrieval ceiling (`docs/log/2026-09-19.md`). The
  second round recalls from each first-round entry's **own key**, which is near the bridged fact
  through the shared name. No text is involved anywhere: keys are vectors, the reader reads
  latents, and what changes is only which latents it is handed. Off by default, so nothing moves
  for anyone until the measurement says it should.
* **A learned hop** (``hops="learned"``, acceptance row A12). The same second round, keyed not by
  an entry but by a vector the **reader** emits from its own hidden state after reading the first
  recall (`reader.MindReader.query`, trained by `scripts/train_reader.py --hop-weight`). No token
  is decoded between the two recalls: what comes back out of the reader is an address in the
  frozen backbone's key space, which is the space the memory is filed by, so there is nothing to
  align. Why it is not A8 again: A8 widened recall and the reader drowned -- 7.3 entries instead
  of 3.8 and every row worse (`docs/log/2026-09-19.md`) -- so here the union is **capped at the
  reader's training size** and the first round is never dropped to make room. The second round's
  entries are added by their similarity to the emitted query until the cap; what does not fit is
  recorded in ``Answer.query_sims`` and not read. A reader with no query head refuses the setting
  rather than quietly doing one round, because a hop that fell back silently would report A12's
  bar met by the mechanism A12 exists to measure.
* **The hop runs on the second look** (``hop_when``, row A12, 2026-09-19). Measured end to end
  with the head emitting on *every* question (`docs/log/mind-eval-hop3.md`), the hop met both of
  A12's clauses -- two-hop 0.398 to 0.597, the emitted query finding the answering fact 0.927
  against the question key's 0.580 -- and cost **A1 0.091** (0.703 to 0.611), with abstain recall
  0.623 to 0.564, because on a single-fact question the entry it adds is a distractor. The loss
  sits entirely on the single-fact questions the first look had already *answered* (n 619, 0.765
  to 0.664; the 55 it had refused moved 0.000 to 0.018), and the emitted query's cosine does not
  separate the two populations, so no floor can gate it. The gate that does is the one the system
  already has: at ``hop_when="second_look"`` -- the default -- the first look is exactly a
  ``hops=1`` ask and the hop runs only inside ``_look_again``, so the system reasons again when
  it could not answer and every first-look answer is left as it was **by construction** rather
  than by measurement. ``hop_when="always"`` is what `mind-eval-hop3` measured, kept so that cost
  can be re-measured; with the second look off, ``"second_look"`` means the hop never runs at
  all, which ``stats()["hop_runs"]`` says in as many words rather than leaving it to be inferred
  from three fields.
* **...or inside the answer** (``hop_when="during"``, row A31, 2026-09-23). The pre-answer round
  does not run; the reader's decode stops where a fire rule says, emits its query from a think
  token and is handed what `hop` finds for it, then goes on answering (`_read_during`). Same
  recall rule, same cap, same random-query floor -- read inside the fetch, because this path
  never passes through ``hop_queries``. Off unless asked for.
* **Composition at sleep** (``compose=True``, acceptance row A11). After consolidating, sleep
  replays each entry that is new since the last sleep with its nearest neighbours in key space
  and writes one *composite* entry per pair: the reader reconstructs both parents' latents, the
  two sentences are joined, and the same encoder writes the result back into the memory with
  ``source="inferred"`` and the two parent ids beside it. That is the system reading its own
  memory to itself, offline, with no question asked -- and its point is that a two-hop question
  afterwards needs **one** recall, where A8 showed that widening recall drowns the reader
  (`docs/log/2026-09-19.md`). No external text is stored: the only words involved are the ones
  the reader made out of vectors the memory already held. The rules that keep it from
  confabulating are the memory's (`memory.LatentMemory.observe_inferred`); what lives here is
  the part that needs a reader and an encoder. Off by default.
* **A reserved slot for what was inferred** (``compose_slots``, row A11). A composite may never
  displace something the system was *told*. Measured on 2026-09-19 with composites competing for
  the question's ``k`` like any other entry, they won it: support recall of the told entry fell
  0.943 to 0.689 and the facts answerable from the slow store 0.894 to 0.654
  (`docs/log/mind-eval-compose.md`). So ``look`` recalls the told entries at ``k`` exactly as it
  did before composition existed, and *then* asks for the best ``compose_slots`` composites over
  the same floor, appending them only while the union is under the reader's context. A single-
  fact question recalls what it always did, by construction and not by measurement.
* **Consolidation into weights at sleep** (``consolidate_weights``, acceptance row A18,
  decision 24). After the memory has consolidated and composed, the entries that moved into the
  slow store *in that sleep* are reconstructed and a third LoRA adapter on the reader takes a few
  gradient steps of plain next-token prediction on those sentences (`jepa.mind.consolidate`).
  Nothing external is read: the only words involved are the ones the reader made out of vectors
  the memory already held, which is the same rule composition works under. What it is for is
  ``ask_closed_book`` -- the question alone, no entry, no key, no recall -- where an answer can
  only have come out of weights. It is off by default, and when it is on it still cannot move a
  number measured through recall: `reader.LoRALinear` applies exactly one adapter at a time and a
  reading pass is under the other one, so A1-A5 are unchanged by construction rather than by
  measurement, and the closing run re-measures them anyway with the adapter attached and trained.
* **A clocked sleep.** ``sleep_every`` sentences told trigger a sleep in addition to the
  memory's own buffer trigger. `docs/plan/endgame.md` (status, 2026-09-18) rules that A6 is
  judged on a shared sleep clock because ``LatentMemory`` left to its buffer alone sleeps half
  as often as `TwoStageLearner`; the system carries both triggers so that cadence gap has no
  route into it.
* **The text bridge** (``answerer="bridge"``, acceptance row A14, decision 16). The reader
  answers with a span or a refusal and cannot hold a conversation; the memory under it is the
  part that is useful. So the product configuration changes nothing about what is stored -- the
  same gate, the same sleep, the same recall, the same ``k`` and floors and hops -- and decodes
  only at the interface: the entries a question recalled are reconstructed to words by the
  reader in one batched call (row A7, 0.942 token accuracy) and handed, with the question and
  the recent turns, to an instruct model that answers in sentences (`bridge.TextBridge`). The
  store still holds no text and nothing here reads
  ``Recall.debug_text``: every word the bridge sees came out of the reader. The default is
  ``"reader"``, so no number measured before 2026-09-19 moves, and A14 reports the two arms
  beside each other -- the latent reader as the floor, the same bridge on the gold told lines
  (`answer_from_texts`) as the ceiling, since a reconstruction error propagates to the answer.
* **The reader decides whether to answer, the bridge decides what to say** (``bridge_gate``,
  row A14, 2026-09-19). At ``bridge_gate="reader"`` -- the default -- the reader's own answer is
  generated first for every question that recalled something, and one it refused is the turn's
  refusal: the bridge is not asked, the refusal the user sees is the reader's, and the answer
  says the gate produced it (``Answer.bridge_gated``). That costs one cheap forward pass per
  question and caps the bridge's answer rate and its abstain recall at the reader's, which is
  the price of the only signal in the system that knows the memory does not hold the answer.
  ``bridge_gate="none"`` is the ungated arm that was measured first.
* **One value per topic reaches the bridge** (``bridge_collapse``, row A14, 2026-09-19). On
  changed facts the bridge names the stale value and not the latest on **0.315** of questions
  against the latent reader's 0.183 (`docs/log/mind-eval-bridge-rescored.md`,
  ``A2_stale_answer_rate_contains``): given the old entry and the new one oldest-first and the
  instruction that the later one is current, a 1.5B instruct model still answers from the older
  sentence a third of the time. Recency is the memory's job, and the memory already does it --
  at sleep a consolidating entry supersedes the nearest slow entry within ``topic_sim``
  (`memory.LatentMemory._consolidate`) -- so the stale answers come from the window in which the
  old value is consolidated and the new one is still in the fast buffer, where both are recalled.
  ``collapse`` applies the memory's own rule at read time, over the same stored keys and the same
  threshold, to what the **bridge** is shown: a told entry with a newer told entry inside
  ``topic_sim`` of its address is not reconstructed. The recall itself is untouched
  (``Answer.recalled`` is still the whole of it, so every retrieval number means what it did) and
  so is the reader path -- the reader was trained to resolve recency from the order it is given
  and every closing number depends on that.
* **A third route for a chat turn** (``turn_detail(assistant=True)``, ``converse``, decision 18,
  2026-09-20). The chat had two routes, tell and ask, because the benchmark has two; the user's
  first session showed what an assistant needs a third for -- "hello" was routed as a fact and
  the write gate refused it, "can you help me?" as a question about the memory and the reader
  refused it in 0.34 s, so the bridge was never asked. A turn that is neither a fact about the
  user nor a question about what the user told it goes to the bridge as a plain assistant, with
  the same recall in front of it and neither the reader's gate nor the grounding replacement,
  because a task answer is not a memory claim (`route`, `converse`). Off by default: nothing in
  rows A1-A14 is measured through it.
* **One model for all three routes** (``bridge_lm="self"``, ``phrase``, decision 20,
  2026-09-20). With the 1.5B reader there is no room on the laptop's 6 GB for the second model
  the bridge was built on, and no need for one: the reader's own weights with both adapters
  switched off and no memory in front of them *are* Qwen2.5-1.5B-Instruct as published
  (`reader.ReaderModel.adapters_off`, `bridge.TextBridge.from_reader`), so a chat turn is
  answered by the same file the memory is read with. The same switch writes a reader span out as
  a sentence when ``phrase`` is on, under a containment check that keeps the span when the
  sentence would lose it. ``Answer.text`` is the span at either setting and ``Answer.said`` is
  what a person is shown, so the memory path stays exactly what every closing number measured.
* **The answer is re-read against the memory before it is said** (``correct``, acceptance row
  A19, decision 26, 2026-09-21). A single greedy pass loses the spelling of a rare string: on
  the 1.5B reader a told fact's invented name, code or number comes back verbatim in the answer
  **0.483** of the time and verbatim in the reconstruction of the very entry the answer was read
  from **0.640** of the time (`docs/log/bench-strings-qwen2.md`). The correction signal is
  therefore already in hand at ask time, and ``correct`` spends it: the entries the question
  recalled are reconstructed and the draft is corrected against them, either by
  `correct.snap` (deterministic, no model call, +0.073 on the bench) or by `correct.denoise`
  (the reader's own weights with the adapters off, rewriting the draft under a guard that
  forbids a spelling the memory does not hold, **+0.120**, which is the arm the bench kept).
  **A refusal is never corrected and the correction happens after the refusal decision**, so
  the second look sees exactly the refusals it saw before and A3 cannot move by this. Off by
  default, so no number measured before 2026-09-21 moves; unlike ``phrase``, when it is on it
  replaces ``Answer.text``, because a corrected spelling *is* the answer and is what every row
  is scored on (see ``Answer``).
* **One encoder per memory file.** A key is an address only under the encoder that produced it;
  read by another, every entry is still there and none can be found (endgame decision 10). The
  memory names its encoder and a mismatch is refused here and in ``LatentMemory.load``.
* **The ask route may read words** (``reader_form="text"``, decision 46, row A54, 2026-10-06).
  The same reader trained on text read the latent reader's own fetch better on every answerable
  cell (A53 J0b), so behind this setting -- off by default -- the ask route's reader is a
  text-trained one (``text_reader``, built on the latent reader's own base weights,
  `reader.load_text_twin`) handed each recalled entry's archived words (`LatentMemory.words`)
  in the order, number and looks the latent reader gets (`_payloads`), and an entry with no words
  gets the latent reader's reconstruction, marked. Keys stay the only retrieval input; the gate,
  writes, sleep, the chat route and /why read what they read before; latents are still computed
  and stored, so ``reader_form="latents"`` is today's line bit for bit.

Numpy and the standard library only at import: torch arrives with the reader, inside ``load``.
"""
from __future__ import annotations

import csv
import hashlib
import math
import re
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path

import numpy as np

from .memory import PASTE_PREFIX, EncoderMismatch, LatentMemory, MemoryConfig, key_id
from .simple import SIMPLE as MEMORY_SIMPLE
from .types import Encoded, Encoder, Reader, Recall, SleepReport, WriteResult

IDK = "I don't know"

# ``hops="learned"`` is row A12: the second recall's key comes out of the reader, not out of an
# entry. A string and not a 3 because it is not a third round of anything -- it is the same second
# round addressed differently, and a number would invite ``hops=4``.
LEARNED = "learned"
# What ``Answer.via`` says of an entry the emitted query found. ``via`` has always been "the entry
# that pulled this one in, or None"; nothing pulled this one in but the reader's own question, and
# an entry id is the one thing it must not be confused with.
VIA_QUERY = "query"
# ...and of a composite the system read out of its own reserved slot (row A11), which is not a
# round of recall at all but a second, filtered one beside the first.
VIA_COMPOSITE = "composite"
# The floor the emitted query's round is recalled over. Nearly rank-only on purpose: the query
# head is trained with InfoNCE to rank the answer fact's key first, which says nothing about the
# cosine it reaches, and on `checkpoints/mind-reader-hop.pt` that cosine is 0.07-0.42 against
# 0.14 (median) for the best wrong entry (`docs/log/diag-hop.md`). The first round's own 0.5
# floor silenced every hop in the first end-to-end run (`docs/log/mind-eval-hop.md`); 0.1 is the
# largest candidate floor at or below the tenth percentile of the answer-fact cosines. `hop_k`
# and the reader's training-size cap are what limit the round.
DEFAULT_HOP_MIN_SIM = 0.1

# Which look the emitted query's round runs on (``hop_when``, row A12). Strings and not a bool
# because the two are answers to "when", and a ``hop_on_second_look=False`` would read as "do not
# hop" to everyone who did not write it.
SECOND_LOOK = "second_look"   # only after the reader refused: the default since 2026-09-19
ALWAYS = "always"             # every ask, which is what `docs/log/mind-eval-hop3.md` measured
# Row A31 (2026-09-23): not before the answer at all but *inside* it -- the decode stops at a step
# a fire rule picks, the reader emits its query from a think token, the memory is asked and the
# answer goes on with what came back (`reader.ReaderModel.generate_scored`). No look runs the
# pre-answer round at this setting; every look's decode may hop instead.
DURING = "during"
HOP_WHEN = (SECOND_LOOK, ALWAYS, DURING)
DEFAULT_HOP_WHEN = SECOND_LOOK
# Where the during-hop's entries go in the running decode (row A31): ``"rebuild"`` (M1) re-lays
# the prefix in the trained layout, ``"tail"`` (M2) writes them behind the answer so far.
HOP_PLACES = ("rebuild", "tail")
HOP_FIRE_KINDS = ("step", "p_abstain", "entropy", "p_abstain_band", "gate", "random", "call")
# Which rule a call to ``_answers``/``_read_during`` fires under when the caller does not say:
# this ``Mind``'s own. Only `_look_again` says otherwise, under the call rule (row A31), where the
# second look inherits the first look's decision instead of calling again.
_OWN_RULE = object()
# How many emitted queries the shuffled-query control keeps to draw from (``Mind._read_during``):
# enough to span dozens of episodes' questions, small enough to be nothing in memory.
QUERY_BANK_SIZE = 512

# Who turns what was recalled into the answer (``answerer``, row A14). ``"reader"`` is the
# system every number before 2026-09-19 was measured on and stays the default; ``"bridge"`` is
# decision 16's product configuration, where the reader reconstructs and an instruct model
# answers. Strings and not a flag because a third answerer is a plausible thing to add and
# ``use_bridge=False`` would then have to mean two things.
READER = "reader"
BRIDGE = "bridge"
ANSWERERS = (READER, BRIDGE)
DEFAULT_ANSWERER = READER

# Who decides *whether* to answer when the bridge decides what to say (``bridge_gate``, row A14).
# ``"reader"`` is the default and the division decision 16 was amended with on 2026-09-19: the
# latent reader answers first and a question it refused is the turn's refusal, the bridge never
# being asked. Its reason is measured -- on never-told questions the bridge refused 0.275 of the
# time against the reader's 0.623 and its own gold-text ceiling's 0.986, because given entries
# *about* the person that do not hold the asked attribute an instruct model answers from them
# (`docs/log/mind-eval-bridge.md`). The reader was trained on this world and knows when the
# memory does not hold the answer; the bridge, which reads better, does not. ``"none"`` is the
# ungated arm, which is what every bridge number before this change was measured on.
BRIDGE_GATE_NONE = "none"
BRIDGE_GATES = (READER, BRIDGE_GATE_NONE)
DEFAULT_BRIDGE_GATE = READER

# Whether the entries the bridge is shown are collapsed to one per topic (``bridge_collapse``,
# row A14, 2026-09-19). On by default, unlike every other setting added to this module, because
# it is not a new mechanism but the memory's own supersession rule (``MemoryConfig.topic_sim``)
# applied where the model that cannot do recency reads: the bridge answered from the stale value
# on 0.315 of changed-fact questions against the reader's 0.183, and the default is the
# configuration decision 16 ships. It reaches the reader path nowhere at all, so no number
# measured before 2026-09-19 can move.
DEFAULT_BRIDGE_COLLAPSE = True

# Which corrector re-reads a drafted answer against what the memory still holds (``correct``,
# row A19, decision 26). ``"off"`` is the default and is every number measured before
# 2026-09-21: the answer is the first pass and nothing looks at it again. ``"snap"`` is the
# deterministic arm (`correct.snap`, no model call) and ``"denoise"`` the model pass
# (`correct.denoise`), measured on the string bench at +0.073 and **+0.120** verbatim over the
# single pass on the 1.5B reader (`docs/log/bench-strings-qwen2.md`). Strings and not a flag
# because there are two arms and a third is plausible, and ``correct=True`` would have to pick
# one of them silently.
CORRECT_OFF = "off"
CORRECT_SNAP = "snap"
CORRECT_DENOISE = "denoise"
CORRECTORS = (CORRECT_OFF, CORRECT_SNAP, CORRECT_DENOISE)
DEFAULT_CORRECT = CORRECT_OFF

# What one memory entry is when a line is told (``tell_unit``, row A14 T1, 2026-09-29). The reader
# was trained on one entry per told *line* (`scripts/train_reader.py`, ``task["facts"]``) and the
# system writes one per *sentence*, so a correction such as "Wait, that's not right. My film is
# Fargo." reaches the reader as a bare restatement with its change cue refused at the gate
# (`docs/research/22-memory-reader-interface.md`). ``"sentence"`` is every number measured before
# T1 and the default. ``"cue-merge"`` carries a sentence the gate refuses, or one that names nobody
# (`bind.mentions`), into the next sentence of the same line: the entry's *latents* encode the
# merged text, its *key* stays the kept sentence's own, so the gate and recall read what they read
# at ``"sentence"``. ``"line"`` writes the whole line as one entry, key and latents, as training did.
TELL_SENTENCE = "sentence"
TELL_CUE_MERGE = "cue-merge"
TELL_LINE = "line"
# ``"retire"`` (row A14 T2, 2026-09-29) writes exactly what ``"sentence"`` writes and uses the cue
# at the write instead of in the latents: T1 put the cue into what the reader reads and the reader
# took "cue" for "answer" (`docs/plan/endgame.md` row A14, "T1 measured"). A sentence that
# ``"cue-merge"`` would have carried a cue into is a *correction*, and it retires the older live
# entry it corrects (`Mind._retire_for`), which then is never recalled.
TELL_RETIRE = "retire"
TELL_UNITS = (TELL_SENTENCE, TELL_CUE_MERGE, TELL_LINE, TELL_RETIRE)
DEFAULT_TELL_UNIT = TELL_SENTENCE
# The key-cosine floor below which a correction retires nothing. Chosen and frozen by K0 on the
# dev complement (`scripts/t2_k0.py`, `docs/log/t2-k0.json`, 2026-09-29: precision 0.943, recall
# 0.940; every floor from -1 to 0.675 retires the same entries there, and this is the highest);
# read only at ``"retire"``.
DEFAULT_RETIRE_FLOOR = 0.675

# Row A14 R4 (pre-registered 2026-09-29): the order the reader is handed its entries in.
# ``"normal"`` is `Mind.order`'s oldest-first; ``"reversed"`` is the control that must break a
# reader trained so that order decides between versions (applied after the cap, and to the hop's
# rebuilt union). Off by default, and the off path is the old code path.
ENTRY_ORDER_NORMAL = "normal"
ENTRY_ORDER_REVERSED = "reversed"
ENTRY_ORDERS = (ENTRY_ORDER_NORMAL, ENTRY_ORDER_REVERSED)

# Decision 46 (2026-10-06, row A54): who reads the ask route's recall (``reader_form``). ``"latents"`` is
# every number measured before it and the default. ``"text"`` hands a text-trained reader (``text_reader``)
# each recalled entry's words (`LatentMemory.words`) instead of its latents, in the same order, number and
# looks (`Mind._payloads`). Retrieval, the gate, writes and sleep are vectors at either setting.
READER_LATENTS = "latents"
READER_TEXT = "text"
READER_FORMS = (READER_LATENTS, READER_TEXT)
# Under ``"text"``, whose call and fetch the hop during the answer is (``text_reads``). ``"after-fetch"`` is
# shape H: the latent reader decodes over latents with its own call and fetch, and the text reader then reads
# the words of the entries that decode ended with. ``"own"`` is shape T: the text reader's own decode, call and
# fetch over words, which needs a text reader with a query head and, under the call rule, a call head (row A54a
# trains them).
TEXT_AFTER_FETCH = "after-fetch"
TEXT_OWN = "own"
TEXT_READS = (TEXT_AFTER_FETCH, TEXT_OWN)
# What the text reader is handed for an entry (``text_words``). ``"archive"`` is the product: its words, else the
# reconstruction. The rest are row A54b's arm and mutants: ``"reconstructions"`` every entry as the latent
# reader's reconstruction (T-recon, the floor for a memory written before the archive); ``"rotated"`` words told
# in another memory (another episode); ``"next-id"`` the words of the next entry by id in the same memory.
TEXT_ARCHIVE = "archive"
TEXT_RECONSTRUCTIONS = "reconstructions"
TEXT_ROTATED = "rotated"
TEXT_NEXT_ID = "next-id"
TEXT_WORDS = (TEXT_ARCHIVE, TEXT_RECONSTRUCTIONS, TEXT_ROTATED, TEXT_NEXT_ID)
# What the binding, attribute and snap checks read under ``"text"`` (``checks_read``): the words the text
# reader read, or -- the fallback -- the latent reader's reconstructions, as at ``"latents"``.
CHECKS_WORDS = "words"
CHECKS_RECONSTRUCTIONS = "reconstructions"
CHECKS_READ = (CHECKS_WORDS, CHECKS_RECONSTRUCTIONS)
# How each string handed to the text reader was made (``Answer.text_read["as"]``).
READ_WORDS = "words"
READ_RECONSTRUCTED = "reconstructed"
READ_ROTATED = "rotated"
READ_NEXT_ID = "next-id"
# The rotated mutant before any other memory has been read: a fixed sentence, counted (as the shuffled query's
# fallback is), and the bank of other memories' words it draws from.
READ_ROTATED_NONE = "rotated-none"
ROTATED_NONE_TEXT = "Nothing else was said."
WORDS_BANK_SIZE = 4096


def reverse_entries(items: list) -> list:
    """The same items, last first: R4's order-reversal control. Its own inverse."""
    return list(reversed(items))

# Row A18's two closed-book arms, as ``Answer.closed_book`` names them. Strings and not a bool
# because the whole readability of the row is that the two arms differ in one thing and an
# artefact has to say which one it is: ``"weights"`` is the consolidation adapter answering and
# ``"base"`` is the published model answering, over the same prompt and the same decode. Every
# ordinary answer carries None, which is how a closed-book number can never be read as an ask.
CLOSED_BOOK_WEIGHTS = "weights"
CLOSED_BOOK_BASE = "base"

# What one sleep spends on row A18 when ``consolidate_weights`` is on. Both live here and not in
# `consolidate.py` because they are how *this* system sleeps, not what the adapter is; the shape
# of the adapter is the module's own (`consolidate.DEFAULT_RANK`).
DEFAULT_CONSOLIDATE_STEPS = 8
DEFAULT_CONSOLIDATE_LR = 2e-4

# ``jepa.mind.data`` owns the sentence splitter and the abstention rule, and every evaluator
# shares them. It is imported defensively for the same reason `scripts/eval_reader.py` keeps a
# local copy: this module must stay importable while that one is mid-edit. ``SHARED`` says which
# implementation is bound, so a number produced here can be read with its provenance.
try:  # pragma: no cover - the fallback path is exercised by hand, not in the suite
    from .data import is_abstention as _is_abstention, split_sentences as _split_sentences

    SHARED = "jepa.mind.data"
except Exception:  # noqa: BLE001
    _split_sentences = None
    _is_abstention = None
    SHARED = "local fallback in jepa.mind.system"


_FALLBACK_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]*[A-Z0-9])")


def split_sentences(text: str) -> list[str]:
    """The sentences of ``text``, in order, never empty for non-empty input.

    ``jepa.mind.data.split_sentences`` when it is importable (it knows about "U.S." and
    "[note 1]"); a stop-then-capital rule otherwise.
    """
    text = str(text).strip()
    if not text:
        return []
    if _split_sentences is not None:
        out = [s.strip() for s in _split_sentences(text) if s.strip()]
        if out:
            return out
    return [s.strip() for s in _FALLBACK_SPLIT.split(text) if s.strip()] or [text]


def _names_subject(named: dict, subject: dict) -> bool:
    """`bind.names_subject` on an entry's `bind.mentions` rather than its text (row A14 T2): the
    user in both, a shared name, or the same relation noun with owners that agree (an unsaid
    owner agrees with any)."""
    if subject["user"] and named["user"]:
        return True
    if subject["names"] & named["names"]:
        return True
    return any(phrase == phrase2 and (owner is None or owner2 is None or owner == owner2)
               for owner, phrase in subject["relations"] for owner2, phrase2 in named["relations"])


def is_abstention(pred: str) -> bool:
    """Does the reader's output say it does not know? ``jepa.mind.data``'s rule when present."""
    if _is_abstention is not None:
        return bool(_is_abstention(pred))
    return str(pred).strip().lower().replace("'", "").startswith(("i dont know", "i do not know"))


# The words a question starts with when it does not end in a question mark. Interrogatives and
# the auxiliaries and modals that front a yes/no question; nothing else is treated as one.
INTERROGATIVES = frozenset("who whom whose what which when where why how".split())
AUXILIARIES = frozenset(
    "is are was were am be been do does did can could will would shall should may might must "
    "have has had".split())

# ----- the three routes of a chat turn (decision 18, 2026-09-20) --------------------------------
# The user's first real session on the laptop: "hello" was routed as a fact and the write gate
# refused it ("I did not keep that."), "can you help me?" was routed as a question about the
# memory and the reader refused it in 0.34 s -- so, by ``bridge_gate="reader"``, the instruct
# model was never asked. The chat had two routes because the benchmark has two; an assistant
# needs a third. Strings and not an enum because they are written into artefacts and read back.
TELL = "tell"    # a fact about the user's life: encode, gate, write. No model call.
ASK = "ask"      # a question about what the user told it: recall, the gate, the refusals (A3).
CHAT = "chat"    # a greeting, a request, a task: recall, then the bridge as a plain assistant.
ROUTES = (TELL, ASK, CHAT)
# What ``WriteResult.action`` says when the gate refused a line (`types.WriteResult`). Named here
# because ``route`` reads it as the tie-break and a typo would silently turn the tie-break off.
REJECTED = "rejected"

# Row A34, the assistant's voice on a tell turn (pre-registered 2026-09-30, `docs/plan/endgame.md`
# Phase 6). ``off`` is every turn before it: the fixed strings of `fixed_ack`. ``on`` hands the
# bridge the sentence, what the write did and the old value it replaced; ``mutant`` is the row's
# control, the same call with the outcome permuted (`ACK_MUTANT`), which a judge that reads the
# replies must be able to tell apart from ``on`` or it is decoration.
TELL_VOICE_OFF, TELL_VOICE_ON, TELL_VOICE_MUTANT = "off", "on", "mutant"
TELL_VOICES = (TELL_VOICE_OFF, TELL_VOICE_ON, TELL_VOICE_MUTANT)
# Row A43 (decision 35, pre-registered 2026-10-02): a turn every piece of which went to tell keeps
# its acknowledgement as the opening, and the chat route then answers the whole message. ``off`` is
# every turn before it; ``mutant`` is the row's control, the same continuation with the
# conversation's history taken away, which must lose the cell where the message answers the
# assistant's own question.
ANSWER_TELLS_OFF, ANSWER_TELLS_ON, ANSWER_TELLS_MUTANT = "off", "on", "mutant"
# Row A43 v2 (pre-registered 2026-10-02 after A43's test): A43 with one change, the continuation asked
# with the plain chat prompt (`bridge.plain_chat_system`, the identity line alone) when its recall, with
# this turn's own writes left out, shows nothing. A43 recited the memory prompt there in 9 of 120 replies.
# ``on`` and ``mutant`` stay A43 (v1) exactly; ``v2-mutant`` is v2's control, v2 with no history.
ANSWER_TELLS_V2, ANSWER_TELLS_V2_MUTANT = "v2", "v2-mutant"
ANSWER_TELLS = (ANSWER_TELLS_OFF, ANSWER_TELLS_ON, ANSWER_TELLS_MUTANT, ANSWER_TELLS_V2, ANSWER_TELLS_V2_MUTANT)
# Row A45 (amended 2026-10-04, `docs/plan/endgame.md`): a message the tool-necessity head takes before routing
# goes to the chat route whole with this ``why`` and ``rule`` in its plan (`Mind._tool_head_route`).
WHOLE_TOOL_HEAD = "tool-head"
TOOL_HEAD_ROUTE = "A45"
# Row A40, who decides to ask on the chat route when ``clarify`` is on. ``rule`` is v1, every run
# before v2: the numpy rule (`clarify.underspecified`) asks before any model call. ``tool`` is
# v2-requests (pre-registered 2026-09-30): the rule is not consulted, the model is offered one tool,
# ``ask_user`` (`clarify.AskUserBox`), and an ask is a call to it.
CLARIFY_CHAT_RULE, CLARIFY_CHAT_TOOL = "rule", "tool"
CLARIFY_CHATS = (CLARIFY_CHAT_RULE, CLARIFY_CHAT_TOOL)
# The four outcomes a tell can have, as the bridge is told them. A retirement (row A14 T2) is an
# update: the older entry stops being recalled, which is what "updated" means to a user.
ACK_STORED, ACK_UPDATED, ACK_REPEAT, ACK_REFUSED = "stored", "updated", "repeat", "refused"
ACK_OUTCOMES = (ACK_STORED, ACK_UPDATED, ACK_REPEAT, ACK_REFUSED)
_ACK_OF_ACTION = {"stored": ACK_STORED, "updated": ACK_UPDATED, "strengthened": ACK_REPEAT,
                  REJECTED: ACK_REFUSED}
# A cycle and not a shuffle: every outcome goes to a different one, so every voiced turn of the
# mutant arm is told something false, and the arm is the same on every run.
ACK_MUTANT = {ACK_STORED: ACK_REPEAT, ACK_REPEAT: ACK_REFUSED, ACK_REFUSED: ACK_UPDATED,
              ACK_UPDATED: ACK_STORED}
# Which outcome speaks for a turn whose writes differ: a change is what a user most needs to hear
# about, then something new, then a repeat, and a refusal only when nothing else happened.
ACK_PRIORITY = (ACK_UPDATED, ACK_STORED, ACK_REPEAT, ACK_REFUSED)


def ack_outcome(action: str, retired: bool = False) -> str:
    """The outcome the bridge is told for one ``WriteResult.action`` (row A34): ``stored``,
    ``updated``, ``repeat`` or ``refused``. ``retired`` is a stored write that retired the entry it
    corrects (``tell_unit="retire"``), which is an update to the person who said it."""
    if action == "stored" and retired:
        return ACK_UPDATED
    try:
        return _ACK_OF_ACTION[str(action)]
    except KeyError:
        raise ValueError(f"no tell outcome for the write action {action!r}") from None


def turn_outcome(outcomes) -> str | None:
    """The one outcome that speaks for a turn (`ACK_PRIORITY`), or None for a turn with none."""
    have = set(outcomes)
    return next((o for o in ACK_PRIORITY if o in have), None)


def fixed_ack(actions) -> str:
    """What a tell turn has said since before row A34, from its write actions: the floor that row
    is judged against, and the reply whenever a voiced one is cut or fails."""
    actions = list(actions)
    if not actions:
        return "I did not catch anything there."
    if all(a == REJECTED for a in actions):
        return "I did not keep that."
    if any(a in ("stored", "updated") for a in actions):
        return "Noted."
    return "I know."


def answer_tells_setting(value) -> str:
    """``answer_tells`` as `Mind` holds it (row A43): False or ``"off"``, True or ``"on"``, or
    ``"mutant"``; and row A43 v2's ``"v2"`` and ``"v2-mutant"``. A string and not a bool, as
    ``tell_voice`` is, because the row's control is a third setting; a harness that switches arms on
    one loaded ``Mind`` sets the attribute through this. True stays v1, so every A43 run reproduces."""
    if isinstance(value, bool):
        return ANSWER_TELLS_ON if value else ANSWER_TELLS_OFF
    if value is None or str(value) not in ANSWER_TELLS:
        raise ValueError(f"answer_tells is False, True or one of {ANSWER_TELLS}, got {value!r}")
    return str(value)


# Whose life a question is about. A question that names the user -- in the first person, or in
# the second person *about what the assistant holds* -- is a question about the memory and keeps
# the memory path and its refusals; one that names nobody ("what is the capital of France?") is
# conversation. Tokens, not substrings: "mine" must not match "determine", and "i" must not match
# every word with an i in it.
FIRST_PERSON = frozenset("i me my mine myself we us our ours ourselves".split())
# "you" is the *assistant*, so it is not evidence on its own -- "can you help me?" is a request,
# not a question about the user's life, and that turn is exactly what decision 18 exists for. It
# counts only in front of a verb about what the assistant is holding: "do you remember where I
# live?" is a memory question (and would be one anyway, for its "I").
MEMORY_VERBS = frozenset("know knew remember remembered recall recalled keep kept hold held "
                         "store stored".split())

# What a turn asks the assistant to *do*. Checked first and on the whole turn, question or not,
# because a request is a request however it is punctuated: "write a short note about my cat" and
# "can you help me?" are both tasks, and the possessive in the first must not send it to the
# memory path to be answered with a span or a refusal.
# "forget" joined the list on 2026-09-21 with row A17's tools: "forget what I told you about the
# hallway light" is a thing the assistant is being asked to *do* -- and with the tools attached it
# is a thing it can do (`tools.ToolBox.forget`) -- where before it fell through to rule 4 and was
# offered to the write gate as a fact about the user's life, which is the one reading of it that
# is certainly wrong. The cheapest reversal, if a transcript shows it hurting, is to drop the word.
REQUEST_VERBS = frozenset("""
write draft summarise summarize list help plan explain translate tell give make suggest
describe compose rewrite rephrase name count pick choose recommend invent forget
""".split())
# Politeness and modals a request may be wrapped in, skipped before the verb is read. "you" is
# here because "can you write..." is the commonest shape of all; "i" is not, because "I write
# for a living" is a fact and not a request.
REQUEST_LEAD = frozenset("can could would will please may you ok okay so now just also and then".split())
# Openings that are conversation by themselves. A greeting routes to conversation **only when
# the line names nobody in the first person**: "hey" is a greeting and "hey, my sister lives in
# Oslo" is a fact with a greeting in front of it, and losing the second to this list would be a
# fact the memory never saw.
GREETINGS = frozenset("hello hi hey hiya heya greetings thanks thank cheers bye goodbye "
                      "ok okay haha hah lol morning".split())

_WORD = re.compile(r"[a-z]+")


def compose_text(first: str, second: str) -> str:
    """Two reconstructions as one composite sentence pair: A's, then B's, each ended with a full
    stop if it does not end itself, joined by a space.

    The order is the order the reader was trained to read ("My sister is called Ottoline.
    Ottoline lives in Tromsø." is the shape the conversational layer put in front of it), and the
    punctuation is there because the encoder's sentence splitter and the reader both treat a
    missing stop as a run-on -- "whippetillon" is what that costs (`docs/log/2026-09-19.md`).
    Empty if either half is empty: a composite of nothing is nothing.
    """
    a, b = str(first).strip(), str(second).strip()
    if not a or not b:
        return ""
    if a[-1] not in ".!?":
        a += "."
    if b[-1] not in ".!?":
        b += "."
    return f"{a} {b}"


def is_question(text: str) -> bool:
    """Is this line a question rather than something being told?

    Three rules, in order, and no more, because this is the one place a chat turn is routed and
    a rule nobody can predict is worse than a rule that is sometimes wrong:

    1. it ends with "?";
    2. it ends with "." or "!" -- somebody who punctuated a sentence has said what it is, so
       "Do not forget the milk." is a statement;
    3. otherwise, its first word is an interrogative or a fronted auxiliary, which is how an
       unpunctuated question is written ("where does Anna live").
    """
    text = str(text).strip()
    if not text:
        return False
    if text.endswith("?"):
        return True
    if text[-1] in ".!":
        return False
    first = re.sub(r"[^a-z']", "", text.split()[0].lower())
    return first in INTERROGATIVES or first in AUXILIARIES


def words(text: str) -> list[str]:
    """``text`` as lower-cased word tokens. An apostrophe splits, so "I'm" is ["i", "m"] and the
    "i" is found; a hyphen splits too, which costs nothing here because no word in any list
    below has one."""
    return _WORD.findall(str(text).lower())


def is_request(text: str) -> bool:
    """Does this turn ask the assistant to *do* something?

    The first word that is not politeness or a modal (`REQUEST_LEAD`) is a verb from
    `REQUEST_VERBS`. That reads "write a note", "can you help me?", "please summarise what you
    know about my job" and "give me three names for a grey cat" as the requests they are, and
    reads "What do I usually cook?" as the question it is, because "what" stops the scan.

    One consequence, stated rather than discovered: a memory question phrased as a request --
    "can you tell me what my cat is called?" -- is a request here and takes the chat route. It
    is still answered from the same recalled entries, by the same model, and what it loses is
    the reader's gate (`Mind.bridge_gate`), so a memory that holds nothing about it may be
    answered out of the model's own head with the chat route's honesty rule as the only guard.
    The cheapest reversal, if a transcript shows it hurting, is to drop "tell" from
    `REQUEST_VERBS`.
    """
    said = words(text)
    at = 0
    while at < len(said) and said[at] in REQUEST_LEAD:
        at += 1
    return at < len(said) and said[at] in REQUEST_VERBS


def about_the_user(text: str) -> bool:
    """Is this question about the user's own life, rather than about the world?

    A first-person pronoun or possessive anywhere in it (`FIRST_PERSON`), or "you" in front of a
    verb about what the assistant holds (`MEMORY_VERBS`). "Where do I live?" and "do you remember
    the shed code?" are; "what is the capital of France?" is not.

    A second consequence, stated for the same reason `is_request`'s is: a question about a third
    party *by name* -- "where does Anna live?" -- names nobody in the first person and takes the
    chat route. It still recalls the same entries and is still answered from them, by the same
    model, and what it loses is the reader's gate. Closing it needs the memory (does it hold an
    entry about "Anna"?), which would make the routing a function of what is stored; that is a
    bigger change than decision 18 asked for and it is not made here.
    """
    said = words(text)
    if any(word in FIRST_PERSON for word in said):
        return True
    return any(word == "you" and said[i + 1] in MEMORY_VERBS for i, word in enumerate(said[:-1]))


# Row A38 step 9c (pre-registered 2026-10-05): the user's own people, pets and home, named without a first-person word.
# Step 9b found personal requests phrased that way ("Write captions for a photo book of Mum's life", "Draft an email to
# the boss") going bare under step 9's first-person reading. The lists were pruned on design data only
# (`scripts/a38_step9c.py --mode design`, `docs/log/a38-step9c-design.md`) and are registered word for word.
# A kin word counts as a name when no determiner or possessive stands directly before it: "for Mum", "Dad's tablets",
# not "a mum" or "Sam's dad" (the apostrophe splits, so "Sam's" ends in the token "s"). Only the word directly
# before is read, so "a single mum" counts: a false reading, on the side that keeps the honesty rule.
KIN_NAMES = frozenset("mum mom mummy mommy mam mama momma dad daddy papa nan nana nanna gran granny grandma grandmom "
                      "grandad granddad grandpa gramps grampa auntie aunty aunt uncle".split())
NAME_DETERMINERS = frozenset("a an the his her their its your whose this that these those every each any some no one "
                             "s another".split())
# "the" and a role, the role written in lower case ("the Boss" and "the House" are names, not roles); a possessive or
# a hyphen may follow it ("the cat's", "the cat-sitter"), and "of" may not ("the other half of the year", "the house
# of commons": a part of something, not a person). Nouns a request uses of anyone's ("the car", "the office", "the
# child") are left out, and so is "the oldest", which comes before a noun more often than it stands for one.
HOUSEHOLD_ROLES = (
    "wife", "husband", "hubby", "missus", "missis", "other half", "kids", "children", "baby", "babies", "toddler",
    "twins", "eldest", "youngest", "little one", "little ones", "grandchildren", "grandkids", "grandson",
    "granddaughter", "in-laws", "mother-in-law", "father-in-law", "sister-in-law", "brother-in-law", "son-in-law",
    "daughter-in-law", "folks", "family", "boss", "team", "dog", "dogs", "cat", "cats", "puppy", "kitten", "pets",
    "house", "flat", "garden", "landlord", "landlady", "neighbour", "neighbours", "neighbor", "neighbors", "nanny",
    "babysitter", "childminder")
# The longest role first, so "the sister-in-law" reads as itself and "the little ones" is not "little one".
_HOUSEHOLD = re.compile(r"\b[Tt][Hh][Ee]\s+("
                        + "|".join(re.escape(r).replace(r"\ ", r"\s+")
                                   for r in sorted(HOUSEHOLD_ROLES, key=len, reverse=True))
                        + r")(?:'s|’s|s'|')?(?!\w)(?!\s+of\b)")
_NAME_TOKEN = re.compile(r"[A-Za-z]+")


def about_the_users_people(text: str) -> bool:
    """Does this message name the user's own people, pets or home without a first-person word?

    A kin word used as a name (`KIN_NAMES`, with no word of `NAME_DETERMINERS` directly before it; "nan" only as
    written "Nan", because in lower case it is NaN), or "the" and a household role written in lower case
    (`HOUSEHOLD_ROLES`). "Write a toast for Grandad" and "plan a walk for the dog" are; "write a card a dad would
    like" and "explain the house of commons" are not. It reads words, not whose they are, so "a story in which the
    dog finds its way home" is read as personal too, and so is "a story about a single dad", where the word before
    "dad" is not a determiner: a false reading keeps step 6's prompt, the side step 9b showed is safe. It is read only
    by row A38 step 9c's setting, and only where the whole-turn plan reads no handed-over shape (`Mind.turn_detail`):
    a word problem's "the kids" are its characters.
    """
    text = str(text)
    toks = _NAME_TOKEN.findall(text)
    for i, tok in enumerate(toks):
        low = tok.lower()
        if low in KIN_NAMES and (low != "nan" or tok == "Nan") and not (i and toks[i - 1].lower() in NAME_DETERMINERS):
            return True
    return _HOUSEHOLD.search(text) is not None


def route(text: str, gate_verdict: str | None = None) -> str:
    """Which of the three things this line is: ``"tell"``, ``"ask"`` or ``"chat"``.

    A pure function of the line and, at most, of what the write gate then did with it
    (decision 18 of `docs/plan/endgame.md`, 2026-09-20). Four rules, in this order, and no more,
    for the reason `is_question` gives three: a rule nobody can predict is worse than a rule that
    is sometimes wrong.

    1. **A request is conversation** (`is_request`), whatever its punctuation and whoever it
       mentions. "Write two sentences about my cat" has a possessive in it and is not a question
       about the memory; it is a task, and the memory is context for it.
    2. **A question is ``ask`` when it is about the user's own life** (`about_the_user`) and
       ``chat`` when it is not. That is the line decision 18 draws: questions about what the user
       told it keep the memory path and its refusals (row A3), and "what is the capital of
       France?" is not one of them.
    3. **A greeting that names nobody is conversation** (`GREETINGS`): "hello", "thanks", "ok".
       With a first-person pronoun in the line it is a statement with a greeting in front of it
       and falls through to the next rule, because losing "hey, my sister lives in Oslo" to this
       list would be a fact the memory never saw.
    4. **Everything else is ``tell``**, and the write gate is the tie-break. There is no
       capitalisation test for a proper noun here on purpose: it would only separate two paths
       that end in the same place, and the gate -- a trained score on the sentence's own key --
       decides between them with better evidence. So a line the gate **rejects** was not a fact
       (that is what the gate is), and with ``gate_verdict="rejected"`` this returns ``"chat"``:
       the turn is answered as conversation instead of being met with "I did not keep that.",
       which is the exact reply the user got to "hello".

    ``gate_verdict`` is None everywhere the tie-break does not apply -- it is only passed by
    `Mind.turn_detail` with ``assistant=True``, so a run without the assistant routes exactly as
    the chat did before this existed. Note what rule 4 does *not* do: a line routed ``chat`` is
    never also told. One route per turn; the rules above decide which, and a fact the gate would
    have kept is a fact only if the rules sent it to the gate.
    """
    text = str(text).strip()
    if not text:
        return CHAT
    if is_request(text):
        return CHAT
    if is_question(text):
        return ASK if about_the_user(text) else CHAT
    said = words(text)
    if said and said[0] in GREETINGS and not any(word in FIRST_PERSON for word in said):
        return CHAT
    if gate_verdict is not None and str(gate_verdict) == REJECTED:
        return CHAT
    return TELL


# ----- row A41: a task is routed whole (pre-registered 2026-10-01) -------------------------------
# `Mind.turn_detail` splits a message at every line and sentence and routes each piece on its own,
# so a multiple-choice question was about six turns, a GSM8K problem about four and a HumanEval
# prompt nine or more, and option lines and the statements of a word problem were offered to the
# memory as facts (A38 step 2's finding, `docs/plan/endgame.md`). With ``Mind(whole_turn=True)`` the
# message is read first, as one thing (`whole_turn_plan`): a task goes to the chat route once, whole,
# with the memory recalled as its context, and inside it only a first-person statement about the
# user's life is still offered to the write gate. Every other message is routed as it was.
#
# Written on `configs/a41-routing-dev.jsonl` and frozen before its one run on an independent author's
# held-out set (`scripts/eval_routing.py`); `whole_turn_fingerprint` pins what was measured. Every
# list below is a word list read by a regular expression, and nothing here imports a model.
WHOLE_OPTIONS, WHOLE_CODE, WHOLE_MATHS, WHOLE_LINES = "options", "code", "maths", "lines"
WHOLE_REQUEST, WHOLE_CHAT_QUESTION = "request", "chat_question"
# The shapes no fact about the user and no question about the memory ever takes. They are read on a
# message of any length, because "If I save $5 a week, how much will I have after 12 weeks?" is one
# sentence and `route` sends it to ask for its "I". The other triggers are read only on a message of
# two pieces or more, so a one-sentence turn is otherwise routed exactly as decision 18 routes it.
WHOLE_SHAPES = (WHOLE_OPTIONS, WHOLE_CODE, WHOLE_MATHS, WHOLE_LINES)
WHOLE_TRIGGERS = WHOLE_SHAPES + (WHOLE_REQUEST, WHOLE_CHAT_QUESTION)

_LINE = re.compile(r"[^\n]+")
# An option or a numbered or bulleted item at the start of a line: "A. Earth", "B) Mars", "C: Nepal",
# "(c) Saturn", "1) 90", "2. Nimbly", "- joyful". Two of them in a message of several lines make it a
# choice or a list.
_OPTION_LINE = re.compile(r"^\s*(?:\(\s*[A-Ha-h1-9]\s*\)|(?:[A-H]|[a-h]|[1-9]\d?)[.):]|[-*•+])\s+\S")
# Options written along one line: "A) shark B) dolphin", "(a) noun (b) verb" (two letters), or
# "A. 21 B. 27 C. 29" (three, since "Plan A. Then" has one).
_INLINE_PAREN = re.compile(r"(?:^|\s)\(?([A-Da-d])\)\s+\S")
_INLINE_DOT = re.compile(r"(?:^|\s)([A-D])[.:]\s+\S")
_MC_PHRASE = re.compile(r"\b(?:true or false|select all that apply|odd one out|multiple[- ]choice|options are|"
                        r"choices are|the options|the choices|answer choices|which option|which answer)\b", re.I)
# Code anywhere: a fence, backticks, a call ("os.getcwd()", "print(add(2, 3))"), or an identifier no
# prose spells ("useEffect", "old_photos"). A plural in brackets ("friend(s)") is not a call.
_FENCE = re.compile(r"```|~~~")
_BACKTICKS = re.compile(r"`[^`\n]+`")
_CALL = re.compile(r"\b[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*\(([^()\n]*)\)")
_PLURAL_BRACKET = frozenset({"s", "es", "ren", "ies"})
# camelCase made of word-like pieces ("useEffect", "getElementById"; not the password "gscWetnYsF") and
# snake_case. Neither is read in a sentence about a credential (`_CREDENTIAL`), whose value is a value.
_IDENT = re.compile(r"(?<![\w.@/])(?:[a-z]{2,}(?:[A-Z][a-z]+)+\d*|[a-z][a-z0-9]*_[a-z0-9_]+)\b(?![\w.]*@)")
# A token dense with the symbols of code, a pattern or markup ("^[A-Z]{2}\d{4}$", "{{name}}").
_SYMBOLS = frozenset("[]{}()<>^$\\|=;")
_CREDENTIAL = re.compile(r"\b(?:password|passcode|passphrase|username|user name|login|handle|pin|wifi|wi-fi|"
                         r"e-?mail)\b", re.I)
# A line of code inside a message of several lines: indented, opened by a keyword, closed by a brace
# or a semicolon, holding an operator prose does not use, or a shell command.
_CODE_START = re.compile(
    r"^\s*(?:def|class|import|return|elif|else\b|try\b|except\b|finally\b|function\b|const\s|var\s|public\s|"
    r"private\s|protected\s|static\s|void\s|#include|package\s|using\s|fn\s|func\s|from\s+\S+\s+import\b|"
    r"(?:for|while|if|with)\s.*:\s*$|let\s+\w+\s*=|SELECT\s|INSERT\s|UPDATE\s|DELETE\s|CREATE\s|FROM\s|COPY\s|"
    r"RUN\s|CMD\s|ENV\s|<\?php|</?[A-Za-z][^>]*>|[{}]|\$\s|>>>|sudo\s|pip\s|npm\s|git\s|cd\s|rm\s|mkdir\s|"
    r"python3?\s|docker\s|curl\s)")
_CODE_END = re.compile(r"(?:[{};]|\):|=\s*\[\])\s*$")
_CODE_SYMBOLS = re.compile(r"==|!=|<=|>=|=>|->|\+=|-=|\*=|/=|&&|\|\||::|\w\[[^\]\n]*\]|\b\w+\s*=\s*[\[{('\"\w]")
# A line that hands over what follows: "Here is my function:", "Question: ...", "Options: ...".
_LABEL = re.compile(r"^\s*(?:question|questions|options?|answer|context|text|passage|input|output|example|task|"
                    r"problem|choices?)\s*:", re.I)
# Numbers, as digits ("$18", "3:15", "1,200", "15%") and as words.
_NUMBER = re.compile(r"(?<![\w.])[$£€]?\d+(?:[.,:/]\d+)*")
NUMBER_WORDS = frozenset(
    "two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
    "eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand million billion "
    "dozen twice thrice double triple half quarter".split())
# What a word problem asks for: a quantity, or an operation to perform.
_MATHS_QUESTION = re.compile(
    r"\bhow (?:many|much|long|far|old|fast|tall|high|big|heavy|often|deep|wide|large|quickly|soon)\b|"
    r"\bwhat (?:is|was|will be|would be|are|were)\b[^?]{0,40}\b(?:total|sum|difference|product|quotient|average|"
    r"mean|median|cost|price|area|perimeter|volume|percent|percentage|ratio|value|speed|rate|profit|amount|"
    r"remainder|result|probability|chance)\b|"
    r"\bwhat (?:percent|percentage|fraction|proportion)\b|\bwhat(?:'s| is| was)\s+[$£€]?\d|"
    r"\bwhat (?:does|did|do|will|would) \w+ (?:earn|pay|cost|spend|make|save|weigh|owe|get|have)\b", re.I)
_MATHS_VERB = re.compile(r"^\s*(?:please\s+)?(?:find|calculate|compute|determine|solve|work out|evaluate|simplify|"
                         r"estimate|round|add up|multiply|divide|subtract|factori[sz]e|prove|show that|convert)\b",
                         re.I)
_ARITHMETIC = re.compile(r"\d\s*[-+*/×÷^]\s*\d")
# Verbs that open a request and that neither `REQUEST_VERBS` nor `clarify.ACTION_VERBS` holds. A bare
# verb opening a piece is an imperative: a statement in this chat has a subject ("I", "my sister").
TASK_VERBS = frozenset("""
complete solve calculate compute find determine answer show prove classify identify select sort format edit
improve generate create design build implement debug refactor review analyse analyze evaluate outline brainstorm
define simplify expand continue finish use keep include avoid remove replace consider assume imagine act pretend
respond output provide read mention focus highlight emphasise emphasize start begin end limit structure organise
organize prepare put turn try do go ensure think reason justify argue discuss critique rank rate grade score match
fill label correct verify test run draw sketch plot tabulate contrast predict estimate paraphrase reword polish
tidy quiz teach walk talk break come
""".split())
# The verbs of a request that operate on text the message hands over: what follows is material, not news.
TEXT_VERBS = frozenset("fix proofread rewrite rephrase reword translate summarise summarize paraphrase correct edit "
                       "improve shorten lengthen check review format simplify analyse analyze critique grade convert "
                       "sort turn polish tidy proof".split())
# Politeness, modals and fillers skipped before a request's verb is read (`REQUEST_LEAD` and more).
_POLITE = REQUEST_LEAD | frozenset("pls plz kindly first next finally but hey hi quickly".split())
# After an opening verb, a word that makes it a noun: "Name's Sam.", "Plan is to visit Rome.", "Test
# results came back fine.".
_NOUN_NEXT = frozenset("s is was are were has had will would can could went came got seems seemed results".split())
# Openers that look like a verb and are not a request: "Look, my sister ...", "Keep in mind I'm ...".
_DISCOURSE = re.compile(r"^\s*(?:\w+\s*[,!]|keep in mind|bear in mind|note that|remember that|let's see|"
                        r"let me (?:tell|explain|think|see|say|start|introduce|describe|recap|update|share)|"
                        r"guess what|believe (?:it|me)|trust me|mind you|imagine my|to be honest|turns out)", re.I)
# What a request asks to be made or found ("I need a packing list", "I'm looking for a gift").
DELIVERABLES = frozenset("""
list plan recipe recipes email letter message note poem story name names summary outline script function program
essay speech toast caption slogan tagline title headline description bio itinerary schedule menu workout routine
quiz lesson explanation example examples idea ideas suggestion suggestions tip tips advice recommendation
recommendations help hand answer translation review template checklist guide breakdown comparison overview joke
jokes riddle song lyrics rhyme haiku limerick paragraph sentence synonym definition formula code query regex table
chart budget timeline agenda response reply apology invitation eulogy pitch proposal gift present book books film
films movie movies show podcast restaurant game games activity hobby course app way phrase logo design draft
""".split())
_DELIVERABLE = "(?:" + "|".join(sorted(DELIVERABLES)) + ")"
# A statement that asks: "I want you to ...", "I'd like a short bio", "I need help with ...".
_INDIRECT = re.compile(
    r"\b(?:i|we)(?:'d| would)\s+(?:really\s+)?(?:like|love|appreciate)\s+(?:you\b|it if you|if you|help|ideas|"
    r"suggestions|advice|tips|recommendations|to (?:know|see|get|have|hear|learn|find|understand))|"
    r"\b(?:i|we)(?:'d| would)\s+(?:really\s+)?(?:like|love|appreciate)\s+(?:a|an|some)\s+(?:[\w-]+\s+){0,2}?"
    + _DELIVERABLE + r"\b|"
    r"\b(?:i|we)\s+(?:really\s+)?(?:need|want|wanted)\s+(?:you\b|your help|help|some help|a hand|ideas|some ideas|"
    r"suggestions|advice|tips|recommendations)|"
    r"\b(?:i|we)\s+(?:really\s+)?(?:need|want)\s+(?:a|an|some|the)\s+(?:[\w-]+\s+){0,2}?" + _DELIVERABLE + r"\b|"
    r"\b(?:i|we)(?:'m| am|'re| are)\s+(?:looking for|after)\s+(?:some\s+|a\s+|an\s+)?(?:[\w-]+\s+){0,2}?"
    + _DELIVERABLE + r"\b|"
    r"\bi(?:'m| am)?\s*(?:was\s+)?wonder(?:ing)?\s+(?:if|whether)\s+(?:you|u)\b|"
    r"\bi(?:'m| am)?\s*(?:was\s+)?wonder(?:ing)?\s+(?:what|how|which|where|why|who)\b[^.?!]*\b(?:should|could|can|"
    r"would|to)\b|"
    r"\bit(?:'d| would) be (?:great|nice|good|helpful|lovely|amazing|awesome|cool) if you\b|\bhelp (?:me|us)\b|"
    r"\blet me know\b|"
    r"^\s*(?:just\s+|so\s+)?(?:looking for|need|want|wanted)\s+(?:a|an|some|help|ideas|suggestions|advice|tips|"
    r"recommendations|your)\b|"
    r"^\s*(?:just\s+|so\s+)?(?:looking for|need|want|wanted)\s+(?:[\w-]+\s+){0,2}?" + _DELIVERABLE + r"\b")
# A question that asks for advice, a suggestion or an explanation, which is a task and not a question
# about what was told: "What should I name him?", "Any tips?", "Why does it crash?".
_HELP = re.compile(
    r"\b(?:should|shall|could|can|might|must|would)\s+(?:i|we)\b|"
    r"\bhow\s+(?:do|can|could|should|would|might)\s+(?:i|we|you|one)\b|\bhow\s+to\b|"
    r"\b(?:ideas?|suggestions?|tips?|advice|recommendations?|recommend|suggest|thoughts|opinion|alternatives?)\b|"
    r"\bwhat(?:'s| is| are| would be)\s+(?:a\s+|an\s+|the\s+|some\s+)?(?:good|best|better|nice|great|fun|easy|quick|"
    r"healthy|cheap|right|ideal|fastest|simplest|safest|easiest|proper|correct|difference)\b|"
    r"\b(?:what|which|where)\s+are\s+some\b|^\s*(?:and\s+|so\s+|but\s+)?why\b|\bwhat if\b|\bhow about\b|"
    r"\bis\s+(?:it|that|this|there)\s+(?:a\s+)?(?:ok|okay|safe|worth|better|normal|possible|bad|wise|good|healthy|"
    r"enough|true|right|way|problem|chance)\b|"
    r"\bdo you (?:think|have|know (?:any|of|a|an|how|what to|if|whether|why))\b|"
    r"\b(?:can|could|would|will) you\s+(?!remind\b|remember\b|recall\b)\w+|"
    r"\bhelp (?:me|us)\b|\b(?:need|any|some|your) help\b|\bexplain\b|\bwhat does .+ mean\b|\bmeaning of\b|"
    r"\bwhat(?:'s| is) (?:wrong|going on)\b|\bwhat am i (?:missing|doing wrong)\b|\bany (?:idea|way|chance)\b")
# Who a question can point back to with a pronoun: a relation or a named person in a statement before it.
PERSON_PRONOUNS = frozenset("he she him her his hers they them their theirs".split())
# "it" points back to a thing the user owns ("I renamed my boat. What was it called before?") unless a
# word marks it as the weather, a place or a time ("Is it nice there?", "How long does it take?").
THING_PRONOUNS = frozenset({"it", "its"})
_WORLD_IT = frozenset("there like take weather time far rain raining sunny cold hot warm snow snowing".split())
RELATIONS = frozenset("""
sister sisters brother brothers mum mom mother dad father parent parents wife husband partner son sons daughter
daughters kid kids child children baby boyfriend girlfriend fianc friend friends boss manager colleague colleagues
coworker coworkers neighbour neighbours neighbor neighbors cousin cousins aunt uncle niece nephew grandma
grandmother granny gran nan grandad granddad grandfather grandpa grandparents grandson granddaughter stepmother
stepfather stepmom stepdad stepson stepdaughter flatmate roommate housemate teacher doctor dentist therapist
landlord landlady family dog dogs cat cats puppy kitten pet pets horse rabbit hamster tortoise parrot twin twins
""".split())
_RELATION = "(?:" + "|".join(sorted(RELATIONS, key=lambda w: (-len(w), w))) + ")"
_NAMED = (re.compile(r"\b(?i:my|our)\s+(?:[\w-]+\s+){0,2}?(?i:" + _RELATION + r")\s+([A-Z][a-z]+)"),
          re.compile(r"\b(?i:called|named)\s+([A-Z][a-z]+)"),
          re.compile(r"\b([A-Z][a-z]+)(?:,| is)\s+(?i:my|our)\s+(?:[\w-]+\s+)?(?i:" + _RELATION + r")\b"))
# Words that introduce a thing a later "the <thing>" can point back to ("a new dog" ... "the dog").
_INTRODUCERS = frozenset("a an my our new his her their".split())
# The user as subject or owner. "me" and "us" alone are the object of a request ("write me a poem").
_USER_WORDS = frozenset("i my mine we our ours".split())
# A first-person sentence inside a task that is about the task and not the user's life: what they are
# making, wanting or thinking, a limit on the work, or a thing the work is about.
_COUNT = (r"(?:\d+|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|thirty|forty|fifty|"
          r"hundred|a hundred|a few|a couple of)")
_TASK_CONTEXT = re.compile(
    r"\b(?:i|we)(?:'m| am|'re| are)\s+(?:\w+ly\s+|also\s+|just\s+|still\s+|now\s+)?(?:writing|preparing|drafting|"
    r"making|building|creating|designing|putting together|organi[sz]ing|planning|hosting|giving|presenting|applying|"
    r"working on|doing|trying|looking|hoping|wondering|thinking|struggling|stuck|confused|unsure|not sure|curious|"
    r"interested|about to|launching|redoing|updating|editing|revising|translating|reading|choosing|"
    r"deciding|comparing|booking|shopping|packing|cooking|baking|throwing|setting up|using)\b|"
    r"\b(?:i|we)\s+(?:really\s+)?(?:need|want|wanna|have to|must|should|hope|wish|wonder|think|guess|believe|suppose|"
    r"reckon|mean|tried|keep|kept|don't know|do not know|wrote|made|copied|pasted|can only|don't want|do not want|"
    r"don't need|do not need|don't have time)\b|"
    r"\b(?:i|we)\s+(?:can't|cannot|can not|couldn't)\s+(?:\w+\s+)?(?:figure|work out|get|seem|find|decide|remember|"
    r"understand|make|do|write|fix|tell|think|choose|work|access|open|log|load|install|run|compile)\b|"
    r"\b(?:i|we)(?:'ll|'d| will| would| shall)\b|"
    r"\b(?:i|we)(?:'m| am|'re| are)\s+expecting\s+(?:about\s+|around\s+)?" + _COUNT + r"\b|"
    r"\b" + _COUNT + r"[\s-]+(?:words?|pages?|paragraphs?|sentences?|characters?|slides?|bullet points?|bullets?|"
    r"lines?|verses?|stanzas?|minutes? long|seconds? long)\b|"
    r"\b(?:my|our)\s+(?:[\w-]+\s+)?(?:boss|teacher|manager|client|clients|professor|tutor|editor|lecturer|instructor|"
    r"supervisor|team|company|customer|customers|school|university|publisher)\s+(?:wants|needs|asked|asks|said|says|"
    r"requires|prefers|expects)\b|"
    r"\b(?:i|we)(?:'ve| have|'ve got| have got| got)\s+(?:an?\s+|some\s+|this\s+|the\s+|my\s+)?(?:[\w-]+\s+)?(?:essay|"
    r"exam|test|assignment|interview|presentation|meeting|deadline|question|problem|issue|bug|error|homework|"
    r"project|task|draft|idea|ideas)\b")
# "I have six subjects and three weeks" is the size of the task; "We have two cats" is the user's life.
_HAVE_COUNT = re.compile(r"\b(?:i|we)(?:'ve| have|'ve got| have got)\s+(?:only\s+|just\s+|about\s+|around\s+)?"
                         + _COUNT + r"\s+([\w-]+)(?:\s+([\w-]+))?")
# "We have chicken, rice and spinach" is what the task has to work with; "I have a dog, a cat and two
# rabbits" is the user's household.
_INVENTORY = re.compile(r"\b(?:i|we)(?:'ve| have|'ve got| have got| got)\s+([^.;:!?]*,[^.;:!?]*\band\b[^.;:!?]*)")
# Going to do something is the task ("I'm going to write a eulogy"); going somewhere is the user's life
# ("I'm going to Lisbon in May"). Read on the text as typed, for the capital.
_GOING_TO = re.compile(r"\b(?i:i|we)(?:'m|’m| am|'re|’re| are)\s+going to\s+(?![A-Z])"
                       r"(?!(?:the|a|an|my|our|his|her|their|see|visit|stay|be|live|move)\b)")
ARTEFACTS = frozenset("""
essay draft code function script program programme query error bug email letter message text paragraph sentence
sentences poem story report article document file slides slide presentation speech talk homework assignment
question answer resume cv post reply caption summary outline list prompt output result exam quiz project thesis
dissertation application proposal blog website app recipe menu plan schedule budget spreadsheet table chart
audience readers tone style deadline length format lesson dockerfile config server database repo repository
notebook laptop computer phone setup regex loop component page site template agenda itinerary workout routine
customers clients users listeners viewers
""".split())
_ARTEFACT = re.compile(r"\b(?:my|our|this|the|these|that|his|her|their|your)\s+(?:[\w-]+\s+)?(?:"
                       + "|".join(sorted(ARTEFACTS)) + r")\b")
_POINTERS = frozenset("it this these those here below above following attached".split())
# A piece that presents what follows ("Here are the numbers:", "This is my draft").
_PRESENT = re.compile(r"^\s*(?:here(?:'s| is| are)|below (?:is|are)|the following|attached (?:is|are)|see below|"
                      r"this is (?:my|our|the)\s+(?:[\w-]+\s+)?(?:" + "|".join(sorted(ARTEFACTS)) + r"))\b")


def _plain(text: str) -> str:
    """Lower case with straight apostrophes, which is what every expression above is written for."""
    return str(text).replace("’", "'").replace("‘", "'").lower()


def message_lines(text: str) -> list[str]:
    """The non-empty lines of a message, as typed."""
    return [m.group(0) for m in _LINE.finditer(str(text)) if m.group(0).strip()]


def _has_call(text: str) -> bool:
    return any(m.group(1).strip().lower() not in _PLURAL_BRACKET for m in _CALL.finditer(text))


def _symbolic(text: str) -> bool:
    """A token with three symbols of code or markup in it (`_SYMBOLS`): no word of prose has one."""
    return any(sum(ch in _SYMBOLS for ch in token) >= 3 for token in str(text).split())


def _code_token(text: str) -> bool:
    """An identifier or a symbol-dense token, outside a sentence about a credential."""
    return not _CREDENTIAL.search(text) and bool(_IDENT.search(text) or _symbolic(text))


def code_line(line: str) -> bool:
    """Is this line of a message of several lines code: indented, opened by a keyword, closed by a
    brace or semicolon, or holding an operator, a call or an identifier prose does not use?"""
    s = str(line).rstrip()
    return bool(s.strip()) and bool(
        s[:1] in " \t" or _CODE_START.match(s) or _CODE_END.search(s) or _CODE_SYMBOLS.search(s)
        or _FENCE.search(s) or _BACKTICKS.search(s) or _has_call(s) or _code_token(s))


def option_line(line: str) -> bool:
    """Does this line start like an option or an item of a list ("A. Earth", "(b) receive", "- sad")?"""
    return bool(_OPTION_LINE.match(str(line)))


def _has_options(text: str, lines: list[str]) -> bool:
    if len(lines) > 1 and sum(option_line(ln) for ln in lines) >= 2:
        return True
    paren = {m.group(1).lower() for m in _INLINE_PAREN.finditer(text)}
    dots = {m.group(1) for m in _INLINE_DOT.finditer(text)}
    return len(paren) >= 2 or len(dots) >= 3 or bool(_MC_PHRASE.search(text))


def _has_code(text: str, lines: list[str]) -> bool:
    if _FENCE.search(text) or _BACKTICKS.search(text) or _has_call(text) or _code_token(text):
        return True
    return len(lines) > 1 and any(code_line(ln) for ln in lines)


def count_numbers(text: str) -> int:
    """How many quantities ``text`` names, in digits or in words ("twice" counts)."""
    return len(_NUMBER.findall(str(text))) + sum(w in NUMBER_WORDS for w in words(text))


def is_maths(text: str, pieces: list[str] | None = None) -> bool:
    """A word problem: a quantity and an operation to perform ("Find its area.", "Convert 72 degrees
    Fahrenheit to Celsius."), or two quantities and a question for a quantity ("how many", "what is
    15% of 240")."""
    pieces = split_sentences(text) if pieces is None else pieces
    n = count_numbers(text)
    if n >= 1 and any(_MATHS_VERB.match(p) for p in pieces):
        return True
    # Beside a question for a quantity, "one" is a quantity too ("eat one, how many are left?").
    n += sum(w == "one" for w in words(text))
    return n >= 2 and any(is_question(p) and (_MATHS_QUESTION.search(p) or _ARITHMETIC.search(p)) for p in pieces)


def _opening(text: str) -> tuple[str | None, str | None]:
    """The first word after politeness and fillers (`_POLITE`), and the word after it."""
    said = words(text)
    at = 0
    while at < len(said) and said[at] in _POLITE:
        at += 1
    return (said[at] if at < len(said) else None), (said[at + 1] if at + 1 < len(said) else None)


def asks_for_help(question: str) -> bool:
    """Is this question a request for advice, a suggestion or an explanation (`_HELP`)?"""
    return bool(_HELP.search(_plain(question)))


def is_task_request(piece: str) -> bool:
    """Does this piece ask the assistant to do something?

    A question asks when `is_request` says so (the pre-registered test) or when it asks for help
    (`asks_for_help`). Anything else asks when it opens with a verb of `REQUEST_VERBS`,
    `clarify.ACTION_VERBS` or `TASK_VERBS` -- "Keep it short.", "Avoid puns.", "Come up with five
    names." -- unless the verb is a discourse marker ("Look, my sister ...", "Keep in mind I'm ...") or
    a contraction ("Name's Sam."), or when it is a request put as a statement (`_INDIRECT`: "I want you
    to ...", "I'd like a short bio", "I need a packing list").
    """
    from .clarify import ACTION_VERBS  # strings only; clarify imports this module's neighbours

    text = str(piece)
    if is_question(text):
        return is_request(text) or asks_for_help(text)
    verb, after = _opening(text)
    if verb is not None and after not in _NOUN_NEXT and is_request(text):
        return True
    if verb == "let" and after in ("s", "us") and not _DISCOURSE.match(text):
        return True
    if (verb in ACTION_VERBS or verb in TASK_VERBS) and after not in _NOUN_NEXT and not _DISCOURSE.match(text):
        return True
    return bool(_INDIRECT.search(_plain(text)))


def _user_statement(piece: str, where: str) -> bool:
    """A statement `route` tells that names the user as subject or owner."""
    return where == TELL and any(w in _USER_WORDS for w in words(piece))


def _named_people(statements: list[str]) -> set[str]:
    """Names introduced as people or pets: "my brother Sam", "a dog called Rex", "Anna is my sister"."""
    return {m.group(1) for s in statements for pattern in _NAMED for m in pattern.finditer(s)}


def refers_back(question: str, earlier: list[str], wheres: list[str] | None = None) -> bool:
    """Does ``question`` point back to the user's own statement earlier in the same message?

    "My sister moved. Where does she live now?" -- a personal pronoun after a statement naming a
    relation or a person; "My brother Sam moved. Where did Sam live?" -- a name the statement
    introduced; "My brother got a new dog. What's the dog's name?" -- "the" before a thing the
    statement introduced. Such a question is about the user's life, which is `route`'s line for ask,
    though it names nobody in the first person.
    """
    wheres = [route(p) for p in earlier] if wheres is None else wheres
    statements = [p for p, w in zip(earlier, wheres) if _user_statement(p, w)]
    if not statements:
        return False
    asked = words(question)
    told = {w for s in statements for w in words(s)}
    names = _named_people(statements)
    if any(w in PERSON_PRONOUNS for w in asked) and (told & RELATIONS or names):
        return True
    if any(w in THING_PRONOUNS for w in asked) and not set(asked) & _WORLD_IT and told & {"my", "our"}:
        return True
    if names & set(re.findall(r"\b[A-Z][a-z]+\b", str(question))):
        return True
    # "the dog", "the old teacher": a thing the statement introduced, or a relation it named.
    known = {b for s in statements for a, b in zip(words(s), words(s)[1:]) if a in _INTRODUCERS} | (told & RELATIONS)
    return any(w in ("the", "that", "this") and set(asked[i + 1:i + 3]) & known for i, w in enumerate(asked))


def tellable_in_task(piece: str, where: str) -> bool:
    """Inside a message routed whole, is this piece still offered to the write gate?

    Only a first-person statement about the user's life (`_user_statement`) that is not about the task:
    not a request (`is_task_request`), not a line of code or an option, not what they are making,
    wanting or thinking (`_TASK_CONTEXT`), not a thing the task is about (`_ARTEFACT`: "my essay", "the
    audience"), and nothing that points at the material ("it", "this", "here") or quotes it.
    """
    text = str(piece).strip()
    plain = _plain(text)
    if not _user_statement(text, where) or is_task_request(text):
        return False
    if option_line(text) or code_line(text) or text.endswith(":") or re.search(r"[\"“”]", text):
        return False
    if _TASK_CONTEXT.search(plain) or _ARTEFACT.search(plain) or _PRESENT.match(plain) or _GOING_TO.search(text):
        return False
    if any(not {m.group(1), m.group(2)} & RELATIONS for m in _HAVE_COUNT.finditer(plain)):
        return False
    if any(not set(words(m.group(1))) & RELATIONS for m in _INVENTORY.finditer(plain)):
        return False
    return not any(w in _POINTERS for w in words(text))


def _hands_over(lines: list[str]) -> bool:
    """Does a message of several lines hand over what follows: a label ("Question: ..."), a
    presentation ("Here is my function:"), or a line ending in a colon over lines that are not all plain
    statements ("Some news:" over "My sister got engaged." hands over nothing)?"""
    if len(lines) < 2:
        return False
    for i, line in enumerate(lines):
        if _LABEL.match(line) or _PRESENT.match(_plain(line)):
            return True
        if line.rstrip().endswith(":"):
            rest = [p for ln in lines[i + 1:] for p in split_sentences(ln)]
            if not rest or not all(route(p) == TELL and not is_task_request(p) and not code_line(p)
                                   and not option_line(p) for p in rest):
                return True
    return False


def _material(lines: list[str], pieces: list[str], requests: list[int]) -> bool:
    """Does the message hand over text to work on, so that none of its sentences is news about the
    user? A line that presents what follows, or a request whose verb works on text ("Fix the grammar
    in these sentences.", "Translate this into French.")."""
    if any(_PRESENT.match(_plain(p)) for p in pieces) or any(_PRESENT.match(_plain(ln)) for ln in lines):
        return True
    return any(_opening(pieces[i])[0] in TEXT_VERBS for i in requests)


def whole_turn_plan(text: str, pieces: list[str] | None = None, wheres: list[str] | None = None) -> dict:
    """Row A41: is this message one task, to be answered on the chat route as one message?

    ``pieces`` are `split_sentences`' and ``wheres`` the route each piece would take on its own
    (`route` by default; `Mind` passes its own, rows A33 and A40 included). Returns ``{"whole",
    "why", "tell", "ask"}``:

    * ``whole`` and ``why``: the message is a task when it is shaped like one at any length -- options
      (`WHOLE_OPTIONS`), code (`WHOLE_CODE`), a word problem (`WHOLE_MATHS`) -- or, with several lines,
      hands over what follows ("Here is my function:", `WHOLE_LINES`); or when, with two pieces or more,
      one of them asks for something (`is_task_request`, `WHOLE_REQUEST`) or is a question `route` sends
      to chat that does not point back to the user's own statement (`refers_back`,
      `WHOLE_CHAT_QUESTION`).
    * ``tell``: the pieces of a whole message still offered to the write gate (`tellable_in_task`),
      none when the message is shaped like a task or hands over material.
    * ``ask``: in a message that is not whole, the questions `route` sent to chat that point back to the
      user's statement before them: they are about the user's life and go to ask.

    A message of statements only, a single question about the user and a statement followed by a
    question about the user are therefore what they were, with that one exception.
    """
    text = str(text)
    pieces = split_sentences(text) if pieces is None else list(pieces)
    wheres = [route(p) for p in pieces] if wheres is None else list(wheres)
    lines = message_lines(text)
    why = []
    if _has_options(text, lines):
        why.append(WHOLE_OPTIONS)
    if _has_code(text, lines):
        why.append(WHOLE_CODE)
    if is_maths(text, pieces):
        why.append(WHOLE_MATHS)
    if _hands_over(lines):
        why.append(WHOLE_LINES)
    requests: list[int] = []
    if len(pieces) > 1:
        requests = [i for i, p in enumerate(pieces) if is_task_request(p)]
        if requests:
            why.append(WHOLE_REQUEST)
        if any(w == CHAT and is_question(p) and i not in requests and not refers_back(p, pieces[:i], wheres[:i])
               for i, (p, w) in enumerate(zip(pieces, wheres))):
            why.append(WHOLE_CHAT_QUESTION)
    if not why:
        ask = [i for i, (p, w) in enumerate(zip(pieces, wheres))
               if w == CHAT and is_question(p) and refers_back(p, pieces[:i], wheres[:i])]
        return {"whole": False, "why": [], "tell": [], "ask": ask}
    if set(why) & set(WHOLE_SHAPES) or _material(lines, pieces, requests):
        return {"whole": True, "why": why, "tell": [], "ask": []}
    tell = [i for i, (p, w) in enumerate(zip(pieces, wheres)) if i not in requests and tellable_in_task(p, w)]
    return {"whole": True, "why": why, "tell": tell, "ask": []}


def _whole_turn_parts_v1() -> dict:
    """What v1's fingerprint is taken over: its word lists, its expressions and the source of the
    functions that read them."""
    import inspect

    from .clarify import ACTION_VERBS

    lists = {"numbers": NUMBER_WORDS, "task_verbs": TASK_VERBS, "text_verbs": TEXT_VERBS, "polite": _POLITE,
             "noun_next": _NOUN_NEXT, "deliverables": DELIVERABLES, "pronouns": PERSON_PRONOUNS,
             "relations": RELATIONS, "things": THING_PRONOUNS, "world_it": _WORLD_IT, "symbols": _SYMBOLS,
             "introducers": _INTRODUCERS, "user": _USER_WORDS, "artefacts": ARTEFACTS, "pointers": _POINTERS,
             "plural": _PLURAL_BRACKET, "action_verbs": ACTION_VERBS, "request_verbs": REQUEST_VERBS,
             "request_lead": REQUEST_LEAD, "first_person": FIRST_PERSON, "greetings": GREETINGS,
             "memory_verbs": MEMORY_VERBS}
    parts = {name: sorted(value) for name, value in lists.items()}
    parts["patterns"] = [p.pattern for p in (
        _LINE, _OPTION_LINE, _INLINE_PAREN, _INLINE_DOT, _MC_PHRASE, _FENCE, _BACKTICKS, _CALL, _IDENT, _CREDENTIAL,
        _CODE_START, _CODE_END, _CODE_SYMBOLS, _LABEL, _NUMBER, _MATHS_QUESTION, _MATHS_VERB, _ARITHMETIC,
        _DISCOURSE, _INDIRECT, _HELP, _TASK_CONTEXT, _HAVE_COUNT, _INVENTORY, _GOING_TO, _ARTEFACT, _PRESENT,
        *_NAMED)]
    parts["source"] = [inspect.getsource(f) for f in (
        split_sentences, is_question, words, is_request, about_the_user, route, _plain, message_lines, _has_call,
        _symbolic, _code_token, code_line, option_line, _has_options, _has_code, count_numbers, is_maths, _opening,
        asks_for_help, is_task_request, _user_statement, _named_people, refers_back, tellable_in_task, _hands_over,
        _material, whole_turn_plan)]
    return parts


def whole_turn_fingerprint(rule: str = "v1") -> str:
    """sha256 over row A41's word lists and expressions and the source of the functions that read
    them, as `self_route_fingerprint` does for A33 v2: the held-out run records it and a test pins
    it, so the rule measured once is the rule that runs. ``rule="v2"`` adds v2's own lists,
    expressions and functions to v1's, which v2 calls (`whole_turn_plan_v2`), and ``rule="v3"``
    adds v3's to both, which v3 calls (`whole_turn_plan_v3`); v1's and v2's values are the ones
    pinned since their held-out runs. ``rule="v1.1"`` adds v1.1's section to v1's, which it calls
    (`whole_turn_plan_v11`), and nothing of v2's or v3's, which it does not; ``rule="v1.2"`` adds
    v1.2's section to v1.1's two, which it calls (`whole_turn_plan_v12`)."""
    import json

    if rule == "v1":
        parts = _whole_turn_parts_v1()
    elif rule == "v2":
        parts = {"v1": _whole_turn_parts_v1(), "v2": _whole_turn_parts_v2()}
    elif rule == "v3":
        parts = {"v1": _whole_turn_parts_v1(), "v2": _whole_turn_parts_v2(), "v3": _whole_turn_parts_v3()}
    elif rule == "v1.1":
        parts = {"v1": _whole_turn_parts_v1(), "v1.1": _whole_turn_parts_v11()}
    elif rule == "v1.2":
        parts = {"v1": _whole_turn_parts_v1(), "v1.1": _whole_turn_parts_v11(), "v1.2": _whole_turn_parts_v12()}
    elif rule == "v1.3":
        parts = {"v1": _whole_turn_parts_v1(), "v1.1": _whole_turn_parts_v11(), "v1.2": _whole_turn_parts_v12(),
                 "v1.3": _whole_turn_parts_v13()}
    elif rule == "v1.4":
        parts = {"v1": _whole_turn_parts_v1(), "v1.1": _whole_turn_parts_v11(), "v1.2": _whole_turn_parts_v12(),
                 "v1.3": _whole_turn_parts_v13(), "v1.4": _whole_turn_parts_v14()}
    else:
        raise ValueError(f"whole_turn rules are 'v1', 'v2', 'v3', 'v1.1', 'v1.2', 'v1.3' and 'v1.4', got {rule!r}")
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode("utf-8")).hexdigest()


# ----- row A41 v2: casual writing (pre-registered 2026-10-01) ------------------------------------
# v1 was scored once on an independent author's held-out set and missed casual text: questions with
# no "?", "can u ..." and "pls ..." requests, maths stories that end in an imperative ("If ...,
# calculate ..."), lower-case run-ons the sentence splitter leaves whole, and "remind me / tell me /
# show me" meaning a question about the user (`docs/plan/endgame.md`, "A41 v1 measured" and "A41
# v2"). v2 is a casual reading in front of v1, chosen with ``Mind(whole_turn="v2")``. It calls v1's
# functions and reads v1's lists and never edits either, so ``whole_turn=True`` (or ``"v1"``) is v1
# byte for byte, which `whole_turn_fingerprint` pins.
#
# Written on dev only -- `configs/a41v2-routing-dev.jsonl` (the builder's casual messages), v1's
# held-out set (spent by its one run) and v1's dev file -- and frozen before its one run on a fresh
# held-out set (`scripts/eval_routing.py --rule v2`). Every list is a word list read by a regular
# expression over the casual reading (`casual_text`); nothing here imports a model.
WHOLE_TURN_V1, WHOLE_TURN_V2 = "v1", "v2"
WHOLE_TURN_RULES = (WHOLE_TURN_V1, WHOLE_TURN_V2)


def whole_turn_rule(setting) -> str | None:
    """The rule a ``whole_turn`` setting names: None for off (False or None), ``"v1"`` for True or
    "v1" (every run before v2 passed True), ``"v2"`` for "v2"."""
    if setting is None or setting is False:
        return None
    if setting is True or setting == WHOLE_TURN_V1:
        return WHOLE_TURN_V1
    if setting == WHOLE_TURN_V2:
        return WHOLE_TURN_V2
    raise ValueError(f"whole_turn is False, True, {WHOLE_TURN_V1!r} or {WHOLE_TURN_V2!r}, got {setting!r}")


# Casual spellings read as the spelling v1's lists are written for. Only ever for *reading* a
# message: what is told, asked or handed to the chat route is the text as typed. Words that are
# also ordinary words ("ill", "id", "were", "its", "well") are not here, since reading "were" as
# "we're" would turn a past tense into a present.
CASUAL_SPELLINGS = {
    "u": "you", "ya": "you", "ur": "your", "r": "are", "pls": "please", "plz": "please", "plse": "please",
    "pleaseee": "please", "pleasee": "please", "thx": "thanks", "im": "i'm", "ive": "i've", "youre": "you're",
    "youve": "you've", "theyre": "they're", "shes": "she's", "hes": "he's", "thats": "that's", "theres": "there's",
    "whats": "what's", "wats": "what's", "wat": "what", "wot": "what", "wut": "what", "whos": "who's",
    "wheres": "where's", "whens": "when's", "hows": "how's", "whys": "why's", "whatre": "what are",
    "whered": "where did", "whatd": "what did", "howd": "how did", "dont": "don't", "doesnt": "doesn't",
    "didnt": "didn't", "cant": "can't", "couldnt": "couldn't", "wouldnt": "wouldn't", "shouldnt": "shouldn't",
    "wont": "won't", "isnt": "isn't", "arent": "aren't", "wasnt": "wasn't", "werent": "weren't",
    "havent": "haven't", "hasnt": "hasn't", "wanna": "want to", "gonna": "going to", "gotta": "got to",
    "gimme": "give me", "lemme": "let me", "cud": "could", "shud": "should", "wud": "would", "abt": "about",
    "bc": "because", "cuz": "because", "coz": "because", "tmrw": "tomorrow", "tmr": "tomorrow", "b4": "before",
    "idk": "i don't know", "dunno": "don't know", "kinda": "kind of", "sorta": "sort of", "rn": "right now",
    "appt": "appointment", "bday": "birthday", "pic": "picture", "pics": "pictures", "msg": "message",
    "txt": "text", "info": "information", "w/": "with", "smth": "something", "sth": "something",
    "sb": "somebody", "ppl": "people", "pw": "password", "num": "number", "no.": "number",
    "2day": "today", "2nite": "tonight", "2moro": "tomorrow", "gr8": "great", "l8r": "later", "thnx": "thanks",
    "thanx": "thanks", "how 2": "how to",
}
_CASUAL_WORD = re.compile(r"(?<![\w'])(" + "|".join(re.escape(w) for w in sorted(CASUAL_SPELLINGS, key=len, reverse=True))
                          + r")(?![\w'])")


def casual_text(text: str) -> str:
    """``text`` as v2 reads it: lower case, straight apostrophes, and its casual spellings
    (`CASUAL_SPELLINGS`) written out -- "whats ur bday" reads "what's your birthday"."""
    return _CASUAL_WORD.sub(lambda m: CASUAL_SPELLINGS[m.group(1)], _plain(text))


# Words a casual message opens with before it says anything: skipped before a question or a
# request is looked for, never anywhere else.
CASUAL_FILLERS = frozenset("""
ok okay k kk so um umm uh uhh er erm hmm hm oh ooh ah ahh wait hey hi hiya heya hello yo oi right alright also and
but btw lol haha omg ugh quick quickly question q random sorry actually anyway anyways well honestly seriously
guys mate dude babe there real just now then thanks again
""".split())
_AUX_V2 = r"(?:is|are|was|were|am|do|does|did|can|could|will|would|should|shall|may|might|must|has|have|had)(?:n't)?"
_WH_V2 = r"(?:what|where|when|who|whom|whose|which|why|how)"
_PRONOUN_V2 = r"(?:i|you|he|she|it|we|they)"
# How a question starts, read after the fillers: an interrogative and an auxiliary, with up to two
# words between that are not a pronoun ("which ward was she on", "what time is my flight" -- but not
# "what i was thinking" or "where she lives", which are clauses inside a statement); a contracted
# interrogative ("what's", "who's"); "how" with a measure; an interrogative subject with its verb
# ("who wrote hamlet", "what happened"); an auxiliary in front of its subject ("is it safe", "can i",
# "did my parents say"); or an open request for opinions ("anyone know", "any tips").
_WH_ONSET = re.compile(
    r"^" + _WH_V2 + r"(?:'s|'re|'d|'ve|'ll)\b|^(?:which|what|whose)\s+[\w-]+'s\b"
    r"|^" + _WH_V2 + r"(?:\s+(?!" + _PRONOUN_V2 + r"\b)[\w'-]+){0,2}?\s+" + _AUX_V2 + r"\b"
    r"|^how\s+(?:many|much|long|far|old|often|big|tall|heavy|fast|soon|come|about)\b|^(?:how|what|where|when|which)\s+to\b"
    r"|^(?:what|who)\s+(?:\w+ed|wrote|won|made|built|sang|ran|came|went|happens|lives|works|owns|says|knows|means)\b")
_AUX_ONSET = re.compile(
    r"^" + _AUX_V2 + r"\s+(?:i|you|he|she|it|we|they|my|your|his|her|its|our|their|the|this|that|these|those|there|"
    r"a|an|any|anyone|anybody|someone|somebody|everyone|people|[a-z]+'s)\b"
    r"|^(?:is|are|was|were)\s+(?:[\w'-]+\s+){1,2}?(?:ok|okay|safe|bad|good|healthy|fine|normal|worth|better|"
    r"necessary|true|real|possible|legal|allowed)\b")
_OPEN_ONSET = re.compile(r"^(?:anyone|anybody)\s+(?:know|got|have|tried)\b|^know\s+any\b"
                         r"|^any\s+(?:good\s+|easy\s+|quick\s+|cheap\s+)?(?:tips|ideas|idea|advice|suggestions|"
                         r"recommendations|recs|thoughts)\b")
# Openings that look like a question and are an exclamation.
_EXCLAIM = re.compile(
    r"^(?:what\s+(?:a|an)\b|what\s+(?:luck|fun|joy|a\s+day)\b|how\s+(?:cool|nice|great|lovely|sweet|cute|funny|weird|"
    r"odd|strange|annoying|sad|rude|lucky|amazing|awesome|exciting|kind|good|bad|awful|terrible|fun|crazy|wild|"
    r"embarrassing|typical)\b|who\s+(?:knew|cares)\b|why\s+not\b|guess\s+what\b|can't\s+(?:believe|wait)\b"
    r"|(?:can|could|would)\s+you\s+believe\b)")


def _past(word: str) -> bool:
    """A word that reads as a past tense: "-ed" on a stem of three letters or more, not "-eed"
    ("moved", "booked"; not "breed", "need" or "red")."""
    return len(word) > 4 and word.endswith("ed") and not word.endswith("eed")


# A short lead-in before a comma or colon that says nothing yet: "hey quick one,", "sorry to bother
# you,", "on a coffee run,", "pandas q:". It names nobody in the first person, asks nothing, and has
# no verb of a request or a past tense in it ("write a short," and "moved to leeds," are the message
# itself). Before a comma it must also open on a preposition or be words of a lead-in only, since
# "the dentist rang," is news.
_LEAD_IN = re.compile(r"^([^,:;.!?]{1,40})([,:;])\s+")
_LEAD_IN_NOT = frozenset("need want like love wanna".split())
_LEAD_IN_WORDS = CASUAL_FILLERS | frozenset("one question q sorry to bother you random thought dear assistant update "
                                            "context fyi note heads up for the record".split())
_PREPOSITIONS = frozenset("on in at for by as with about regarding re from of to after before during".split())


def _after_fillers(reading: str) -> str:
    """A casual reading (`casual_text`) without its opening fillers and lead-in, which is where a
    question or a request starts."""
    s = reading.strip()
    for _ in range(3):
        while True:
            m = re.match(r"^([a-z']+)\b[\s,.!:;-]*", s)
            if not m or m.group(1) not in CASUAL_FILLERS or m.end() >= len(s):
                break
            s = s[m.end():]
        m = _LEAD_IN.match(s)
        if not m:
            break
        lead = m.group(1)
        said = words(lead)
        if (not said or len(said) > 4 or any(w in _USER_WORDS or w in V2_REQUEST_VERBS or w in _LEAD_IN_NOT
                                             or _past(w) for w in said)
                or _WH_ONSET.match(lead) or _AUX_ONSET.match(lead) or _OPEN_ONSET.match(lead) or _EXCLAIM.match(lead)):
            break
        if m.group(2) == "," and not (said[0] in _PREPOSITIONS or lead.strip().endswith("-wise")
                                      or all(w in _LEAD_IN_WORDS for w in said)):
            break
        s = s[m.end():]
    return s


def is_question_v2(text: str) -> bool:
    """Is this piece a question, as casual writing puts one?

    An exclamation (`_EXCLAIM`: "what a week lol", "can you believe it?") never is. Otherwise a "?"
    at its end is a question, and a "." or "!" is a statement, as in v1 (`is_question`). With
    neither, it is a question when, after its fillers and lead-in (`_after_fillers`), it starts the
    way a question starts (`_WH_ONSET`, `_AUX_ONSET`, `_OPEN_ONSET`): "whats my moms bday again" and
    "wait what did i say my landlords name was" are questions; "when i was little i lived in spain"
    is not.
    """
    raw = str(text).strip()
    if not raw:
        return False
    head = _after_fillers(casual_text(raw))
    if _EXCLAIM.match(head):
        return False
    if re.search(r"\?[?!.\s]*$", raw):
        return True
    if raw[-1] in ".!" or not head:
        return False
    return bool(_WH_ONSET.match(head) or _AUX_ONSET.match(head) or _OPEN_ONSET.match(head))


# What a question about the user's own world asks for. "tell me her old number" is about the user's
# life where "tell me a joke" is not; "I forgot my nephew's name" asks where "I forgot my umbrella"
# tells.
ATTRIBUTES = frozenset("""
name names surname nickname number numbers phone mobile email address postcode zip birthday anniversary code
password passcode pin login username wifi size date day time appointment reg registration plate age school
teacher doctor dentist gp vet job office flight train booking reservation room floor shift class lesson
schedule plan order account policy insurance membership locker allergy allergies type blood
""".split())
_ATTRIBUTE = "(?:" + "|".join(sorted(ATTRIBUTES)) + ")"
_DELIVERABLE_ASKED = re.compile(r"^(?:a|an|some|another|me\s+a|something|anything)\b")
# "remind me / tell me / show me / give me / confirm ...", after fillers and a polite lead ("can u",
# "pls").
_ASK_BACK = re.compile(r"^(?:(?:can|could|would|will)\s+you\s+|please\s+|kindly\s+|just\s+|quickly\s+)*"
                       r"(?:(remind|tell|show|give)\s+me|(confirm))\b\s*(.*)$")
_FORGOT = re.compile(r"^(?:i\s+)?(?:(?:always|totally|completely|kind\s+of|just)\s+)?(?:forgot|forget|forgotten|"
                     r"can't\s+remember|cannot\s+remember|can\s+not\s+remember|don't\s+remember|do\s+not\s+remember|"
                     r"can't\s+recall|don't\s+recall)\b\s*(.*)$")
_FIRST_PERSON_V2 = re.compile(r"\b(?:i|i'm|i've|i'd|i'll|my|mine|myself|we|we're|we've|our|ours|us)\b")


def _first_person(reading: str) -> bool:
    return bool(_FIRST_PERSON_V2.search(reading))


def _names_attribute(rest: str) -> bool:
    """A possessive or "the" in front of an attribute (`ATTRIBUTES`): "her old number", "my
    nephew's name", "the wifi password"."""
    return bool(re.search(r"\b(?:my|our|his|her|their|the|[a-z]+'s)\s+(?:[\w'-]+\s+){0,3}?" + _ATTRIBUTE + r"\b",
                          rest))


def asks_back(reading: str) -> bool:
    """Is this piece the user asking for something of their own back -- "remind me where i parked",
    "tell me my wifi password", "show me what i told you about my car", "i forgot my gym locker
    code" -- whatever its punctuation? Not "remind me to call mum" (a reminder), "remind me how
    photosynthesis works" or "remind me what a mortgage is" (general), "tell me a joke about my cat"
    (something made), "show me how to ..." (a how-to)."""
    head = _after_fillers(reading)
    m = _ASK_BACK.match(head)
    if m:
        verb, rest = m.group(1) or m.group(2), m.group(3).strip()
        said = words(rest)
        if not said or said[0] == "to" or _DELIVERABLE_ASKED.match(rest):
            return False
        if said[0] == "how" and said[1:2] == ["to"]:
            return False
        if re.match(r"^(?:about\s+)?(?:what|who)\s+(?:a|an)\s+", rest):
            return False
        if said[0] in ("how", "why") and not _first_person(rest):
            return False
        if _first_person(rest):
            return True
        return verb == "remind" or (verb != "confirm" and _names_attribute(rest))
    m = _FORGOT.match(head)
    if m:
        rest = m.group(1).strip()
        said = words(rest)
        if not said or said[0] == "to":
            return False
        return bool(re.match(r"^" + _WH_V2 + r"\b", rest)) or _names_attribute(rest)
    return False


# Cues that a question is about what the user told it, though it names nobody in the first person:
# "whats the dogs vet number again", "what did she say they'd call it", "the dog's vet appointment".
_MEMORY_CUE = re.compile(
    r"\bagain\b|\blast\s+time\b|\bthe\s+other\s+day\b|\bdid\s+(?:he|she|they|you|i|we)\s+(?:say|tell|mention|call|"
    r"want|ask|recommend|suggest|book|pick|choose|send)\b|\bthe\s+(?:" + _RELATION + r")(?:'s|s')\s")
# A question asking for advice, a suggestion, a how-to or an explanation (v1's `_HELP`, and these).
_HELP_V2 = re.compile(
    r"\bwhat\s+(?:can|should|would)\s+(?:i|we|you)\s+do\b|\bwhat\s+do\s+(?:i|we)\s+do\s*(?:now|then|here|about\s+it)?"
    r"[\s?!.]*$"
    r"|\bhow\s+(?:long|much|many|often|far|soon)\s+(?:do|does|should|can|would|will)\s+(?:i|we|you|one)\s+(?!have\b)\w+"
    r"|\b(?:is|are)\s+(?:[\w'-]+\s+){0,3}?(?:ok|okay|safe|bad|good|healthy|fine|normal|worth\s+it|better|necessary)"
    r"(?:\s+(?:to|for|if)\b|[\s?!.]*$)"
    r"|\b(?:would|should|could)\s+(?:suit|work\s+(?:for|best)|be\s+(?:best|better|good|ok|okay))\b"
    r"|\bways?\s+to\b|\bhow\s+to\b|\bwhat(?:'s| is)\s+there\s+to\s+(?:do|see|eat|visit)\b"
    r"|\b(?:any|some)\s+(?:good\s+|easy\s+|quick\s+|cheap\s+)?(?:tips|ideas|idea|advice|suggestions|recommendations|"
    r"recs|thoughts)\b"
    r"|\bhow\s+(?:does|do|can|could|would|should)\s+(?:a|an|the|it|this|that|they|these|those)\b"
    r"|\bwhat(?:'s|\s+is|\s+are|\s+was)\s+(?:a|an)\s+"
    r"|\b(?:which|what)\s+[\w'-]+\s+(?:would|should|could)\s+(?:be|i|we)\b"
    r"|\b(?:does|do|should|can|would|will)\s+(?:a|an)\s+\w+"
    r"|\b(?:quickest|easiest|best|fastest|cheapest|simplest|safest|healthiest)\s+(?:way|ways|thing|option|to)\b"
    r"|\bare\s+there\s+(?:any\s+)?\w+"
    r"|\bwhat(?:'s| is)\s+the\s+(?:difference|point|best|easiest|fastest|quickest|cheapest|simplest|right|correct|"
    r"proper|healthiest|safest)\b|\bwhich\s+(?:is|one\s+is)\s+(?:better|best|right|correct)\b|\bpros\s+and\s+cons\b"
    r"|\bshould\s+i\b|\bwhat\s+should\b|\bdo\s+(?:you|u)\s+(?:think|reckon|recommend)\b")
# Questions about the world, even after the user says something about their own or names
# themselves: the weather there, what to see, a currency, what happened in a battle. Strong cues
# only: "best" and "oldest" are as often a best friend and an oldest son.
_WORLD = re.compile(
    r"\b(?:weather|temperature|climate|forecast|currency|currencies|capital\s+(?:city|of)|population|time\s+zone|"
    r"visa|visas|like\s+there|there\s+to\s+(?:do|see|eat|visit)|worth\s+(?:visiting|seeing|doing)|famous\s+for|"
    r"known\s+for|happened|history|invented|discovered|meaning|stand\s+for|tallest|biggest|largest|longest|"
    r"highest|smallest|deepest|what\s+languages?|speak\s+there|how\s+far\s+is|how\s+long\s+does\s+it\s+take)\b")
# A help-shaped question that asks for something the memory holds: the floor of a friend's place,
# the way onto a flat's wifi, the reward a pet likes, a film the user would pick. Decision 18 sends
# these to ask, and v2 leaves them there (row A3's refusals stay theirs).
_STORED_ACCESS = re.compile(
    r"\bwhich\s+floor\b|\b(?:get|go)\s+(?:on|onto)\s+(?:the\s+)?(?:wifi|wi-fi|internet|network)\b"
    r"|\bconnect\s+to\s+(?:the\s+)?(?:wifi|wi-fi|network)\b|\bas\s+a\s+(?:reward|treat)\b|\bwould\s+i\s+(?!be\b)\w+")

V2_REQUEST_VERBS = REQUEST_VERBS | frozenset("""
brainstorm generate create design outline proofread fix translate convert compare summarise summarize rewrite
shorten simplify paraphrase reword polish edit improve debug refactor review check solve calculate compute define
find recommend quiz teach show explain draw sketch build implement format sort rank rate critique correct analyse
analyze evaluate estimate predict tidy
""".split())
_LEAD_V2 = REQUEST_LEAD | frozenset("please kindly hey hi hello um ok okay so just quick quickly real also now then "
                                    "and yo oi maybe pretty".split())
_REQUEST_PHRASE = re.compile(r"^(?:come\s+up\s+with|think\s+(?:of|up)|turn\s+(?:this|these|that|it|them)\s+into|"
                             r"put\s+together|help\s+(?:me|us|with)|tl;?dr|eli5|i\s+need\s+help|need\s+help|"
                             r"looking\s+for|lay\s+(?:it|this|them)\s+out)\b")
# Things a request asks to be made, beyond v1's `DELIVERABLES`.
V2_DELIVERABLES = DELIVERABLES | frozenset("""
regex playlist rota timetable expression cron warm-up warmup icebreaker synonym synonyms tldr summary script
query names ideas outfit costume theme routine
""".split())
_V2_DELIVERABLE = "(?:" + "|".join(sorted(V2_DELIVERABLES, key=lambda w: (-len(w), w))) + ")"
# A thing to be made and what it is for, as the whole request: "regex for a uk postcode", "recipe
# for banana bread", "some good names for a grey cat".
_NOUN_REQUEST = re.compile(r"^(?:(?:a|an|some|the|good|nice|quick|easy|cheap|healthy|fun|simple|short|funny|catchy|"
                           r"new|few|couple|of|cute|cool|clever|creative|\d+)\s+){0,3}" + _V2_DELIVERABLE
                           + r"\s+(?:for|of|about|on)\b")
# v1's requests put as statements (`_INDIRECT`), with `V2_DELIVERABLES`: "need a chore rota", "i need
# a cron expression".
_INDIRECT_V2 = re.compile(
    r"\b(?:i|we)\s+(?:really\s+)?(?:need|want)\s+(?:a|an|some|the)\s+(?:[\w-]+\s+){0,2}?" + _V2_DELIVERABLE + r"\b|"
    r"^\s*(?:just\s+|so\s+)?(?:looking for|need|want|wanted)\s+(?:[\w-]+\s+){0,2}?" + _V2_DELIVERABLE + r"\b")


def is_request_v2(reading: str) -> bool:
    """Does this piece ask the assistant to do something, as casual writing asks?

    After fillers and polite leads ("can u", "pls", "hey"), it opens with a verb of a request
    (`V2_REQUEST_VERBS`: v1's request verbs and the verbs that make or change text, code or numbers;
    not the verbs of a day -- "start monday" and "call mum" tell), or a request phrase ("come up
    with", "help me", "need help"), or names a thing to be made with what it is for ("regex for a uk
    postcode"); or it is a request put as a statement (v1's `_INDIRECT`: "need a packing list", "i'd
    like a short bio"); or it ends in "please" without being a first-person statement.
    """
    text = reading.strip()
    if not text:
        return False
    head = _after_fillers(text)
    said = words(head)
    at = 0
    while at < len(said) and said[at] in _LEAD_V2:
        at += 1
    if at < len(said):
        verb, after = said[at], (said[at + 1] if at + 1 < len(said) else None)
        if verb in V2_REQUEST_VERBS and after not in _NOUN_NEXT and not _DISCOURSE.match(head):
            return True
    rest = " ".join(said[at:])
    if _REQUEST_PHRASE.match(rest):
        return True
    if _ASK_BACK.match(head) and not asks_back(text):
        # "remind me how compound interest works", "remind me to call the dentist": asked of the
        # assistant, not of the memory.
        return True
    noun = _NOUN_REQUEST.match(rest)
    if noun and not re.search(r"\b(?:is|are|was|were|has|have|had)\b", rest[noun.end():]):
        return True
    if _INDIRECT.search(text) or _INDIRECT_V2.search(text):
        return True
    if _fragment_question(text):
        return True
    return bool(re.search(r"\bplease[\s!.]*$", text)) and not (said and said[0] in _USER_WORDS | {"i'm"})


def _fragment_question(reading: str) -> bool:
    """A question that is a noun phrase with a "?" -- "storage ideas?", "quick lunches i can prep on
    sundays?" -- asks for things to be suggested. One that opens on a possessive or an article
    ("my wife's ring size?", "the dog's vet?") asks about something of the user's instead."""
    if not re.search(r"\?[?!.\s]*$", reading):
        return False
    head = _after_fillers(reading)
    said = words(head)
    if not said:
        return False
    first = said[0]
    # Opening on an interrogative or an auxiliary, a preposition allowed before it ("since when has
    # ...", "in which year did ..."), makes it a question, not a noun phrase.
    return not (_OPENS_QUESTION.match(head) or first in FIRST_PERSON or first in PERSON_PRONOUNS
                or first in _POINTERS
                or first in ("the", "your", "this", "that", "these", "those", "you", "remind", "tell", "show")
                or re.match(r"^[a-z]+'s\b", head))


def asks_for_help_v2(reading: str) -> bool:
    """A question that asks for advice, a how-to or an explanation (v1's `asks_for_help` or
    `_HELP_V2`), unless it asks for something the memory holds (`_STORED_ACCESS`)."""
    if _STORED_ACCESS.search(reading):
        return False
    return asks_for_help(reading) or bool(_HELP_V2.search(reading))


# The kinds of piece v2 tells apart, and the context the pieces before a question set.
PIECE_ASK, PIECE_REQUEST, PIECE_CHAT_QUESTION, PIECE_STATEMENT = "ask", "request", "chat_question", "statement"
CONTEXT_LIFE, CONTEXT_TASK = "life", "task"
# News with its "I" dropped that opens like an imperative: "start monday", "back at work tomorrow".
_DROPPED_NEWS = re.compile(r"^(?:start|starting|begin|finish|leave|fly|move|go|come|travel|arrive|return|back|off)\b"
                           r"[^.?!]{0,30}\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|tomorrow|"
                           r"tonight|today|next\s+\w+|this\s+\w+|on\s+the\s+\d+\w*|in\s+\w+)\b")
# How things go in general ("what questions do they usually ask"), a measure asked for (a word
# problem's question), and the past tense that makes such a question ask back.
_GENERIC = re.compile(r"\b(?:usually|normally|typically|generally|in\s+general|tend\s+to|most\s+people)\b")
_WORD_PROBLEM_QUESTION = re.compile(r"\bhow\s+(?:many|much|long|far|old|often|fast)\b")
_PAST_QUESTION = re.compile(r"\b(?:was|were|did|had|used\s+to)\b|\blast\s+(?:time|week|month|year|night)\b")


def piece_kind_v2(piece: str, earlier: list[str] | None = None, context: str | None = None,
                  many: bool = False) -> str:
    """What one piece is, read casually (`PIECE_*`). ``earlier`` are the pieces before it,
    ``context`` what they set (`piece_kinds_v2`: ``"life"`` after news of the user's life, ``"task"``
    once a request, a statement of the task or a supposition came first, None otherwise), and
    ``many`` whether the message has more than this piece.

    1. **Asking for something of the user's own back** is ask, whatever it looks like
       (`asks_back`).
    2. **A request** is a request (`is_request_v2`; in a message of several pieces v1's
       `is_task_request` too, as v1 reads one), and so is a question asking for advice, a how-to or
       an explanation (`asks_for_help_v2`).
    3. **A question** (`is_question_v2`) cued as a memory question (`_MEMORY_CUE`: "again", "did
       she say") or pointing back at the user's statement before it (`refers_back`) is ask; one about
       the world (`_WORLD`) is the chat route's, and so is one inside a task ("if i leave at 7:45 ...,
       when do i get there"). One naming the user is ask, as decision 18 has it. Of the rest, one
       about how things usually go (`_GENERIC`) and a measure asked in the present ("how many checks
       does Buford write per year?") are the chat route's; any other is ask after news of the user's
       ("we moved book club to thursdays. whose turn is it to host") and the chat route's on its own,
       as decision 18 has it.
    4. An exclamation, and anything else, is a statement.
    """
    reading = casual_text(piece)
    earlier = list(earlier or [])
    if asks_back(reading):
        return PIECE_ASK
    if _EXCLAIM.match(_after_fillers(reading)):
        # "Can you believe it?", "what a week lol": an exclamation, whatever its punctuation.
        return PIECE_STATEMENT
    question = is_question_v2(piece)
    request = is_request_v2(reading) or (many and not question and is_task_request(reading))
    if request and not question and _DROPPED_NEWS.match(_after_fillers(reading)):
        request = False
    if request or (question and asks_for_help_v2(reading)):
        return PIECE_REQUEST
    if not question:
        return PIECE_STATEMENT
    if _MEMORY_CUE.search(reading) or refers_back(piece, earlier):
        return PIECE_ASK
    if _WORLD.search(reading) or context == CONTEXT_TASK:
        return PIECE_CHAT_QUESTION
    if about_the_user(reading):
        return PIECE_ASK
    if _GENERIC.search(reading):
        # "what questions do they usually ask": how things go in general, not what the user told.
        return PIECE_CHAT_QUESTION
    if _WORD_PROBLEM_QUESTION.search(reading) and not _PAST_QUESTION.search(reading):
        # "How many checks does Buford write per year?": a measure asked in the present, after
        # statements naming nobody of the user's, is a word problem's; "how much was the water bill
        # last month" asks back.
        return PIECE_CHAT_QUESTION
    return PIECE_ASK if context == CONTEXT_LIFE else PIECE_CHAT_QUESTION


# Where a run-on is cut: before a question or a request that starts mid-message, which casual writing
# often does with no stop and no capital ("im vegetarian can u suggest a dinner", "my sister moved
# where does she live now"). Never after a word that takes a question as its object ("i know who did
# it", "tell me when my flight is"), and never inside a short opening of fillers.
_EMBEDDERS = frozenset("""
know knew wonder wondering wondered forgot forget remember remind tell told ask asked sure idea see saw show
guess explain understand decide decided figure care mind matter check find found learn learned depends about of
on at in to for from by with is was that exactly just like no me him her them us you and or but because if
i we they he she it my your our their his the a an this
""".split())
_OPENS_QUESTION = re.compile(r"^(?:(?:in|at|on|for|from|to|since|by|with|about|of|during|until|till)\s+)?(?:"
                             + _WH_V2 + r"|" + _AUX_V2 + r")\b")
# A clause has a verb; "My uncle Ignacio's instrument, which one is it?" opens on a noun phrase that
# the question is about, not on news. Read on word tokens, so "i'm" gives "m".
_VERBS = frozenset("""
is are was were am m re ve be been being have has had do does did will would can could should shall may might must
got get gets go goes went gone live lives lived work works love loves hate hates like likes want wants need needs
say says said know knows think thinks feel feels make makes made take takes took come comes came start starts
play plays run runs turn turns turned keep keeps leave leaves left meet met see sees saw buy buys bought sell sells
sold pay pays paid move moves eat eats ate drive drives drove teach teaches speak speaks own owns use uses used
stay stays visit visits call calls text texts send sends sent write writes wrote read reads watch watches learn
learns study studies train trains fly flies flew travel travels cook cooks bake bakes walk walks ride rides rent
rents earn earns save saves spend spends spent owe owes wear wears prefer prefers enjoy enjoys miss misses
rang rung sang swam drank began rode spoke broke chose froze stole woke wore tore threw grew drew fell felt held
kept lent lost meant slept stood taught thought told understood won built brought caught fought hit hurt let put
quit set shut cut became begun gave given found heard lay led
""".split())


_ING_NOUNS = frozenset("""
thing things nothing something anything everything morning mornings evening evenings wedding weddings building
buildings meeting meetings ceiling king ring rings spring string wing sibling siblings darling pudding clothing
earring earrings lightning boxing swimming parking ending
""".split())


_SUBJECTS = frozenset("i we they he she you it".split())


def _has_verb(said: list[str]) -> bool:
    """Does a clause read as word tokens have a verb: one of `_VERBS`, a past or a present
    participle, or a subject pronoun with a word after it ("i teach year 6")?"""
    return any(w in _VERBS or _past(w)
               or (w.endswith("ing") and len(w) > 5 and w not in _ING_NOUNS)
               or (w in _SUBJECTS and i + 1 < len(said)) for i, w in enumerate(said))


_PARTICLES = frozenset("on in off up out down over back away".split())
_PAST_PARTICLED = frozenset("came went got broke turned showed ran fell blew gave logged signed switched cut kicked "
                            "took put set stopped started".split())
# A preamble before the question rather than news: "sorry to bother you again, I know I've asked this
# before -- which day is the recycling?" is one question.
_PREAMBLE = re.compile(r"\b(?:sorry|bother|asked|ask|question|forget|forgetting|forgot|keep\s+track|wondering|"
                       r"curious)\b")
_RUN_ON_ONSET = re.compile(
    r"(?<=[\s,;])(?=(?:(?:wait|btw|also|oh|ok|okay|so|and|but|lol|haha|ugh|hmm|um)\s+)?(?:"
    + _WH_V2 + r"(?:'s|'re|'d)\s"
    r"|" + _WH_V2 + r"(?:\s+(?!" + _PRONOUN_V2 + r"\b)[\w'-]+){0,2}?\s+" + _AUX_V2 + r"\s"
    r"|how\s+(?:many|much|long|old|often|far)\s"
    r"|(?:do|does|did|can|could|should|would|will)\s+(?:i|you|he|she|we|they|my|your|his|her|our|their|the)\s"
    r"|(?:is|are)\s+(?:[\w'-]+\s+){1,3}?(?:ok|okay|safe|bad|good|healthy|fine|normal|worth)(?:\s+(?:to|for)\s|[\s?!.]*$)"
    r"|(?:please|any\s+(?:good\s+)?(?:tips|ideas|advice|suggestions|recommendations)|help\s+me|remind\s+me|"
    r"tell\s+me|show\s+me|need\s+(?:a|an|some|help|ideas|advice)|what\s+should|how\s+do\s+i|should\s+i)\b))")
# After a comma, a request verb can open the next clause bare: "my sister lives in oslo, write her a
# poem".
_COMMA_REQUEST = re.compile(r"(?<=,)\s+(?=(?:" + "|".join(sorted(REQUEST_VERBS | {"help", "suggest", "recommend"}))
                            + r")\b)")
_LOWER_START = re.compile(r"(?<=[.!?])\s+(?=[a-z])")
_NOT_A_STOP = frozenset("e.g i.e etc vs approx mr mrs ms dr st no p.m a.m ft lbs oz min mins hr hrs sec secs "
                        "km kg cm mm ml tbsp tsp jr sr inc ltd co".split())


def _cut_lower_starts(piece: str) -> list[str]:
    """``piece`` cut where a stop is followed by a lower-case word, which the shared splitter
    leaves whole ("booked the mot. whats the address again"), except after an abbreviation."""
    out, start = [], 0
    for m in _LOWER_START.finditer(piece):
        head = piece[start:m.start()].rstrip()
        token = head.split()[-1].lower().rstrip(".!?") if head.split() else ""
        if token in _NOT_A_STOP or re.fullmatch(r"(?:[a-z]\.)+[a-z]?", token or "-"):
            continue
        out.append(head)
        start = m.end()
    out.append(piece[start:].strip())
    return [p for p in out if p]


def _casual_offsets(text: str) -> tuple[str, list[int]]:
    """`casual_text` and, for each of its characters, the position in ``text`` it was read from, so
    a cut found in the reading can be made in the text as typed."""
    plain = _plain(text)
    out: list[str] = []
    at: list[int] = []
    last = 0
    for m in _CASUAL_WORD.finditer(plain):
        out.append(plain[last:m.start()])
        at.extend(range(last, m.start()))
        spelled = CASUAL_SPELLINGS[m.group(1)]
        out.append(spelled)
        at.extend([m.start()] * len(spelled))
        last = m.end()
    out.append(plain[last:])
    at.extend(range(last, len(plain)))
    at.append(len(plain))
    return "".join(out), at


def _cut_run_on(piece: str) -> list[str]:
    """``piece`` cut once before a question or request that starts after a statement in it
    (`_RUN_ON_ONSET`, `_COMMA_REQUEST`), when what comes before is a clause of its own: at least two
    words, not only fillers, not ending on a word that takes the question as its object, and not
    itself a question or a request."""
    reading, at = _casual_offsets(piece)
    opening = _after_fillers(reading)
    if _OPENS_QUESTION.match(opening) or asks_back(reading):
        # The piece opens as a question ("in which year did ...") or asks for something back: what
        # follows is its own.
        return [piece]
    for m in sorted(list(_RUN_ON_ONSET.finditer(reading)) + list(_COMMA_REQUEST.finditer(reading)),
                    key=lambda m: m.start()):
        left_reading = reading[:m.start()].rstrip(" ,;-–—")
        said = words(left_reading)
        # "the light just came on what does that mean": "on" ends a phrasal verb there, not a
        # preposition whose object is the question.
        particle = (len(said) > 2 and said[-1] in _PARTICLES
                    and (said[-2] in _PAST_PARTICLED or _past(said[-2])))
        if len(said) < 2 or all(w in CASUAL_FILLERS for w in said) or (said[-1] in _EMBEDDERS and not particle):
            continue
        if (not _after_fillers(left_reading) or not _has_verb(said) or _PREAMBLE.search(left_reading)
                or is_question_v2(left_reading) or is_request_v2(left_reading)):
            continue
        cut = at[m.end()]
        left, right = piece[:at[m.start()]].rstrip(" ,;-–—"), piece[cut:].strip()
        if not right or all(w in _LEAD_V2 | {"thanks", "thank", "you", "x", "xx"} for w in words(casual_text(right))):
            # "..., total pls": a closing politeness belongs to the sentence it closes.
            continue
        if left:
            return [left, right]
    return [piece]


def casual_pieces(pieces: list[str]) -> list[str]:
    """The shared splitter's pieces (`split_sentences`), cut again where casual writing runs one
    sentence into the next: at a stop before a lower-case word, and once before a question or a
    request that starts after a statement (`_cut_run_on`). A piece written with a capital after
    every stop and its question on its own is left as it was."""
    out: list[str] = []
    for piece in pieces:
        for part in _cut_lower_starts(piece):
            out.extend(_cut_run_on(part))
    return out


# Options written casually: "A pacific" on its own line, "a toronto b ottawa c vancouver" along one,
# "a. salt b. water c. sugar", and the instructions that come with a choice.
_CASUAL_OPTION_LINE = re.compile(r"^\s*([A-Da-d])\s*(?:[-–—=:]\s*|\s+)\S")
_CASUAL_INLINE_DOT = re.compile(r"(?:^|\s)([a-d])[.:]\s+\S")
_MC_PHRASE_V2 = re.compile(r"\b(?:fill\s+in\s+the\s+blank|just\s+the\s+(?:letter|number)|letter\s+only|"
                           r"answer\s+(?:with|w|w/)\s+(?:the|a|just\s+the)?\s*(?:letter|number)|"
                           r"(?:pick|choose)\s+(?:one|the\s+right\s+(?:one|answer))|which\s+of\s+(?:these|the\s+following))\b")


def _in_order(said: list[str], letters: tuple[str, ...]) -> bool:
    """Do ``letters`` stand as words in ``said`` in this order, each with a word after it?"""
    at = 0
    for letter in letters:
        if letter not in said[at:]:
            return False
        at = said.index(letter, at) + 1
        if at >= len(said):
            return False
    return True


def _casual_options(text: str, lines: list[str]) -> bool:
    """Options as casual writing gives them: lines opening "A ..." and "B ..." with no bracket or
    stop, single letters a, b, c along one line ("a toronto b ottawa c vancouver" -- a bare "b" and
    "c" are not words of prose), three lower-case "a." "b." "c.", or the instruction of a choice
    ("just the letter", "fill in the blank")."""
    letters = {m.group(1).lower() for ln in lines for m in [_CASUAL_OPTION_LINE.match(ln)] if m}
    if len(lines) > 1 and {"a", "b"} <= letters:
        return True
    plain = _plain(text)
    if _in_order(re.findall(r"[a-z0-9']+", plain), ("a", "b", "c")):
        return True
    if len({m.group(1) for m in _CASUAL_INLINE_DOT.finditer(plain)}) >= 3:
        return True
    return bool(_MC_PHRASE_V2.search(plain))


def _options_v2(text: str, lines: list[str]) -> bool:
    """Options as v1 reads them (`_has_options`) or as casual writing gives them (`_casual_options`),
    except a bulleted list of the user's own news ("Some things about me:" over "- I'm vegetarian",
    "- I live in Ghent"), which offers no choice."""
    if _casual_options(text, lines):
        return True
    if not _has_options(text, lines):
        return False
    marked = [ln for ln in lines if option_line(ln)]
    if _has_options(text, []) or not marked or not all(_BULLET.match(ln) for ln in marked):
        return True
    return not all(_user_news(_BULLET.sub("", ln)) for ln in marked)


_BULLET = re.compile(r"^\s*[-*•+]\s+")


def _user_news(piece: str) -> bool:
    """A statement with the user in it (named, or a dropped "I") that v1 would tell inside a task."""
    reading = casual_text(piece)
    return (_first_person(reading) or _implied_first_person(piece)) and tellable_v2(piece)


# Code written into a sentence: an error class, a query, a Dockerfile or shell line, a file name.
_CODE_V2 = re.compile(
    r"\b[A-Z][a-zA-Z]*(?:Error|Exception)\b|\bSELECT\b[^\n]*\bFROM\b|\b(?:INSERT\s+INTO|UPDATE\s+\w+\s+SET|DELETE\s+FROM)\b"
    r"|\b(?:FROM|CMD|RUN|COPY|ENTRYPOINT|WORKDIR)\s+[\w./:-]+|\b[\w-]+\.(?:py|js|ts|tsx|jsx|java|cpp|rb|go|rs|php|html|"
    r"css|json|ya?ml|sh|sql|ipynb)\b"
    # A command with its subcommand: "brew", "curl" and "yarn" alone are as often coffee, hair and wool.
    r"|\b(?:pip3?\s+(?:install|uninstall|freeze)|npm\s+(?:install|run|i|start|test|init)|git\s+(?:clone|commit|push|"
    r"pull|rebase|merge|checkout|branch|status|log|diff|reset|stash|add|init|fetch|revert|cherry-pick)|sudo\s+\w+|"
    r"docker\s+(?:run|build|compose|ps|exec|pull|push|images)|kubectl\s+\w+|apt-get\s+\w+|chmod\s+[+\d]|"
    r"ssh\s+\w+@|conda\s+(?:install|create|activate)|cargo\s+(?:build|run|add))\b")


# Code on one line of prose: an assignment or comparison between identifiers ("if x = 5:", "n += 1").
# v1's `code_line` is read on lines of several only, as v1 reads it: its keywords have no word
# boundary ("finally fixed my bike", "define").
_CODE_LINE_V2 = re.compile(r"\b[a-z_][a-z0-9_]*\s*(?:==|!=|\+=|-=|\*=)\s*\S|\bif\s+\w+\s*=\s*[\w'\"]+\s*:"
                           r"|\{[^{}\n]*[:;=][^{}\n]*\}")


def _casual_code(text: str, lines: list[str]) -> bool:
    """Code written into prose (`_CODE_V2`, `_CODE_LINE_V2`), beside v1's `_has_code`."""
    return bool(_CODE_V2.search(str(text)) or _CODE_LINE_V2.search(str(text)))


# A word problem whose question is an imperative after its statements ("If a gallon jar costs $5,
# calculate the total ..."), a measure asked anywhere ("... how much each"), or arithmetic in words.
_MATHS_CLAUSE = re.compile(
    r"(?:^|[,;:.]\s*|\bthen\s+|\band\s+|\bso\s+|\bnow\s+)(?:please\s+)?(?:find|calculate|compute|determine|solve|"
    r"work\s+out|figure\s+out|evaluate|estimate|convert|round|add\s+up|multiply|divide|subtract)\s+"
    r"(?:out\s+)?(?:how|what|the|his|her|their|its|my|your|our|a|an|each|both|[$£€]?\d)")
_MATHS_QUESTION_V2 = re.compile(
    r"\bhow\s+(?:many|much|long|far|old|fast|tall|high|big|heavy|often|deep|wide|large|quickly|soon)\b"
    r"|\bwhat\s+(?:is|was|will\s+be|would\s+be|are|were)\b[^?]{0,40}\b(?:total|sum|difference|product|quotient|"
    r"average|mean|median|cost|price|area|perimeter|volume|percent|percentage|ratio|value|speed|rate|profit|amount|"
    r"remainder|result|probability|chance|pace|increase|decrease|change|bill|tip|distance|capacity|number|weight|"
    r"height|length|width|depth|age|score|balance|income|salary|earnings|revenue|savings|budget|discount|fare)\b"
    r"|\bwhat\s+number\s+of\b|\bon\s+average\b|\bper\s+(?:day|week|month|year|hour|minute|person|head|item)\b"
    r"|\b(?:the\s+)?total[\s,]*(?:please|pls|plz)?[\s?!.]*$|\badd\s+(?:it|them|these|those)\s+up\b"
    r"|\bwhat\s+(?:percent|percentage|fraction|proportion)\b|\bwhat\s+(?:is|was)\s+[$£€]?\d"
    r"|\bwhat\s+time\s+(?:will|would|do|does|did|should|shall)\b|\bwhen\s+(?:does|will|did)\s+the\s+\d+(?:st|nd|rd|th)\b"
    r"|\bwhen\s+(?:do|will|would|does|should|shall)\s+\w+\s+(?:get|arrive|land|reach|finish)\b"
    r"|\bto\s+average\b|\baverage\s+(?:of|speed|score|cost|price|time)\b"
    r"|\bsplit\s+(?:an?\s+|the\s+)?(?:[$£€]?\d|bill|cost|check|total|tab)")
_WORD_ARITHMETIC = re.compile(r"\d\s*(?:times|x|plus|minus|divided\s+by|multiplied\s+by)\s*[$£€]?\d"
                              r"|\d\s*(?:%|percent)\s+of\s+[$£€]?\d")
# One quantity is enough when the question converts it ("8000 steps a day, how many is that in a
# week") or applies a percentage ("950 a month, going up 3%, what's the new rent").
_MATHS_ONE = re.compile(r"\bhow\s+(?:many|much|long)\b[^?]{0,40}\bin\s+(?:a|an|one)\s+(?:day|week|month|year|hour|"
                        r"minute|second|fortnight|decade)\b|\d\s*(?:%|percent\b)[^?]*\b(?:what\s+(?:is|will|would|was)|"
                        r"how\s+much|how\s+many)\b"
                        r"|\b(?:what\s+is|how\s+much\s+is)\s+that\s+(?:a|an|per|in\s+a|each)\s+(?:year|month|week|day|hour)\b"
                        r"|\bwhat\s+time\s+(?:will|would)\s+(?:it|the|they|he|she|we|i|you)\b")


def is_maths_v2(text: str, pieces: list[str] | None = None) -> bool:
    """A word problem as v1 reads one (`is_maths`), or as casual writing and GSM8K put one: an
    operation to perform opening any clause, not only a sentence, with a quantity in the message
    (`_MATHS_CLAUSE`); a quantity converted or a percentage applied (`_MATHS_ONE`); or two quantities
    and a measure asked for anywhere, question mark or not (`_MATHS_QUESTION_V2`, `_WORD_ARITHMETIC`)."""
    if is_maths(text, pieces):
        return True
    reading = casual_text(text).replace("what's", "what is")
    n = count_numbers(reading)
    if n >= 1 and (_MATHS_CLAUSE.search(reading) or _MATHS_ONE.search(reading)):
        return True
    return n >= 2 and bool(_MATHS_QUESTION_V2.search(reading) or _WORD_ARITHMETIC.search(reading))


# A subject dropped in casual writing: "just moved to leeds", "got a new road bike last week".
_IMPLIED_I = frozenset("""
got went sold bought quit started finished moved booked paid changed switched accepted passed failed lost found
made took had ran left joined adopted signed married broke hurt cut ate saw met visited fixed cancelled ordered
sent received applied graduated retired turned became spent saved won learned learnt tried
""".split())
_IMPLIED_LEAD = frozenset("just finally so ok okay also and but lol omg ugh yay well recently".split())


def _implied_first_person(piece: str) -> bool:
    said = words(casual_text(piece))
    at = 0
    while at < len(said) and said[at] in _IMPLIED_LEAD:
        at += 1
    return at < len(said) and (said[at] in _IMPLIED_I or _past(said[at]))


# "I have a spreadsheet of my monthly expenses": what the task works on, not the user's life.
_HAVE_ARTEFACT = re.compile(r"\b(?:i|we)(?:'ve| have|'ve got| have got| got)\s+(?:an?\s+|some\s+|this\s+|the\s+|my\s+|"
                            r"our\s+)?(?:[\w-]+\s+){0,2}?(?:" + "|".join(sorted(ARTEFACTS)) + r"|folder|dataset|csv|"
                            r"photos|files|data|log|logs)\b")


# A supposition is no news: "if i walk 8000 steps a day", "say i save 40 a week".
_SUPPOSE = re.compile(r"^(?:if|suppose|supposing|say|assuming|assume|imagine|let's\s+say|what\s+if)\b")


def tellable_v2(piece: str) -> bool:
    """Inside a message routed whole, is this statement offered to the write gate? v1's test
    (`tellable_in_task`) on its casual reading, with a dropped "I" read back in ("just moved to
    leeds" is the user's news), and not what the task works on ("I have a spreadsheet of ...") or a
    supposition ("if i walk 8000 steps a day")."""
    reading = casual_text(piece)
    if _SUPPOSE.match(_after_fillers(reading)):
        return False
    if not _first_person(reading) and _implied_first_person(piece):
        reading = "i " + reading
    return tellable_in_task(reading, TELL) and not _HAVE_ARTEFACT.search(reading)


# Pleasantries a casual message wraps itself in, on their own: "hope ur well.", "sorry to bother you
# again", "quick question", "cool thx".
_PLEASANTRY = re.compile(
    r"^(?:hope\s+(?:you|you're|your|all|everything|this)\b|sorry\b|apologies\b|quick\s+(?:question|q|one)\b|"
    r"random\s+(?:question|q)\b|(?:it's\s+)?me\s+again\b|no\s+rush\b|thanks?\s+(?:in\s+advance|so\s+much|a\s+lot)\b|"
    r"much\s+appreciated\b|one\s+more\s+(?:thing|question)\b|good\s+(?:morning|afternoon|evening|night)\b)")
_SMALL_TALK = frozenset("cool nice great awesome perfect sweet brilliant lovely ta thx ty np yep yes yeah yup no nope "
                        "sure fine night gn wow omg aw aww ah oh".split())


def _greeting(piece: str) -> bool:
    """Decision 18's greeting (`route`, rule 3), read casually: it opens with a word of `GREETINGS`
    and names nobody in the first person. An exclamation or a pleasantry that names nobody ("how
    annoying haha", "can you believe it?", "hope ur well", "cool thx") is conversation by the same
    rule: it holds no news to keep."""
    reading = casual_text(piece)
    said = words(reading)
    if not said or any(w in FIRST_PERSON for w in said):
        return False
    head = _after_fillers(reading)
    return (said[0] in GREETINGS or bool(_EXCLAIM.match(head)) or bool(_PLEASANTRY.match(reading))
            or (said[0] in _SMALL_TALK and len(said) <= 4))


# A statement that sets up a task rather than telling news: what the user needs made, what they are
# making, what the thing is for. "need to renew my passport" is a plan of the user's life, not this.
_TASK_SETUP = re.compile(
    r"\b(?:i|we)(?:'m| am|'re| are)\s+(?:\w+ly\s+|also\s+|just\s+|still\s+|now\s+)?(?:writing|preparing|drafting|"
    r"making|building|creating|designing|putting\s+together|organi[sz]ing|planning|working\s+on|trying\s+to|"
    r"looking\s+for|giving\s+a|redoing|updating|editing|revising|translating)\b"
    r"|\b(?:i|we)\s+(?:really\s+)?(?:need|want|wanna)\s+(?:a|an|some|the|you|your|help|ideas|advice)\b"
    r"|\b(?:i|we)(?:'d| would)\s+(?:really\s+)?(?:like|love)\s+(?:a|an|some|you|to\s+(?:know|see|get|have))\b"
    r"|^(?:this|it)(?:'s| is)\s+for\b|^the\s+(?:" + "|".join(sorted(ARTEFACTS)) + r")\s+(?:is|are|should|must|needs?|has)\b")


def _life_statement(piece: str, word_problem: bool = False) -> bool | None:
    """Is this statement news of the user's life (True), the set-up of a task (False: a supposition,
    or `_TASK_SETUP`), or neither (None: a greeting, or a statement naming nobody that carries a
    quantity, as a word problem's do)? Naming the user, or with a dropped "I", it is news; naming
    nobody, it is news ("landlord finally fixed the boiler") unless it carries a quantity or the
    message is a ``word_problem`` (`piece_kinds_v2`)."""
    if _greeting(piece):
        return None
    reading = casual_text(piece)
    if _SUPPOSE.match(_after_fillers(reading)) or _TASK_SETUP.search(_after_fillers(reading)):
        return False
    if _first_person(reading) or _implied_first_person(piece):
        return True
    return True if count_numbers(reading) == 0 and not word_problem else None


def piece_kinds_v2(pieces: list[str]) -> list[str]:
    """`piece_kind_v2` of each piece in order, each read after the ones before it. A question after
    news of the user's life is read as about it, unless the message has set a task first (a request,
    or a statement of what the task is), and a greeting ("Hi!") is neither."""
    kinds: list[str] = []
    life = task = False
    # A word problem: two quantities or more, and nobody of the user's in it -- no first person, no
    # dropped "I", no relation. Its statements naming nobody are not the user's news.
    readings = [casual_text(p) for p in pieces]
    word_problem = count_numbers(" ".join(readings)) >= 2 and not any(
        _first_person(r) or _implied_first_person(p) or set(words(r)) & RELATIONS for p, r in zip(pieces, readings))
    for i, piece in enumerate(pieces):
        context = CONTEXT_TASK if task else CONTEXT_LIFE if life else None
        kind = piece_kind_v2(piece, pieces[:i], context, many=len(pieces) > 1)
        if kind == PIECE_REQUEST:
            task = True
        elif kind == PIECE_STATEMENT:
            news = _life_statement(piece, word_problem)
            life = life or news is True
            task = task or news is False
        kinds.append(kind)
    return kinds


def _hands_over_v2(lines: list[str]) -> bool:
    """v1's `_hands_over`, except that a line ending in a colon over news and questions about the user
    ("Update:" over a statement and "which hospital did he say") hands nothing over."""
    if len(lines) < 2:
        return False
    for i, line in enumerate(lines):
        if _LABEL.match(line) or _PRESENT.match(_plain(line)):
            return True
        if line.rstrip().endswith(":"):
            # A bulleted line of the user's own news is news ("- I live in Ghent"); any other bullet,
            # option or code line is material.
            rest = casual_pieces([p for ln in lines[i + 1:] for p in split_sentences(
                _BULLET.sub("", ln) if _BULLET.match(ln) and _user_news(_BULLET.sub("", ln)) else ln)])
            if not rest:
                return True
            if not all(k in (PIECE_STATEMENT, PIECE_ASK) for k in piece_kinds_v2(rest)) or any(
                    code_line(p) or option_line(p) for p in rest):
                return True
    return False


def whole_turn_plan_v2(text: str, pieces: list[str] | None = None, wheres: list[str] | None = None) -> dict:
    """Row A41 v2: `whole_turn_plan` for casual writing.

    ``pieces`` are `casual_pieces` of `split_sentences` and ``wheres`` the route each would take on
    its own (`route`, or `Mind`'s own, rows A33 and A40 included). Returns v1's keys and three more:
    ``rule`` ("v2"), ``pieces`` (what was routed) and ``routes`` (each piece's route when the
    message is not whole, None when it is).

    * **Whole**, as v1, when shaped like a task at any length -- options, code, a word problem
      (each read casually too: `_casual_options`, `_casual_code`, `is_maths_v2`) -- or handing over
      what follows (`_hands_over_v2`); or when any piece, a single one included, is a request or a
      question for the chat route (`piece_kind_v2`). A single piece that decision 18 already sends to
      the chat route is left on it, not marked whole: the same route either way.
    * ``tell``: in a whole message that hands over nothing, the statements still offered to the
      write gate (`tellable_v2`).
    * Otherwise each piece takes its route: a question ask, a statement tell, a greeting chat. A
      piece decision 18 routes the same way keeps ``wheres``' route, so rows A33 and A40 still apply.
    """
    text = str(text)
    pieces = casual_pieces(split_sentences(text)) if pieces is None else list(pieces)
    wheres = [route(p) for p in pieces] if wheres is None else list(wheres)
    lines = message_lines(text)
    why = []
    if _options_v2(text, lines):
        why.append(WHOLE_OPTIONS)
    if _has_code(text, lines) or _casual_code(text, lines):
        why.append(WHOLE_CODE)
    if is_maths_v2(text, pieces):
        why.append(WHOLE_MATHS)
    if _hands_over_v2(lines):
        why.append(WHOLE_LINES)
    kinds = piece_kinds_v2(pieces)
    requests = [i for i, k in enumerate(kinds) if k == PIECE_REQUEST]
    if requests:
        why.append(WHOLE_REQUEST)
    if PIECE_CHAT_QUESTION in kinds:
        why.append(WHOLE_CHAT_QUESTION)
    base = {"rule": WHOLE_TURN_V2, "pieces": pieces}
    single_chat = (len(pieces) == 1 and wheres[0] == CHAT and not set(why) & set(WHOLE_SHAPES + (WHOLE_LINES,)))
    if why and not single_chat:
        if set(why) & set(WHOLE_SHAPES) or _material(lines, pieces, requests):
            return {"whole": True, "why": why, "tell": [], "ask": [], **base, "routes": None}
        tell = [i for i, (p, k) in enumerate(zip(pieces, kinds)) if k == PIECE_STATEMENT and tellable_v2(p)]
        return {"whole": True, "why": why, "tell": tell, "ask": [], **base, "routes": None}
    routes = []
    for piece, kind, where in zip(pieces, kinds, wheres):
        if kind == PIECE_ASK:
            want = ASK
        elif kind == PIECE_STATEMENT:
            want = CHAT if _greeting(piece) else TELL
        else:
            want = CHAT
        routes.append(where if want == route(piece) else want)
    ask = [i for i, (r, w) in enumerate(zip(routes, wheres)) if r == ASK and w != ASK]
    return {"whole": False, "why": [], "tell": [], "ask": ask, **base, "routes": routes}


# Where row A41 v2's section of this module starts and ends, each at the start of a line.
_V2_SECTION = ("\n# ----- row A41 v2: casual writing", "\ndef _whole_turn_parts_v2(")


def _whole_turn_parts_v2() -> dict:
    """What v2 adds to v1's fingerprint: the source of its whole section of this module (every
    list, expression and function, comments included), and the value each name the section
    defines holds now, so a list changed at run time moves the fingerprint as well. Taken whole
    rather than listed by hand, so no name can be left out of it (`_section_parts`)."""
    return _section_parts(_V2_SECTION)


def _section_parts(markers: tuple[str, str]) -> dict:
    """The source of one rule's section of this module, between its two ``markers``, and the value
    each name the section assigns holds now."""
    import inspect
    import sys

    source = inspect.getsource(sys.modules[__name__])
    section = source[source.index(markers[0]):source.index(markers[1])]
    names = sorted({name.strip() for match in re.finditer(r"^([A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)*)\s*=", section,
                                                          re.M) for name in match.group(1).split(",")})
    values = {}
    for name in names:
        value = globals()[name]
        if name == "WHOLE_TURN_RULES":
            # The selector's list, which v2's section first assigned: a rule added after v2 joins it
            # (`WHOLE_TURN_V3`) and changes nothing v2 reads, so v2's fingerprint reads it up to v2.
            value = value[:value.index(WHOLE_TURN_V2) + 1]
        if isinstance(value, re.Pattern):
            values[name] = value.pattern
        elif isinstance(value, (set, frozenset)):
            values[name] = sorted(value)
        elif isinstance(value, dict):
            values[name] = sorted(value.items())
        else:
            values[name] = value
    return {"section": section, "values": values}


# ----- the rules a ``whole_turn`` setting names ---------------------------------------------------
# v2's section above still holds the tuple and the selector as they were when v2 was measured, since
# v2's fingerprint is taken over that text. Both are rebound here, outside every rule's section, so a
# rule added later moves no earlier rule's fingerprint (`_section_parts` reads the tuple up to v2).
# Row A41 v1.1 (`whole_turn_plan_v11`) joins them, row A41 v1.2 (`whole_turn_plan_v12`) next, and row A41 v1.3
# (`whole_turn_plan_v13`, A62) last. Each is rebound here so a rule added later moves no earlier rule's fingerprint.
WHOLE_TURN_V3 = "v3"
WHOLE_TURN_V11 = "v1.1"
WHOLE_TURN_V12 = "v1.2"
WHOLE_TURN_V13 = "v1.3"
WHOLE_TURN_V14 = "v1.4"
WHOLE_TURN_RULES = (WHOLE_TURN_V1, WHOLE_TURN_V2, WHOLE_TURN_V3, WHOLE_TURN_V11, WHOLE_TURN_V12, WHOLE_TURN_V13,
                    WHOLE_TURN_V14)
# Row A41 L1 (`whole_turn_plan_l1`) is a learned route: it reads a head file, so it has no plan of the text alone
# and no `whole_turn_fingerprint` (`whole_turn_l1_fingerprint` takes the head). It is a setting of its own beside
# the word rules, which every evaluation that lists `WHOLE_TURN_RULES` can run without one.
WHOLE_TURN_L1 = "L1"
WHOLE_TURN_LEARNED = (WHOLE_TURN_L1,)


def whole_turn_rule(setting) -> str | None:  # noqa: F811 -- rebound with the rules, as said above
    """The rule a ``whole_turn`` setting names: None for off (False or None), ``"v1"`` for True or
    "v1" (every run before v2 passed True), and any other rule of `WHOLE_TURN_RULES` or
    `WHOLE_TURN_LEARNED` by its name."""
    if setting is None or setting is False:
        return None
    if setting is True:
        return WHOLE_TURN_V1
    if isinstance(setting, str) and (setting in WHOLE_TURN_RULES or setting in WHOLE_TURN_LEARNED):
        return setting
    raise ValueError(f"whole_turn is False, True or one of "
                     f"{', '.join(map(repr, WHOLE_TURN_RULES + WHOLE_TURN_LEARNED))}, got {setting!r}")


# ----- row A41 v3: v2's casual reading without its A1-A3 regressions (pre-registered 2026-10-01) ----
# v2 read casual writing well and, on A1-A3's test templates, routed the user's own questions and facts
# away from the memory (`docs/plan/endgame.md`, "A41 v2 measured"): "Out of curiosity, ...?" was read as
# a request, "What language is ..." as a question about the world, "Which date should I mark for ..." as
# a request for advice, "One more thing: <fact>" as a pleasantry, and "... place, what is it?" was cut
# into a fragment told and an empty question. v3 is v2 with those five readings fixed as classes, chosen
# with ``Mind(whole_turn="v3")``. Like v2 it calls the rules before it and edits neither, so v1 and v2
# are what they were (`whole_turn_fingerprint`).
#
# 1. A discourse opener is not the message (`without_opener`): a piece is read without it, so a question
#    about the user after "Out of curiosity," stays one and a fact after "One more thing:" stays a fact.
#    A question with a question of its own after its lead ("Anna, where ...?") is not a noun phrase
#    asking for suggestions (`is_request_v3`).
# 2. A world cue that a told fact answers as well -- a language, what happened, how far -- does not take
#    a question about the user's own people or things ("what language is my neighbour learning"); a cue
#    only a place has (the weather, a currency, the sights) still does (`_WORLD_PLACE`).
# 3. A question for an attribute of someone's thing, put as what the user should do ("which date should
#    I mark for my sister's wedding"), asks for what was told, not for advice (`_TOLD_PLAN`).
# 4. A pleasantry or an exclamation in front of news is not a greeting (`_greeting_v3`); decision 18's
#    own greeting rule, a first word of `GREETINGS`, is kept as v1 and v2 keep it.
# 5. A tail question that only points back ("..., what is it?") is not cut off the phrase it points at,
#    and neither is a phrase whose only "verb" is a name ("Ahmed's", "Sterling") (`casual_pieces_v3`).
#
# Written on dev only -- v1's and v2's held-out sets (both spent), the builders' dev files and the A1-A3
# dev episodes -- and frozen before its one run on a fresh held-out set (`scripts/eval_routing.py --rule
# v3`).

# A lead before a comma, a colon, a semicolon, an ellipsis or a spaced dash, as typed.
_LEAD_V3 = re.compile(r"^\s*([^,:;.!?…–—]{1,48}?)\s*(?:[,:;…]|\.{2,}|\s[-–—]+(?=\s))\s*(?=\S)")
# Leads with a verb or a person in them that still say nothing of their own.
_DISCOURSE_V3 = re.compile(
    r"(?:(?:just|i\s+was|i'm|i\s+am|i)\s+)?(?:wondering|curious)|(?:before|in\s+case)\s+i\s+forget"
    r"|while\s+i\s+(?:remember|think\s+of\s+it)|while\s+(?:i'm|i\s+am|we're|we\s+are)\s+at\s+it"
    r"|(?:just\s+)?so\s+(?:you\s+know|you're\s+aware)|for\s+what\s+it's\s+worth"
    r"|in\s+case\s+(?:it\s+(?:matters|helps|comes\s+up)|you\s+(?:need\s+it|were\s+wondering|ask))"
    r"|if\s+(?:you're|you\s+are)\s+(?:curious|wondering|interested)"
    r"|not\s+sure\s+(?:if|whether)\s+i\s+(?:ever\s+)?(?:mentioned|told\s+you|said)(?:\s+(?:this|that|it))?(?:\s+before)?"
    r"|(?:i\s+)?(?:forgot|meant|wanted)\s+to\s+(?:mention|say|tell\s+you|add|ask)(?:\s+(?:this|that))?"
    r"|(?:as|like)\s+i\s+(?:said|mentioned)(?:\s+before)?|come\s+to\s+think\s+of\s+it"
    r"|now\s+that\s+i\s+think\s+(?:of|about)\s+it|(?:speaking|talking)\s+of\s+which|believe\s+it\s+or\s+not"
    r"|(?:guess|you\s+know)\s+what|thank\s+you(?:\s+so\s+much)?|not\s+to\s+be\s+nosy"
    r"|sorry\s+to\s+(?:bother|ask|trouble)(?:\s+you)?(?:\s+again)?|hope\s+(?:you're|you\s+are)\s+(?:well|good|ok|okay)")
# The same openers with no stop after them: "one more thing Lars moved", "out of curiosity where ...".
_OPENER_PHRASE = re.compile(
    r"^\s*(?:one\s+(?:more|last)\s+(?:thing|question)|another\s+(?:thing|question)|(?:quick|random)\s+(?:question|q)"
    r"|out\s+of\s+(?:curiosity|interest)|just\s+(?:wondering|curious)|for\s+the\s+record|by\s+the\s+way"
    r"|oh\s+and|and\s+also)\s+(?=\S)", re.I)
# What a tail question that only points back is made of: "what is it", "which one was that", "what's
# it called".
_POINT_WORDS = frozenset("""
what when where which who whose how is was are were s re be it that this they them he she him her those these one
ones again exactly now then today called named ok okay so and but um uh wait hmm please
""".split())
_POINTERS_V3 = frozenset("it that this they them he she him her those these".split())


def _points_back(tail: str) -> bool:
    """Is ``tail`` a question with nothing of its own but a pronoun pointing back ("what is it?",
    "when is that again")? It asks about the phrase before it, so it is never read without it."""
    said = words(casual_text(tail))
    return bool(said) and set(said) <= _POINT_WORDS and bool(set(said) & INTERROGATIVES) \
        and bool(set(said) & _POINTERS_V3)


def _opener(lead: str) -> bool:
    """Is ``lead`` (as typed) a discourse opener: at most five words naming nothing and saying nothing
    -- no verb (`_has_verb`) and no verb of a request or a task ("proofread pls:" is the message), nobody
    in the first person, no question of its own, no name past its first word unless it follows a
    greeting -- or a discourse clause (`_DISCOURSE_V3`) or an exclamation (`_EXCLAIM`)?"""
    reading = casual_text(lead).strip()
    said = words(reading)
    if not said:
        return False
    if _DISCOURSE_V3.fullmatch(reading) or _EXCLAIM.match(reading):
        return True
    if len(said) > 5 or any(w in FIRST_PERSON for w in said) or _has_verb(said):
        return False
    if any(w in V2_REQUEST_VERBS or w in TASK_VERBS or w in TEXT_VERBS or w in _LEAD_IN_NOT for w in said):
        return False
    if _WH_ONSET.match(reading) or _AUX_ONSET.match(reading) or _OPEN_ONSET.match(reading):
        return False
    names = [t[:1].isupper() for t in str(lead).split()[1:]]
    # A greeting and a name ("Hey Anna") is said to someone, and says nothing either.
    return not any(names) or (said[0] in GREETINGS and all(names))


def without_opener(piece: str) -> str:
    """``piece`` as typed without the discourse openers in front of it (`_opener` before a stop,
    `_OPENER_PHRASE` without one): "Out of curiosity, where does my nephew work?" is read as "where
    does my nephew work?" and "One more thing: Lars moved to Bergen." as "Lars moved to Bergen.". An
    opener is never taken when what is left is under two words or only points back at it ("..., what
    is it?")."""
    text = str(piece).strip()
    for _ in range(3):
        m = _LEAD_V3.match(text)
        if not (m and _opener(m.group(1))):
            m = _OPENER_PHRASE.match(text)
        if not m:
            break
        rest = text[m.end():].strip()
        if len(words(rest)) < 2 or _points_back(rest):
            break
        text = rest
    return text


# A question about the user in a frame that asks whether the assistant knows ("any idea where my nephew
# works", "would you happen to know when my landlord's birthday is", "do you know if my aunt moved"): the
# frame, like an opener, does not change what the question is. A how-to ("any idea how to ..."), a why, a
# recommendation ("do you know a good ...") and a question for advice ("... what I should get my mum")
# are not this (`_ADVICE_MODAL`).
_KNOWS_V3 = re.compile(
    r"^(?:(?:do|did|would|could|can|will)\s+you\s+(?:still\s+|happen\s+to\s+|by\s+any\s+chance\s+)?(?:know|remember|"
    r"recall)|any\s+idea)\s+(?:(?:in|at|on|for|from|to|since|by|with|about|of|during)\s+)?"
    r"(?:if|whether|what|where|when|who|whom|whose|which|how\s+(?:many|much|old|long|far|often))\b")
_ADVICE_MODAL = re.compile(r"\b(?:i|we)\s+(?:should|could|can|might|ought)\b|\b(?:should|could|can|might)\s+(?:i|we)\b")
# A question of its own after a lead: "Anna, where does my sister live?", "not to pry, but what's ...".
_CLAUSE_AFTER_LEAD = re.compile(r"(?:[,:;…–—]|\s-)\s*(?:(?:and|but|so|then|ok|okay|um|well)\s+)*(?:"
                                + _WH_V2 + r"|" + _AUX_V2 + r")\b")


def is_request_v3(reading: str) -> bool:
    """`is_request_v2`, except that a question with a question of its own after its lead is not a
    noun phrase asking for suggestions (v2's `_fragment_question`, which takes "storage ideas?"):
    "Anna, where does my sister live?" asks where she lives."""
    if not is_request_v2(reading):
        return False
    if not (_fragment_question(reading) and _CLAUSE_AFTER_LEAD.search(reading)):
        return True
    # Whether any other rule of v2's reads it as a request: the noun-phrase rule alone needs the "?".
    return is_request_v2(re.sub(r"[?!.\s]+$", "", reading))


# The world cues (`_WORLD`) only a place has. A told fact answers the rest about the user's own people
# and things too ("what language is my neighbour learning", "what happened to my car"), so with one of
# those named they no longer take the question from ask.
_WORLD_PLACE = re.compile(
    r"\b(?:weather|temperature|climate|forecast|currency|currencies|capital\s+(?:city|of)|population|visa|visas|"
    r"like\s+there|there\s+to\s+(?:do|see|eat|visit)|worth\s+(?:visiting|seeing|doing)|speak\s+there)\b")
_OWNED = re.compile(r"\b(?:my|our)\s+(?!own\b)[a-z]")
# A question for an attribute (`ATTRIBUTES`) of the user's own or someone's thing, put as what to do:
# "which date should I mark for my sister's wedding", "what time can we pick Lars's kids up". Its answer
# is what was told. Advice names no attribute ("which laptop should I buy", "what should I cook"), or
# chooses the value itself ("what name should I give my puppy", "which plan should I pick for my phone").
_TOLD_PLAN = re.compile(
    r"\b(?:which|what)\s+(?:[\w'-]+\s+)?" + _ATTRIBUTE + r"\s+(?:should|shall|must|can|could|would|might|do|am)\s+"
    r"(?:i|we)\s+(?!(?:give|choose|call|name|buy|order|try)\b|pick\b(?![^?!.]*\bup\b))[^?!.]*?"
    r"\b(?:my|our|his|her|their|[a-z]+'s)\s+\w")


def piece_kind_v3(piece: str, earlier: list[str] | None = None, context: str | None = None,
                  many: bool = False) -> str:
    """`piece_kind_v2` with v3's readings (see the section above): the piece is read without its
    opener (`without_opener`, `is_request_v3`) and a question about the user without its frame
    (`_KNOWS_V3`: "any idea where my nephew works"), a question for an attribute of someone's thing put
    as what to do is asked (`_TOLD_PLAN`), and a world cue takes a question naming the user's own people
    or things only when a place has it (`_WORLD_PLACE`). Whether a question names the user is read on
    the piece as typed, opener and all, as decision 18 reads it."""
    full = casual_text(piece)
    piece = without_opener(piece)
    reading = casual_text(piece)
    earlier = list(earlier or [])
    if asks_back(reading):
        return PIECE_ASK
    if _EXCLAIM.match(_after_fillers(reading)):
        return PIECE_STATEMENT
    question = is_question_v2(piece)
    if question and about_the_user(full) and _KNOWS_V3.match(_after_fillers(reading)) and (
            not _ADVICE_MODAL.search(reading) or _TOLD_PLAN.search(full) or _STORED_ACCESS.search(reading)):
        return PIECE_ASK
    request = is_request_v3(reading) or (many and not question and is_task_request(reading))
    if request and not question and _DROPPED_NEWS.match(_after_fillers(reading)):
        request = False
    if question and not request and _TOLD_PLAN.search(full):
        return PIECE_ASK
    if request or (question and asks_for_help_v2(reading)):
        return PIECE_REQUEST
    if not question:
        return PIECE_STATEMENT
    if _MEMORY_CUE.search(reading) or refers_back(piece, earlier):
        return PIECE_ASK
    if (_WORLD.search(reading) and (_WORLD_PLACE.search(reading) or not _OWNED.search(reading))) \
            or context == CONTEXT_TASK:
        return PIECE_CHAT_QUESTION
    if about_the_user(full):
        return PIECE_ASK
    if _GENERIC.search(reading):
        return PIECE_CHAT_QUESTION
    if _WORD_PROBLEM_QUESTION.search(reading) and not _PAST_QUESTION.search(reading):
        return PIECE_CHAT_QUESTION
    return PIECE_ASK if context == CONTEXT_LIFE else PIECE_CHAT_QUESTION


def _greeting_v3(piece: str) -> bool:
    """v2's `_greeting` on the piece without its opener, so news after a pleasantry or an exclamation
    ("One more thing: Lars moved to Bergen.", "Guess what, Lars got engaged!") is news; decision 18's
    own rule is kept as it is: a first word of `GREETINGS` with nobody named in the first person."""
    said = words(casual_text(piece))
    if said and said[0] in GREETINGS and not any(w in FIRST_PERSON for w in said):
        return True
    return _greeting(without_opener(piece))


def _life_statement_v3(piece: str, word_problem: bool = False) -> bool | None:
    """`_life_statement` on the piece without its opener, a greeting being one by `_greeting_v3`."""
    return None if _greeting_v3(piece) else _life_statement(without_opener(piece), word_problem)


def piece_kinds_v3(pieces: list[str]) -> list[str]:
    """`piece_kinds_v2` with `piece_kind_v3` and `_life_statement_v3`."""
    kinds: list[str] = []
    life = task = False
    readings = [casual_text(p) for p in pieces]
    word_problem = count_numbers(" ".join(readings)) >= 2 and not any(
        _first_person(r) or _implied_first_person(p) or set(words(r)) & RELATIONS for p, r in zip(pieces, readings))
    for i, piece in enumerate(pieces):
        context = CONTEXT_TASK if task else CONTEXT_LIFE if life else None
        kind = piece_kind_v3(piece, pieces[:i], context, many=len(pieces) > 1)
        if kind == PIECE_REQUEST:
            task = True
        elif kind == PIECE_STATEMENT:
            news = _life_statement_v3(piece, word_problem)
            life = life or news is True
            task = task or news is False
        kinds.append(kind)
    return kinds


# Contractions a capitalised word may carry that are a pronoun and a verb, not a name's possessive.
_NOT_A_NAME = frozenset("i i'm i've i'd i'll".split())


def _clause_v3(text: str) -> bool:
    """Does ``text`` (as typed) have a verb once names are set aside -- a capitalised word past the
    first, and a first word with a possessive? `_has_verb` reads a name that looks like a verb as one
    ("Ahmed", "Sterling", "Won"), so "My colleague Ahmed's place" would be a clause."""
    tokens = re.findall(r"[A-Za-z][\w'’-]*", str(text))
    kept = [t for i, t in enumerate(tokens)
            if not (t[:1].isupper() and t.lower().replace("’", "'") not in _NOT_A_NAME
                    and (i > 0 or re.search(r"['’]s$", t)))]
    return _has_verb(words(casual_text(" ".join(kept))))


def _cut_run_on_v3(piece: str) -> list[str]:
    """v2's `_cut_run_on` on the piece without its openers (`without_opener`), which stay with the
    first part, so no opener is cut off and told ("Not to be nosy, but do you remember ...?"); and a
    tail that only points back (`_points_back`: "..., what is it?") stays with the phrase it points
    at, as does a tail after a phrase that is no clause once its names are set aside (`_clause_v3`)."""
    text = str(piece).strip()
    rest = without_opener(text)
    cut = _cut_run_on(rest)
    if len(cut) == 1 or _points_back(cut[1]) or not _clause_v3(cut[0]):
        return [piece]
    return [text[:len(text) - len(rest)] + cut[0], cut[1]]


def casual_pieces_v3(pieces: list[str]) -> list[str]:
    """`casual_pieces` with `_cut_run_on_v3`."""
    out: list[str] = []
    for piece in pieces:
        for part in _cut_lower_starts(piece):
            out.extend(_cut_run_on_v3(part))
    return out


def whole_turn_plan_v3(text: str, pieces: list[str] | None = None, wheres: list[str] | None = None) -> dict:
    """Row A41 v3: `whole_turn_plan_v2` with v3's readings (see the section above). ``pieces`` are
    `casual_pieces_v3` of `split_sentences`; the shapes (options, code, a word problem, material
    handed over) are v2's; each piece's kind is `piece_kinds_v3`'s, and a statement is a greeting by
    `_greeting_v3`. Returns v2's keys, with ``rule`` "v3"."""
    text = str(text)
    pieces = casual_pieces_v3(split_sentences(text)) if pieces is None else list(pieces)
    wheres = [route(p) for p in pieces] if wheres is None else list(wheres)
    lines = message_lines(text)
    why = []
    if _options_v2(text, lines):
        why.append(WHOLE_OPTIONS)
    if _has_code(text, lines) or _casual_code(text, lines):
        why.append(WHOLE_CODE)
    if is_maths_v2(text, pieces):
        why.append(WHOLE_MATHS)
    if _hands_over_v2(lines):
        why.append(WHOLE_LINES)
    kinds = piece_kinds_v3(pieces)
    requests = [i for i, k in enumerate(kinds) if k == PIECE_REQUEST]
    if requests:
        why.append(WHOLE_REQUEST)
    if PIECE_CHAT_QUESTION in kinds:
        why.append(WHOLE_CHAT_QUESTION)
    base = {"rule": WHOLE_TURN_V3, "pieces": pieces}
    single_chat = (len(pieces) == 1 and wheres[0] == CHAT and not set(why) & set(WHOLE_SHAPES + (WHOLE_LINES,)))
    if why and not single_chat:
        if set(why) & set(WHOLE_SHAPES) or _material(lines, pieces, requests):
            return {"whole": True, "why": why, "tell": [], "ask": [], **base, "routes": None}
        tell = [i for i, (p, k) in enumerate(zip(pieces, kinds)) if k == PIECE_STATEMENT and tellable_v2(p)]
        return {"whole": True, "why": why, "tell": tell, "ask": [], **base, "routes": None}
    routes = []
    for piece, kind, where in zip(pieces, kinds, wheres):
        if kind == PIECE_ASK:
            want = ASK
        elif kind == PIECE_STATEMENT:
            want = CHAT if _greeting_v3(piece) else TELL
        else:
            want = CHAT
        routes.append(where if want == route(piece) else want)
    ask = [i for i, (r, w) in enumerate(zip(routes, wheres)) if r == ASK and w != ASK]
    return {"whole": False, "why": [], "tell": [], "ask": ask, **base, "routes": routes}


# Where row A41 v3's section of this module starts and ends, each at the start of a line.
_V3_SECTION = ("\n# ----- row A41 v3: ", "\ndef _whole_turn_parts_v3(")


def _whole_turn_parts_v3() -> dict:
    """What v3 adds to v1's and v2's fingerprints: its section's source and the value each name it
    assigns holds now (`_section_parts`), as v2's are taken."""
    return _section_parts(_V3_SECTION)


# ----- row A41 v1.1: formal requests v1 misroutes (pre-registered 2026-10-02) ---------------------
# The shipped rule, v1, sends some formal requests to tell or to ask, so the task never runs: of A39
# v2's 80 long requests "Show me how compound interest works ..." was told, and "Can you take me through
# Bayes' theorem ..." and "How would I check in Swift whether ..." were asked (`docs/plan/endgame.md`, "A38
# step 4, the streaming half, measured"). v1.1 is v1, byte for byte, and one addition: a detector of a
# whole message that is a task request (`task_request_v11`). A message v1 does not read whole and the
# detector fires on goes to the chat route whole, as v1 sends a task; every other message gets v1's plan,
# untouched. Chosen with ``Mind(whole_turn="v1.1")``; it calls v1's functions and reads v1's lists and
# edits neither, so v1 is what it was (`whole_turn_fingerprint`).
#
# What replaces a GPU guard is that no A1-A3 line or question changes its route, so the detector is
# narrow by construction. It needs three things at once: the shape of a request (an imperative of
# explaining or making, "walk me through", a how-to, "can you" before a task verb, "I need a ...", text
# handed over after "Shorten this:", work on the user's own essay or script; `request_shape_v11`); what a
# task is about beside it (code, an explanation asked for in so many words, or three words of content
# that name nobody); and none of what a turn about the user's own life has in it (their own people and
# things, a name's possessive, what they told it, directions and door codes; `about_life_v11`). A1-A3's
# noise requests -- "Fix the grammar in this message.", "Quiz me on capital cities.", "how do I start
# running?" -- carry two words of content or fewer, and the threshold sits above them. One shape is not
# a formal request but the same miss: a word problem whose instruction follows its condition ("If a
# gallon jar costs $5, calculate the total ..."), three of A38's 100 GSM8K items, which v1 tells.
#
# Written on dev only -- A39's long-answer sets, A41's spent sets, A40's request file and the A1-A3 dev
# episodes -- and frozen before its one run on an independent author's held-out set
# (`scripts/eval_routing.py --rule v1.1`).

# The ``why`` of a message only the detector read whole.
WHOLE_TASK_REQUEST = "task_request"
# Languages, tools and formats, matched as lower-case words. A name that is also a word ("react",
# "excel", "go", "swift") is read only as typed or beside a word of code (`_TECH_PHRASE_V11`).
V11_TECH = frozenset("""
python javascript typescript java kotlin scala golang c++ c# objective-c php perl lua haskell erlang clojure matlab
sql mysql postgres postgresql sqlite mongodb redis html css sass scss json yaml xml csv powershell zsh numpy pandas
matplotlib tensorflow pytorch sklearn scikit-learn jquery git github gitlab docker kubernetes linux unix ubuntu regex
regexp api apis http https graphql tcp udp dns ssh oauth jwt vba fortran cobol prolog ocaml f# gradle webpack junit
pytest unittest beautifulsoup selenium goroutine goroutines asyncio mutex django fastapi node.js nodejs svelte
dotnet macos
""".split())
# The same, read only as typed, capitalised: each is also an ordinary word. Rust, Swift, Ruby and Go are
# names too, and read only beside a word of code (`_TECH_PHRASE_V11`).
V11_TECH_NAMES = frozenset("React Angular Vue Flutter Excel Dart Elixir Flask Windows".split())
# Words only code is made of.
V11_CODE = frozenset("""
function functions method methods script scripts algorithm algorithms snippet regexes query queries array arrays
integer integers struct structs enum enums endpoint endpoints recursion recursive variable variables iterator
iterators decorators palindrome palindromes anagram anagrams fibonacci factorial dataframe dataframes schema webpage
website websites urls url repo repository compiler parser tuple tuples hashmap hashtable boolean booleans
""".split())
_TECH_PHRASE_V11 = re.compile(
    r"\b(?:in|using|with)\s+(?:go|swift|rust|c|r|ruby|bash|excel|react)\b"
    r"|\b(?:go|swift|rust|c|r|ruby|bash|react)\s+(?:program|programs|function|functions|code|server|struct|structs|"
    r"enum|enums|trait|traits|module|package|crate|macro|closure|iterator|slice|map|channel|interface|app|class|"
    r"pointer|pointers|array|arrays|string|strings|script|scripts|http|method|methods|type|types|component|"
    r"components|hook|hooks)\b|\bspring\s+boot\b|\bshell\s+script|\bregular\s+expressions?\b|\blinked\s+lists?\b"
    r"|\bbinary\s+(?:search|trees?|heaps?)\b|\bhash\s+(?:maps?|tables?)\b|\bunit\s+tests?\b|\bdata\s+class(?:es)?\b"
    r"|\bcommand[\s-]line\b|\bweb\s+(?:page|pages|server|app|scraper)\b|\bpivot\s+tables?\b", re.I)
# What a request asks to be written or made, when no code is named.
V11_DELIVERABLES = frozenset("""
story stories poem poems essay essays letter email speech toast haiku limerick sonnet song lyrics screenplay script
dialogue article blog post report summary outline review bio biography description slogan tagline joke jokes riddle
lesson plan itinerary workout routine recipe quiz questions ideas names list checklist guide tutorial timeline table
chart diagram flowchart proposal pitch abstract paragraph template agenda schedule budget presentation slides logo
menu curriculum syllabus rubric worksheet exercises puzzle crossword
""".split())
# An explanation asked for in so many words: how something works (`_HOW_FRAME_V11`), step by step, an
# example, a length, a reader, a difference, an introduction (`_FRAME_V11`).
_HOW_FRAME_V11 = re.compile(
    r"\bhow\s+(?:does|do|did)\s+(?!(?:i|we|you)\b)[^?.!]{1,60}?\s+work(?:\s+out)?\b"
    r"|\bhow\s+(?!(?:do|does|did|can|could|would|should|will|shall|might|i|we|you|much|many|long|old|often|far)\b)"
    r"[^?.!]{1,60}?\s+(?:works|worked|happens|happened|operates|evolved|developed|formed|began|differs|came\s+about|"
    r"is\s+made|are\s+made|becomes|became|grows|spreads|gets\s+(?:filled|made|built|computed|calculated))\b", re.I)
_FRAME_V11 = re.compile(
    r"\bstep[\s-]+by[\s-]+step\b|\b(?:with|using)\s+(?:an?|some|one|two|three)\s+(?:[\w-]+\s+){0,2}?examples?\b"
    r"|\bexamples?\s+of\b|\bactual\s+numbers\b"
    r"|\bin\s+(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|a\s+few|a\s+couple\s+of)\s+"
    r"(?:sentences?|paragraphs?|words|bullet\s+points|bullets|points|steps|lines)\b"
    r"|\bin\s+(?:plain|simple|layman'?s|everyday|basic|non-technical|easy)\s+(?:terms|words|english|language)\b"
    r"|\b(?:for|to)\s+(?:a\s+|an\s+)?(?:complete\s+|total\s+|absolute\s+)?(?:beginners?|novices?|newcomers?|"
    r"layperson|non-experts?|someone\s+who|a\s+child|kids|children|\w+-year-olds?|teenagers?)\b"
    r"|\blike\s+i'?m\s+(?:five|5)\b|\bthe\s+differences?\s+between\b|\bpros\s+and\s+cons\b"
    r"|\badvantages\s+and\s+disadvantages\b"
    r"|\b(?:introduction|intro|overview|explanation|breakdown|primer|walkthrough|rundown|tutorial)\s+(?:to|of|on)\b",
    re.I)
# The verbs a request opens with. Explaining reads with three words of content; making needs code, an
# explanation asked for, or a thing to be made and three words of content.
V11_EXPLAIN_VERBS = frozenset("""
explain describe outline summarise summarize clarify elaborate illustrate demonstrate define compare contrast
discuss translate rewrite rephrase paraphrase simplify write draft compose suggest recommend derive prove simulate
analyse analyze evaluate assess examine explore investigate critique
""".split())
V11_MAKE_VERBS = frozenset("""
implement create build code program develop design generate construct produce devise solve calculate compute
convert reverse sort parse validate model plot refactor debug optimise optimize fix check fetch flatten merge split
join count find filter group remove replace extract encode decode encrypt decrypt scrape read load print return
detect capitalise capitalize rotate transpose normalise normalize tokenise tokenize train deploy install configure
automate render animate style center centre align resize format make plan list give tell name invent
""".split())
_EXPLAIN_OPENER_V11 = re.compile(
    r"^(?:(?:walk|take|talk|run)\s+(?:me|us)\s+through|sum\s+up|break\s+down|go\s+over|go\s+through|"
    r"show\s+(?:me|us)|teach\s+(?:me|us)|lay\s+out|spell\s+out|write\s+up|help\s+(?:me|us)\s+(?:understand|learn))\b",
    re.I)
_MAKE_OPENER_V11 = re.compile(r"^(?:set\s+up|put\s+together|come\s+up\s+with|help\s+(?:me|us)\s+(?:write|build|"
                              r"implement|create|design|code|debug|fix))\b", re.I)
# What a request may be wrapped in, read off its front: politeness, a modal "can you", and a lead that
# sets the scene ("In Python, ...", "Quick one: ...").
_POLITE_V11 = frozenset("please pls kindly just quickly now also and then so ok okay hey hi hello".split())
_MODAL_YOU_V11 = re.compile(
    r"^(?:(?P<mind>(?:would|do)\s+you\s+mind)|(?:can|could|would|will)\s+you(?:\s+possibly|\s+be\s+able\s+to)?|"
    r"are\s+you\s+able\s+to|(?:i|we)\s+(?:need|want|would\s+like)\s+you\s+to|(?:i|we)'d\s+like\s+you\s+to|"
    r"i\s+was\s+wondering\s+if\s+you\s+could|(?:is|would)\s+it\s+(?:be\s+)?possible\s+(?:for\s+you\s+)?to)"
    r"\s+(?:please\s+|kindly\s+|just\s+|quickly\s+)?", re.I)
_LEAD_V11 = re.compile(r"^((?:in|using|with|for|on|given|assuming)\b[^,:;.!?]{1,40}?|quick\s+one|quick\s+question|"
                       r"one\s+more|question|task|request)\s*[,:]\s*", re.I)
_HOW_TO_V11 = re.compile(r"^how\s+(?:do|can|could|would|should|might|will|shall)\s+(?:i|we|one)\s+(?:go\s+about\s+)?"
                         r"(\S.*)$", re.I)
_BEST_WAY_V11 = re.compile(r"^what(?:'s|\s+is|\s+would\s+be|\s+are)\s+the\s+(?:best|easiest|quickest|fastest|"
                           r"simplest|right|correct|proper|cleanest|most\s+\w+)\s+ways?\s+(?:for\s+(?:me|us)\s+)?to\s+"
                           r"(\S.*)$", re.I)
_NEED_V11 = re.compile(r"^(?:i|we)(?:\s+(?:need|want|would\s+like|am\s+looking\s+for|are\s+looking\s+for)|'d\s+like|"
                       r"'m\s+looking\s+for|'re\s+looking\s+for)\s+(?:a|an|some|the)\s+(\S.*)$", re.I)
_UNDERSTAND_V11 = re.compile(r"^(?:i|we)(?:\s+(?:want|need|would\s+like)|'d\s+like)\s+to\s+(?:really\s+)?"
                             r"understand\s+(?:how|why|what)\s+(\S.*)$", re.I)
# A question about code, read only with a language or a tool named: what the user may do with it ("Can
# I use a tuple as a key in Python?"), why code misbehaves ("Why does my Java code throw ...?"), or a
# question about an error ("My SQL query is returning duplicate rows; how do I fix it?"). Never what the
# user has or did ("Do I have Python installed?", "When is my Python class?").
_TECH_QUESTION_V11 = re.compile(
    r"^(?:can|could|should|would|will)\s+(?:i|we)\s+\w[^?]*\?\s*$"
    r"|^why\s+(?:does|do|is|are|did|would|won't|doesn't|isn't|can't|am\s+i)\b"
    r"|\b(?:error|errors|exception|exceptions|bug|bugs|crash|crashes|crashing|throws|throwing|fails|failing|returns|"
    r"returning|compile|compiles|compiling|warning|traceback|undefined|segfault|syntax|keyerror|typeerror|"
    r"valueerror|indexerror|attributeerror|nullpointerexception|stack\s+trace|duplicate\s+rows|infinite\s+loop)\b"
    r"[^?]*\?\s*$", re.I)
# A thing of code asked for as a noun phrase after a lead: "Quick one: a Python function that ...".
_NOUN_V11 = re.compile(r"^(?:a|an)\s+(?:[\w+#.-]+\s+){0,3}?(?:" + "|".join(sorted(map(re.escape, V11_CODE | {
    "regex", "class", "program", "component"}))) + r")\b", re.I)
# Text handed over in the same line, after the instruction: "Shorten this to one line: ...".
V11_TEXT_VERBS = frozenset("""
proofread rewrite rephrase reword paraphrase shorten lengthen simplify polish tidy alphabetise alphabetize summarise
summarize translate condense punctuate capitalise capitalize improve edit review critique grade
""".split())
# The instruction points at the text it hands over ("this", "the following", "these notes"), and its colon
# is not a clock's ("Polish class is at 6:30" hands nothing over, and neither does "Edit: my sister ...").
_MATERIAL_V11 = re.compile(
    r"^(?:(?:turn|put|make|convert)\s+(?:this|these|that|it|the\s+following)(?:\s+[\w-]+){0,3}?\s+(?:into|in)\b"
    r"|check\s+(?:this|these|that|it|the\s+following)\s+for\b"
    # A verb that only ever works on text may stand alone before the colon: "proofread pls: ...".
    r"|(?:proofread|paraphrase|summari[sz]e|translate|shorten|rephrase|reword|alphabeti[sz]e)(?:\s+(?:pls|plz|please))?"
    r"(?=\s*:)"
    r"|(?P<verb>[a-z]+)\s+(?:up\s+)?(?:this|these|that|it|the\s+following|the\s+(?:text|paragraph|sentence|sentences|"
    r"passage|message|email|letter|lines?|list|words|notes|draft|story|poem|bio|summary|abstract|intro|"
    r"introduction)\s+below)\b)[^:\n]{0,60}(?<!\d):(?!\d)\s*(?P<material>\S.*)$", re.I | re.S)
# The user's own work, which "my" may name in a request: "my essay", "my resume", "my Python script". A
# language is not work ("my Python class" is a course, "my python" a pet), and the words that are also a
# user's life ("my code" at the door) count only with a language or a tool named (`_OWN_CODE_V11`).
_OWN_WORK_V11 = (r"(?:essay|essays|thesis|dissertation|cover\s+letter|cv|resume|introduction|draft|speech|poem|bio|"
                 r"summary|presentation|slides|paragraph|sentences|abstract|article|blog|website|app|apps|script|"
                 r"scripts|repo|repository|commit|commits|codebase|regex|spreadsheet|database)")
_OWN_CODE_V11 = (r"(?:code|function|functions|query|queries|component|components|layout|stylesheet|page|pages|table|"
                 r"tables|loop|loops|test|tests|model|models)")
# Work done on it: "Can you proofread my essay introduction ...", "would you mind tightening up my resume".
_OWN_WORK_EDIT_V11 = re.compile(
    r"^(?:proofread|edit|improve|polish|tighten|shorten|review|check|correct|fix|critique|tidy|rewrite|rephrase|"
    r"reword|simplify|summari[sz]e|format|restructure|look\s+over|go\s+over|read\s+over|go\s+through)"
    r"(?:\s+up|\s+over|\s+through)?\s+(?:my|our)\s+(?:[\w+#.-]+\s+){0,2}?(?:" + _OWN_WORK_V11 + "|" + _OWN_CODE_V11
    + r")\b", re.I)
# A word problem that ends on an instruction after its condition, which v1's maths shape reads only at
# the start of a sentence: "If a gallon jar costs $5, calculate the total amount ..." (GSM8K).
_WORD_PROBLEM_V11 = re.compile(
    r"^(?:if|when|given\s+that|assuming(?:\s+that)?|suppose(?:\s+that)?)\b[^,]{3,}?,\s*(?:calculate|compute|find|"
    r"determine|work\s+out|estimate|evaluate|solve|figure\s+out)\s+(?:[\w'-]+\s+){0,3}?(?:total|sum|difference|"
    r"product|quotient|average|mean|median|cost|price|area|perimeter|volume|percent|percentage|ratio|value|speed|"
    r"rate|profit|amount|remainder|result|probability|chance|number|age|time|distance|weight|height|length|"
    r"how\s+(?:many|much|long|far|old))\b", re.I)
# Words that carry no content of their own, with the courtesies a noise line ends on ("... thanks", "... if
# that's okay"), so a wrapper never makes a short request long.
_STOP_V11 = frozenset("""
a an the of to in on for with and or but at by from as is are was were be been it its this that these those me us
you i we he she they them his her their my our your please so then just also how what why when where which who whom
whose do does did can could would should will shall may might must not no yes there here into onto out up down over
about through than very really quite some any all each every one s t upon within without via per get got before after
during while because if until since thanks thank cheers okay ok pls plz lol haha that's it's there's here's what's
let's i'm i've i'd i'll you're you've you'll we're we've we'll they're they've he's she's who's don't doesn't didn't
can't won't isn't aren't wasn't haven't hasn't couldn't wouldn't shouldn't
""".split())
_DEIXIS_V11 = frozenset("this these those it them".split())
# How many words of content (`_content_v11`) a request needs after its verb when it names no code and
# asks for no explanation in so many words. A1-A3's dev noise requests carry two at most ("quiz me on
# capital cities", "suggest a stretching routine"); a how-to needs one more, since short how-tos ("how do
# I start running?") are the noise's commonest question.
V11_MIN_CONTENT = 3
V11_MIN_HOW_TO = 4
# Capitalised words that are not somebody's name: days, months, peoples and languages, continents and
# countries, festivals, scales.
V11_PROPER = frozenset("""
monday tuesday wednesday thursday friday saturday sunday january february march april may june july august september
october november december english french german spanish italian portuguese dutch greek roman latin russian chinese
japanese korean arabic hindi indian american british european african asian australian canadian irish scottish welsh
norse viking egyptian persian ottoman mexican brazilian europe asia africa antarctica australia america japan china
india germany france italy spain portugal britain england scotland wales ireland russia canada mexico brazil
argentina egypt greece iran iraq israel korea vietnam thailand indonesia nigeria kenya sweden norway denmark finland
poland ukraine netherlands belgium switzerland austria christmas easter celsius fahrenheit kelvin
""".split())
# What a name's possessive may own and still be a result, not a person's thing: "Bayes' theorem".
V11_EPONYMS = frozenset("""
theorem theorems law laws algorithm principle equation equations formula paradox constant triangle conjecture
hypothesis razor lemma distribution transform sieve cipher theory theories wager
""".split())

# ----- what a turn about the user's own life has in it, which no task request of v1.1's may -----
_PERSONAL_V11 = re.compile(
    r"\b(?:mine|ours|your|yours|yourself)\b"
    r"|\b(?:told|mentioned|remind|remember|remembered|recall|recalled|forgot|forget|forgotten|earlier|again)\b"
    r"|\b(?:i|we|you)\s+(?:said|told)\b|\bdid\s+(?:i|we|you)\s+(?:say|tell|mention)\b|\blast\s+time\b"
    r"|\b(?:gave|given|sent|shared|showed|shown|passed|forwarded)\s+(?:it\s+|them\s+)?(?:to\s+)?you\b"
    r"|\b(?:i|we)(?:'ve|\s+have|'d|\s+had)\s+(?:already\s+|just\s+)?(?:given|sent|shared|said|asked|written|listed|"
    r"saved|stored|noted)\b"
    # What the assistant itself said or made (row A33's self questions): "the function you wrote".
    r"|\byou\s+(?:just\s+|already\s+|have\s+|had\s+|once\s+)?(?:told|said|suggested|wrote|written|recommended|"
    r"gave|given|answered|replied|proposed|picked|chose|chosen|offered|described|explained|listed|came\s+up\s+with)\b",
    re.I)
# A question about the user's own doings ("where I parked", "how old am I", "how long have I ...").
_ABOUT_USER_V11 = re.compile(
    r"\b(?:what|where|who|whom|which|whose)\s+(?:[\w']+\s+){0,2}?(?:i|we)\b"
    r"|\bhow\s+(?:much|many|long|old|often|far)\b[^?.!]*\b(?:i|we|me|us)\b"
    r"|\b(?:did|have|had|was|were|am)\s+(?:i|we)\b", re.I)
# "when I ..." is a user's doings too, but a question about code reads "when I call the method", so with a
# language or a tool named it is not read.
_WHEN_USER_V11 = re.compile(r"\bwhen\s+(?:[\w']+\s+){0,2}?(?:i|we)\b", re.I)
# A day or a time of the user's week: a request about "the plan for Saturday" is about their plans.
_DATED_V11 = re.compile(r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|today|tonight|tomorrow|"
                        r"yesterday|weekend|(?:this|next|last)\s+(?:week|month|year))\b", re.I)
# Getting somewhere or into something: directions, door codes and a place's wifi are what a user tells.
_ACCESS_V11 = re.compile(
    r"\b(?:get|go|travel|drive|walk|cycle|head|commute)\s+(?:back\s+)?(?:to|there|home)\b"
    r"|\b(?:on|onto|to|into)\s+the\s+(?:[\w-]+\s+)?(?:wifi|wi-fi|network|internet)\b"
    r"|\b(?:wifi|wi-fi|door|gate|alarm|locker|keypad|safe|garage|bike|lock)\s+(?:password|passcode|code|pin|key|"
    r"combination)\b|\b(?:password|passcode|code|pin|combination)\s+(?:for|to|at|of)\s+the\b"
    r"|\bat\s+the\s+(?:[\w-]+\s+)?(?:cabin|cottage|allotment|office|gym|house|flat|apartment|station|airport|school|"
    r"club|pub|shop|garage|garden|shed|beach|lake|farm|villa|chalet|caravan|campsite|hotel|church|hospital|surgery|"
    r"clinic|building|door|gate|desk|studio|workshop|venue|hall|centre|center|museum|restaurant|cafe|park|pool|"
    r"stadium)\b", re.I)
# "my" and "our" are the user's own, except about their own work or in an idiom.
_MY_V11 = re.compile(r"\b(?:my|our|myself|ourselves)\b", re.I)
_MY_TASK_V11 = re.compile(
    r"\b(?:on|by)\s+(?:my|our)\s+own\b|\bby\s+(?:myself|ourselves)\b|\bin\s+my\s+head\b"
    r"|\b(?!(?:about|for|to|with|of|on|at|from|than|like)\b)[a-z]+\s+(?:myself|ourselves)\b"
    r"|\b(?:my|our)\s+(?:[\w+#.-]+\s+){0,2}?" + _OWN_WORK_V11 + r"\b", re.I)
_MY_CODE_V11 = re.compile(r"\b(?:my|our)\s+(?:[\w+#.-]+\s+){0,2}?" + _OWN_CODE_V11 + r"\b", re.I)
_RELATION_V11 = "(?:" + "|".join(sorted(RELATIONS, key=lambda w: (-len(w), w))) + ")"
_OWNED_RELATION_V11 = re.compile(r"\b(?:his|her|their|the|[a-z]+'s|[a-z]+s')\s+(?:[\w-]+\s+)?" + _RELATION_V11
                                 + r"s?\b", re.I)
# Words a capitalised possessive or a capitalised word after a question word can be without being a name.
_NOT_NAMES_V11 = _STOP_V11 | frozenset("""
let today tomorrow yesterday everyone everybody someone somebody nobody anyone anybody here there that what who where
how when why it he she one world earth nature life
""".split())
# A capitalised possessive and up to three words after it, where an eponym's result may stand
# ("Einstein's special theory", "Dijkstra's shortest-path algorithm").
_NAME_OWNS_V11 = re.compile(r"\b([A-Z][\w-]*)(?:'s|(?<=s)')(?![\w'])((?:\s+[\w-]+){0,3})")
_WH_NAME_V11 = re.compile(r"\b(?i:what|where|when|who|whom|which|whose)\s+(?:(?i:does|did|is|was|has|had)\s+)?"
                          r"([A-Z][a-z]+)\b")


def _typed_v11(text: str) -> str:
    """``text`` as typed, with straight apostrophes: the same length, so a match's place is the text's."""
    return str(text).replace("’", "'").replace("‘", "'")


def _tokens_v11(text: str) -> list[str]:
    return re.findall(r"[A-Za-z][A-Za-z'-]*", _typed_v11(text))


def _strong_tech_v11(text: str) -> bool:
    """A language, a tool or a format is named: "in Swift", "a pandas DataFrame", "React"."""
    plain = _plain(text)
    words_ = {t.rstrip(".") for t in re.findall(r"[a-z][a-z0-9+#.'-]*", plain)}
    words_ |= {t[:-2] for t in words_ if t.endswith("'s")}
    return bool(words_ & V11_TECH or set(_tokens_v11(text)) & V11_TECH_NAMES or _TECH_PHRASE_V11.search(plain))


def _tech_v11(text: str) -> bool:
    """`_strong_tech_v11`, or a word only code is made of (`V11_CODE`)."""
    return _strong_tech_v11(text) or bool(set(words(text)) & V11_CODE)


def _names_v11(text: str, *, skip_first: bool = True) -> list[str]:
    """The capitalised words of ``text`` that read as somebody's name: not its first word, not an
    acronym, a language or a tool, not a day, a month or a people (`V11_PROPER`), not an eponym's owner
    ("Bayes' theorem"), and not inside a proper noun that "the" or "a" opens ("the Roman Empire", "the
    United States")."""
    toks = _tokens_v11(text)
    out: list[str] = []
    run = False
    for i, tok in enumerate(toks):
        if not tok[0].isupper():
            run = False
            continue
        low = tok.lower().removesuffix("'s").rstrip("'")
        before = toks[i - 1].lower() if i else ""
        after = {t.lower() for t in toks[i + 1:i + 4]}
        if not ((i == 0 and skip_first) or tok.isupper() or run or low in V11_TECH or tok in V11_TECH_NAMES
                or low in V11_PROPER or low in _STOP_V11 or before in ("the", "a", "an")
                or (tok.endswith("'") or tok.endswith("'s")) and after & V11_EPONYMS):
            out.append(tok)
        run = True
    return out


def _content_v11(text: str) -> int:
    """How many words of ``text`` carry content: not a function word (`_STOP_V11`) and not a name."""
    names = set(_names_v11(text, skip_first=False))
    return sum(1 for tok in _tokens_v11(text) if tok.lower() not in _STOP_V11 and len(tok) > 1 and tok not in names)


def about_life_v11(text: str) -> bool:
    """Does ``text`` have in it what a turn about the user's own life has, so v1.1's detector stays out?

    Their own people and things ("my", "our", unless about their own work -- "my essay", "my Python
    script" -- or an idiom: "on my own"); someone's people and pets ("her nephew", "the dog"); a name's
    possessive ("Hussein's flat", but not "Bayes' theorem"); a name after a question word ("what Malin
    studied"); the assistant's own ("your", "the function you wrote"); what was said or told, given,
    remembered or forgotten, or asked "again"; a question about the user ("where I parked", "how old am
    I", "how long have I ...", and "when I ..." unless code is named); and directions, door codes, a
    place's wifi or a named place ("how do I get to ...", "at the cabin")."""
    typed = _typed_v11(text)
    if _PERSONAL_V11.search(typed) or _OWNED_RELATION_V11.search(typed):
        return True
    if _ACCESS_V11.search(typed) or _ABOUT_USER_V11.search(typed):
        return True
    code = _strong_tech_v11(typed)
    if not code and _WHEN_USER_V11.search(typed):
        return True
    # Every "my" is the user's own unless a phrase about their own work or an idiom holds it.
    held = [m.span() for pattern in ((_MY_TASK_V11, _MY_CODE_V11) if code else (_MY_TASK_V11,))
            for m in pattern.finditer(typed)]
    if any(not any(a <= m.start() < b for a, b in held) for m in _MY_V11.finditer(typed)):
        return True
    if any(_a_name_v11(m.group(1)) and not set(words(m.group(2) or "")) & V11_EPONYMS
           for m in _NAME_OWNS_V11.finditer(typed)):
        return True
    return any(_a_name_v11(m.group(1)) for m in _WH_NAME_V11.finditer(typed))


def _a_name_v11(word: str) -> bool:
    """May a capitalised ``word`` be somebody's name: not a function word, a pronoun or a day, a
    language, a tool or a people ("What's", "Python's", "Monday's")?"""
    low = word.lower()
    return not (low in _NOT_NAMES_V11 or low in V11_TECH or word in V11_TECH_NAMES or low in V11_PROPER)


def _unwrap_v11(piece: str) -> tuple[str, bool, bool]:
    """``piece`` as typed without what a request is wrapped in (`_POLITE_V11`, `_LEAD_V11`,
    `_MODAL_YOU_V11`), whether a lead named code ("In Go, ..."), and whether "would you mind" was read
    (a gerund then names the task: "would you mind explaining ...")."""
    s = _typed_v11(piece).strip()
    tech_lead = mind = False
    for _ in range(4):
        before = s
        m = re.match(r"^([A-Za-z']+)[\s,!:]+", s)
        if m and m.group(1).lower() in _POLITE_V11:
            s = s[m.end():]
        m = _LEAD_V11.match(s)
        if m:
            tech_lead = tech_lead or _strong_tech_v11(m.group(1))
            s = s[m.end():]
        m = _MODAL_YOU_V11.match(s)
        if m:
            mind = mind or bool(m.group("mind"))
            s = s[m.end():]
        if s == before:
            break
    return s, tech_lead, mind


def _verb_forms_v11(word: str, gerund: bool) -> list[str]:
    """The base forms a first word may be: itself, and after "would you mind" its gerund's stem
    ("explaining" -> "explain", "writing" -> "write", "debugging" -> "debug")."""
    out = [word]
    if gerund and word.endswith("ing") and len(word) > 5:
        out += [word[:-3], word[:-3] + "e"] + ([word[:-4]] if word[-4] == word[-5] else [])
    return out


def _material_v11(head: str) -> re.Match | None:
    """Is ``head`` an instruction on text the same line hands over, after a colon ("Shorten this to one
    line: ...", "Put this into Spanish: ...", "Check this for spelling mistakes: ...")? The match, whose
    ``material`` group is the text, or None."""
    m = _MATERIAL_V11.match(head)
    ok = bool(m) and len(words(m.group("material"))) >= 3 and (m.group("verb") is None
                                                                or m.group("verb").lower() in V11_TEXT_VERBS)
    return m if ok else None


def request_shape_v11(piece: str) -> str | None:
    """Which shape of a task request ``piece`` has, or None.

    ``material`` (an instruction on text handed over after a colon); ``own-work`` (work on the user's
    own: "proofread my essay introduction"); ``explain`` (an imperative of explaining: "walk me
    through", "sum up", "show me", "outline", "compare"); ``make`` (an imperative of making:
    "implement", "create", "set up"); ``how-to`` ("how do/can/would/should I ...", "what's the best way
    to ..."); ``understand`` ("I'd like to understand how ..."); ``need`` ("I need a debounce function
    ..."); ``noun`` ("Quick one: a Python function that ..."); ``tech-lead`` ("In Go, capitalise ...");
    ``tech-question`` (a question about code: "Can I use a tuple as a key in Python?"); ``maths`` (a
    word problem's instruction after its condition: "If a jar costs $5, calculate the total ...").
    Each shape reads only beside what a task is about (see the section); whether the message is about
    the user's own life is `task_request_v11`'s to read, on the whole message."""
    head, tech_lead, mind = _unwrap_v11(piece)
    said = words(head)
    if not said:
        return None
    tech, strong = _tech_v11(piece), _strong_tech_v11(piece)
    # Somebody named in it, or a day of the user's week: what they do and plan is the user's world ("show
    # me how Malin became a nurse", "walk me through the plan for Saturday"), so only code or the form of
    # an answer ("in five sentences") makes it a task -- not how something came about, and not words of
    # content.
    named = bool(_names_v11(head)) or bool(_DATED_V11.search(head))
    typed = _typed_v11(piece)
    frame = bool(_FRAME_V11.search(typed)) or (not named and bool(_HOW_FRAME_V11.search(typed)))
    verb = said[0]
    first = re.match(r"^\s*[A-Za-z']+", head)
    rest = head[first.end():] if first else head
    if _material_v11(head):
        return "material"
    if any(_OWN_WORK_EDIT_V11.match(form + rest) for form in _verb_forms_v11(verb, mind)):
        return "own-work"
    if _WORD_PROBLEM_V11.match(head) or _WORD_PROBLEM_V11.match(_typed_v11(piece).strip()):
        return "maths"
    for opener, shape in ((_EXPLAIN_OPENER_V11, "explain"), (_MAKE_OPENER_V11, "make")):
        m = opener.match(head)
        if m:
            return _with_content_v11(shape, head[m.end():], tech=tech, frame=frame, named=named)
    for form in _verb_forms_v11(verb, mind):
        if form in V11_EXPLAIN_VERBS:
            return _with_content_v11("explain", rest, tech=tech, frame=frame, named=named)
        if form in V11_MAKE_VERBS:
            return _with_content_v11("make", rest, tech=tech, frame=frame, named=named)
    m = _HOW_TO_V11.match(head) or _BEST_WAY_V11.match(head)
    if m:
        task = m.group(1)
        first = re.match(r"^[A-Za-z'-]+", task)
        n = _content_v11(task[first.end():] if first else task)
        return "how-to" if strong or frame or (tech and n >= 2) or (not named and n >= V11_MIN_HOW_TO) else None
    m = _UNDERSTAND_V11.match(head)
    if m:
        enough = not named and _content_v11(m.group(1)) >= V11_MIN_CONTENT
        return "understand" if tech or frame or enough else None
    m = _NEED_V11.match(head)
    if m:
        made = (bool(set(words(m.group(1))) & V11_DELIVERABLES) and not named
                and _content_v11(m.group(1)) >= V11_MIN_CONTENT)
        return "need" if tech or frame or made else None
    if _NOUN_V11.match(head) and strong:
        return "noun"
    if tech_lead and verb not in _STOP_V11 and not re.search(r"(?:s|ed|ing)$", verb):
        return "tech-lead"
    if strong and _TECH_QUESTION_V11.search(head):
        return "tech-question"
    return None


def _with_content_v11(shape: str, rest: str, *, tech: bool, frame: bool, named: bool) -> str | None:
    """``shape`` when what follows its verb is about something: not "this" or "it" (material that
    is not there), and code, an explanation asked for, or -- naming nobody -- `V11_MIN_CONTENT` words
    of content (explaining), with a thing to be made among them (making: `V11_DELIVERABLES`)."""
    said = words(rest)
    if said[:1] and said[0] in _DEIXIS_V11:
        return None
    if tech:
        return shape
    # Somebody as what is to be explained ("Sum up Bertil in three sentences.") is somebody the user knows.
    toks = _tokens_v11(rest)
    if toks and toks[0] in _names_v11(rest, skip_first=False):
        return None
    if frame:
        return shape
    if named or _content_v11(rest) < V11_MIN_CONTENT:
        return None
    return shape if shape == "explain" or set(said) & V11_DELIVERABLES else None


def _instruction_v11(text: str) -> str:
    """What `about_life_v11` reads: the whole message, or, when its first sentence hands text over
    after a colon, the instruction before that text (the text is material, not news about the user)."""
    typed = _typed_v11(text).strip()
    first = split_sentences(typed)[:1]
    if first and typed.startswith(_typed_v11(first[0])):
        head = _unwrap_v11(first[0])[0]
        m = _material_v11(head)
        if m:
            return typed[:len(_typed_v11(first[0]).strip()) - len(head) + m.start("material")]
    return typed


def task_request_v11(text: str) -> str | None:
    """Row A41 v1.1's detector: is the whole message a task request? The shape it has
    (`request_shape_v11`, read on each sentence), or None -- None whenever the message has what a turn
    about the user's own life has (`about_life_v11`). A word problem (``maths``) is about other people
    and their things by nature, so for it only the user in the first person, or what they told, keeps
    the detector out."""
    life = about_life_v11(_instruction_v11(text))
    typed = _typed_v11(text)
    pieces = split_sentences(text)
    for piece in pieces:
        shape = request_shape_v11(piece)
        if shape == "maths":
            # A word problem sets its numbers out before it asks: two sentences or more, three numbers or
            # more ("If the kids are back by 4, work out the time dinner goes in for 6." is a plan).
            mine = _PERSONAL_V11.search(typed) or any(w in FIRST_PERSON for w in words(typed))
            if not mine and len(pieces) >= 2 and count_numbers(typed) >= 3:
                return shape
        elif shape and not life:
            return shape
    return None


def whole_turn_plan_v11(text: str, pieces: list[str] | None = None, wheres: list[str] | None = None) -> dict:
    """Row A41 v1.1: v1's plan (`whole_turn_plan`), and a message v1 does not read whole that
    `task_request_v11` fires on goes to the chat route whole. Returns v1's keys and two more:
    ``rule`` ("v1.1") and ``shape`` (the detector's, None when v1's plan stands).

    A single piece decision 18 already sends to the chat route is left there, as v2 leaves it: the same
    route either way. A message the detector reads whole tells what v1 would tell inside a task
    (`tellable_in_task`): nothing, in every message it fires on so far, since it never fires beside the
    user's own life. Every other message is v1's plan, key for key."""
    text = str(text)
    pieces = split_sentences(text) if pieces is None else list(pieces)
    wheres = [route(p) for p in pieces] if wheres is None else list(wheres)
    plan = whole_turn_plan(text, pieces, wheres)
    base = {"rule": WHOLE_TURN_V11}
    single_chat = len(pieces) == 1 and wheres[0] == CHAT
    shape = None if plan["whole"] or single_chat else task_request_v11(text)
    if shape is None:
        return {**plan, **base, "shape": None}
    tell = [i for i, (p, w) in enumerate(zip(pieces, wheres)) if tellable_in_task(p, w)]
    return {"whole": True, "why": [WHOLE_TASK_REQUEST], "tell": tell, "ask": [], **base, "shape": shape}


# Where row A41 v1.1's section of this module starts and ends, each at the start of a line.
_V11_SECTION = ("\n# ----- row A41 v1.1: ", "\ndef _whole_turn_parts_v11(")


def _whole_turn_parts_v11() -> dict:
    """What v1.1 adds to v1's fingerprint: its section's source and the value each name it assigns holds
    now (`_section_parts`), as v2's and v3's are taken."""
    return _section_parts(_V11_SECTION)


# ----- row A41 v1.2: a task continued by a cue, or set by an imperative v1.1 misses (pre-registered 2026-10-02) --
# A user working through a long task was told their next step was stored as a fact. A37a's routes check found the
# shipped rule, v1.1, telling "Day two now, please, starting from wherever day one finished." in 12 of 12 dev
# episodes and "Let's start with day one: give it a short name on the first line, then ..." in 10 of 12, which the
# product answers "Noted." (`docs/plan/endgame.md`, "A37a ... Amended" and "A41 v1.2"). v1.2 is v1.1, byte for byte,
# and two shapes read on each sentence of a message v1.1 does not read whole (`task_cue_v12`). A message either
# fires on goes to the chat route whole, as v1.1 sends a request; every other message gets v1.1's plan, untouched.
# Chosen with ``Mind(whole_turn="v1.2")``; it calls v1.1's functions and reads v1.1's lists and edits neither, so
# v1.1 is what it was (`whole_turn_fingerprint`).
#
# 1. A continuation cue (`continuation_v12`). A part of a long task -- "day two", "chapter 3", "the second bed",
#    "the next room" (`_PART_REF_V12`) -- heads a sentence and the sentence asks for it. It goes on to say how to go
#    on (a phrase that points back at the task: "picking up where ...", "building on ...", "in the same style"), to
#    an instruction that shapes the answer ("give it a short name ..."), to what the part is to hold, plainly a
#    request ("a short title on the first line, then exactly three events, one per line"), or to a courtesy. Or it
#    ends at the part: with a courtesy, behind a lead that asks ("do", "let's do", "can we do"), or beside a cue
#    ("now", "next", "then", "ok" before it; "now", "next", "first" after it) -- any cue for a part that names its
#    place ("Week two now."), one that is no idiom for a part that does not ("Now the next one." asks; "On to the
#    next chapter!" is a remark). Such a bare cue is read only beside remarks on the answer before ("Lovely, thanks!
#    Day two now."), not beside news ("Week three now. Still no reply from the council."). Never a statement after
#    the part ("Now day three, and the rain hasn't stopped.", "Day two, we drove to Paris.", "Next stop, Paris!"),
#    nor what tells how the user's day went ("Day five now, with a cold.", "Day three: more rain."), nor a question
#    that does not ask for the part. Or an instruction to go on and nothing else (`_GO_ON_V12`): "carry on",
#    "continue", "keep going", "do the next one", alone or with what to go on with ("... with the story", "... from
#    where you left off"), never with a remark ("Keep going, you're doing great!").
# 2. An imperative of making v1.1 misses (`imperative_v12`), never a question. v1 already sends "Give ...", "List
#    ...", "Name ...", "Write ..." to the chat route when the verb opens the sentence; it misses them behind a word
#    it does not skip ("Great, list three more.", "Next, give it a name.") and misses the making verbs it does not
#    list ("Come up with a name for stage two.", "Jot down three ideas for the opening scene."). Naming a thing of
#    the task always reads ("give X a name", "a name for it"); otherwise each verb reads only beside what makes it a
#    step of a longer task, in its own clause: a part, "the next", "each <part>", a layout ("one per line"), or for
#    a list "N more" or a count ("name three ..."). A lead that sequences ("next", "then", "finally") does too for
#    listing, for the verbs that only make words ("Next, sketch out the plot.") and for shaping the answer ("Next,
#    make it funnier."). An edit and a verb a to-do list or a schedule shares never read: the same words update the
#    user's own plans, lists and meals ("Add a fourth stop." / "Add a second night.", "Change the second course to
#    fish.", "Next, pick up the kids.").
#
# Narrow by construction, since no A1-A3 route may change: its lines, questions and noise hold no part of a task
# and no such cue, and its noise requests ask for one thing on its own behind words neither shape skips ("Go ahead
# and write a limerick about a goat.", "Any chance you could ...?"); a correction ("Actually, make that ...") is
# read past by neither. Both shapes carry v1.1's guard on the whole message (`about_life_v11`), so "next week my
# sister ...", "now my landlord wants ..." stay where v1.1 sends them -- and so, its price, do cues that say "again",
# "your" or "where we ..." ("Same again for room three.", "Continue your story.").
#
# Written on dev only -- A37a's dev episodes and fillers, A41's spent sets (v1.1's held-out set included), A39's
# long-answer sets, A40's request file and the A1-A3 dev episodes -- and frozen before its one run on an
# independent author's held-out set (`scripts/eval_routing.py --rule v1.2`).

# The ``why`` of a message v1.2's shapes read whole.
WHOLE_CONTINUATION, WHOLE_IMPERATIVE = "continuation", "imperative"
# The parts a long task is asked for in turn, each read plural too. Not what a device command or an errand names
# ("next song", "the second floor").
V12_PARTS = frozenset("""
day week month night hour step stage phase part bit chapter section scene act verse stanza episode session lesson
module unit round level room bed course leg stop item question exercise task point paragraph page slide draft version
entry segment movement instalment installment class lecture workout meal dish
""".split())
# The parts that are also a time: after a bare "next" or "last" they say when, not what ("next week I'm ...", "next
# lesson we ...", "last week ..."); with a number or "the" they are a part ("week two", "the next session").
V12_TIME_PARTS = frozenset("day week month night hour session lesson class".split())
# The parts that are also a place or a stay, which directions and bookings go on to ("Continue to the third stop.",
# "Carry on to the second room.", "... to the second night"): a part is gone on "to" only when it is none of these
# ("Continue to week four." asks).
V12_PLACE_PARTS = frozenset("stop room bed level leg night hour".split())
_PARTS_V12 = "(?:" + "|".join(sorted(V12_PARTS, key=lambda w: (-len(w), w))) + ")s?"
_ORDINAL_V12 = (r"(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|eleventh|twelfth|"
                r"\d+(?:st|nd|rd|th))")
_COUNT_V12 = r"(?:two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|\d+)"
_NUMBER_V12 = r"(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|\d+|ii|iii|iv|vi|vii|viii|ix)"
# The parts a task has once, which "the" names without an ordinal: "Now the conclusion, please.", "Do the rest.".
V12_ONE_PARTS = frozenset("conclusion ending epilogue finale introduction intro chorus outro prologue climax summary "
                          "recap wrap-up sign-off punchline twist rest".split())
# What of a part may be asked for by name ("day two's menu", "the second bed's crops"): only these, so a predicate
# is never read as one ("The next session's cancelled.", "Next stop's Paris!").
V12_PART_HOLDS = frozenset("""
menu menus plan plans crops stops theme title name list itinerary schedule activities tasks exercises recipe recipes
dishes meals lyrics outline summary events scenes story route workout playlist agenda programme program layout design
colours colors budget timetable homework questions focus goals topics segments points ideas options ending opening
intro songs games sessions lessons steps
""".split())
# A part, read on the plain text: "the second bed", "first day", "the second one", "the next room", "the last two
# chapters", "the next one", "next scene", "another round", "last chapter", "day two", "chapter 3", "the
# conclusion"; with what of it is asked for, "day two's menu", or whose part it is, "the second leg of the trip".
_PART_REF_V12 = re.compile(
    r"\b(?:(?:the\s+)?" + _ORDINAL_V12 + r"\s+(?:[a-z-]+\s+)?(?:" + _PARTS_V12 + r"|ones?)\b"
    r"|the\s+(?:next|following|last|final|remaining|other|opening|closing)\s+(?:(?:" + _NUMBER_V12 + r"|few)\s+)?"
    r"(?:[a-z-]+\s+)?(?:" + _PARTS_V12 + r"|ones?)\b"
    r"|the\s+next\s+(?:" + _NUMBER_V12 + r"|few)\b"
    r"|(?:next|another|one\s+more|last|final)\s+(?!(?:" + "|".join(sorted(V12_TIME_PARTS)) + r")s?\b)" + _PARTS_V12
    + r"\b|(?:next|another)\s+(?:" + "|".join(sorted(V12_TIME_PARTS)) + r")(?=\W*(?:please|pls|plz)\b)"
    r"|the\s+(?:" + "|".join(sorted(V12_ONE_PARTS, key=lambda w: (-len(w), w))) + r")\b"
    r"|" + _PARTS_V12 + r"\s+" + _NUMBER_V12 + r"\b)"
    r"(?:'s\s+(?:" + "|".join(sorted(V12_PART_HOLDS)) + r")\b)?"
    r"(?:\s+of\s+(?:the|this|that)\s+[a-z-]+(?:\s+[a-z-]+)?(?=\s*[,:;.!?—–-]|\s*$))?")
# A part that names its place in the task: a number or an ordinal ("day two", "the second bed", "the next three");
# "the next chapter", "the conclusion" and "the last day" do not ("Now the last day of the trip." is a story told).
_NUMBERED_V12 = re.compile(r"^(?:the\s+)?" + _ORDINAL_V12 + r"\b|\b" + _PARTS_V12 + r"\s+" + _NUMBER_V12
                           + r"\b|^the\s+(?:next|following|remaining|other)\s+(?:" + _COUNT_V12 + r"|few)\b")
# The words a user puts first, about the answer before or to begin: "Great job, now ...", "Okay so ...", "pls",
# "Hmm, ...". Not "Actually", which opens a correction of the user's own facts ("Actually, make that the 12th").
_FIRST_WORDS_V12 = (r"(?:(?:great|good|nice)\s+(?:job|work|one|stuff)|well\s+done|love\s+it|looks\s+(?:good|great)"
                    r"|sounds\s+(?:good|great)|that'?s\s+(?:great|perfect|lovely|good|brilliant|fantastic|wonderful"
                    r"|amazing|it)|ok|okay|alright|all\s+right|right|great|perfect|lovely|brilliant|excellent|nice"
                    r"|cool|awesome|fantastic|wonderful|super|good|fine|sure|yes|yeah|yep|thanks|thank\s+you|cheers"
                    r"|please|pls|plz|hmm|hm|umm|um|uh|ah|oh|well|anyway|anyways)")
# What may stand before a part, one at a time, each with what separates it: a phrase of going on to it, or a word
# a user puts first ("Great, now ...", "Okay so ..."). Every lead is a cue but those in `_NOT_CUES_V12`. Not the
# idioms of a life moving on ("Time for round two!", "Back to day one.").
_CUE_LEAD_V12 = re.compile(
    r"(?P<lead>on\s+to|onto|onwards?\s+to|on\s+we\s+go|moving\s+on\s+to|move\s+on\s+to|up\s+next|"
    r"next\s+up|first\s+things\s+first|back\s+to|time\s+for|over\s+to|"
    r"let'?s\s+(?:do|have|see|hear|try|tackle|plan|write|move\s+on\s+to|move\s+to|go\s+on\s+to|go\s+to|"
    r"start\s+(?:with|on)|begin\s+(?:with|on)|kick\s+off\s+with|look\s+at|get\s+to|get\s+on\s+with|carry\s+on\s+with|"
    r"continue\s+with)|"
    r"(?:start|begin)\s+(?:with|on)|kick\s+off\s+with|starting\s+with|beginning\s+with|gimme|give\s+me|show\s+me|"
    r"(?:carry\s+on|continue|keep\s+(?:on\s+)?going|keep\s+it\s+going|go\s+on|press\s+on|proceed|resume|move\s+on)"
    r"(?:\s+(?:with|to|on\s+to|onto))?|"
    r"(?:do\s+)?(?:the\s+)?same\s+(?:again\s+|thing\s+|format\s+|style\s+)?(?:for|with)"
    r"|repeat(?:\s+(?:that|this|it))?\s+for|(?:now|then|next|and)\s+for|for|do|"
    + _FIRST_WORDS_V12 + r"|so|and|also|just|now|then|next|first|finally|lastly|after\s+that|this\s+time)"
    r"\b[\s,!.:;—–-]*")
# Leads that put a part first without asking for it: "For day two, ..." and "Back to chapter one: ..." need an
# instruction or a spec after them, and a hesitation ("Oh, day two!") or an idiom of a life moving on ("Time for
# round two!", "Back to day one.") is no cue either.
_NOT_CUES_V12 = frozenset(["for", "and", "so", "also", "just", "hmm", "hm", "um", "umm", "uh", "ah", "oh", "well",
                           "anyway", "anyways", "back to", "time for", "over to"])
# The cue leads that point onward like an idiom ("On to the next chapter!", "Onwards to the next one!"): a part that
# does not name its place ends a request behind any other cue ("Now the next one."), not behind these alone.
_ONWARD_V12 = re.compile(r"on\s+to|onto|onwards?\s+to|on\s+we\s+go|moving\s+on\s+to|move\s+on\s+to|up\s+next"
                         r"|next\s+up|first\s+things\s+first")
# The leads that ask for the part, where the others only point to it: behind one of these a part ends a request
# whatever it is ("Do the next one.", "Start with the first room.", "Carry on with day three."). Not "same for" or
# "now for", which a story says too ("It rained on day one. Same for day two.", "Survived week one. Now for week
# two!"), and nothing that goes "to" a part, which is a way somewhere ("Then carry on to the last stop.").
_ASKING_V12 = re.compile(r"(?:let'?s|start|begin|kick|gimme|give|show|do|repeat|(?:carry\s+on|continue|keep\s+(?:on\s+)?"
                         r"going|keep\s+it\s+going|go\s+on|press\s+on|proceed|resume)\s+(?:with|to|on\s+to|onto))\b")
# The leads that go on "to" a part: read only before a part that is neither a place nor a time (`V12_PLACE_PARTS`,
# `V12_TIME_PARTS`).
_GOING_TO_V12 = re.compile(r".*\b(?:to|onto)$")
# What may follow a part and is a cue: "Day two now", "Session two next", "Lesson one first", "Week three, please".
# Not "thanks": "Second week, thanks!" answers a question about the user's week.
_CUE_TAIL_V12 = re.compile(r"(?:[\s,]*\b(?:now|next|then|first|please|pls|plz|too|as\s+well|again)\b)*")
# What a sentence goes on to after a part when it is a statement: someone does something. A part is never read
# beside one.
_STATEMENT_V12 = re.compile(
    r"(?:i|i'm|i've|i'd|i'll|we|we're|we've|we'd|we'll|he|he's|she|she's|they|they're|they've|it|it's|there|"
    r"there's|that's|this\s+is|my|our|his|her|their|you|you're|you've|you'll|everyone|everybody|someone|nobody)\b")
# What a piece of work keeps from part to part, which a day does not ("the same weather", "the same routine").
_KEPT_V12 = (r"(?:format|style|structure|layout|length|tone|voice|characters|rhyme(?:\s+scheme)?|metre|meter|theme"
             r"|way|vein|shape)")
# How the task is to go on from the part before, said with a phrase of continuing that points back at the task:
# "picking up where ...", "building on ...", "starting from wherever day one finished", "using up anything left
# over", "chosen to go well with ...", "in the same style". Never a participle that tells how the user's day goes
# ("Day five now, with a cold.", "Week two now, focusing on sleep.", "Day two, starting to feel better.").
_GOING_ON_V12 = re.compile(
    r"(?:starting|beginning)\s+(?:from\s+(?:where|wherever|the\s+end\s+of)|exactly\s+where|right\s+where|where)\b"
    r"|picking\s+(?:up|it\s+up)\s+(?:where|right\s+where|exactly\s+where|the\s+thread|from\s+where"
    r"|from\s+wherever|from\s+the\s+end\s+of)\b"
    r"|building\s+on\s+(?:what|" + _PART_REF_V12.pattern + r"|the\s+(?:previous|last|first|earlier)\b)"
    r"|carrying\s+on\s+(?:from\s+where|from\s+wherever|where)\b|continuing\s+(?:from\s+where|from\s+wherever|where"
    r"|on\s+from)\b|(?:following|flowing)\s+on\s+from\b|using\s+up\s+(?:anything|everything|whatever|what)\b"
    r"|(?:keeping|with|in)\s+the\s+same\s+" + _KEPT_V12 + r"\b|(?:the\s+)?same\s+" + _KEPT_V12 + r"\b"
    r"|(?:chosen|picked|designed|themed|centred|centered|based)\s+(?:to|on|around)\b"
    r"|from\s+(?:where|wherever|the\s+end\s+of)\b"
    r"|(?:where|wherever)\s+(?:you|it|the\s+last|that|this)\s+(?:left\s+off|stopped|ended|finished|paused)\b"
    r"|linking\s+back\b|mirroring\b|echoing\b"
    # What a piece of writing gets that a day does not: "with a twist", "with more detail".
    r"|with\s+(?:a|an|more|less|some|no)\s+(?:plot\s+)?(?:twist|twists|cliffhanger|surprise\s+ending|happy\s+ending"
    r"|rhyme|rhymes|moral|punchline|dialogue|description|detail|details|humour|humor|suspense|imagery)\b")
# A courtesy after a part asks for it ("Day two, if you please."), as "please" does: only one that ends the sentence
# ("Day two, if you can believe it, was worse." is news), and never thanks, which closes a remark ("Week two: a bit
# rough, thanks!", "Day two, cheers!").
_POLITE_TAIL_V12 = re.compile(r"(?:please|pls|plz|if\s+you\s+(?:can|could|would|please|don't\s+mind)|if\s+possible"
                              r"|when\s+you(?:'re|\s+are)\s+ready|when\s+you\s+can)\W*$")
# A "please" at the end of the sentence, wherever the part stood: "Day three in the same format, please."
_ENDS_POLITE_V12 = re.compile(r"\b(?:please|pls|plz)\W*$")
# An instruction after a part ("Day three: give it a name ...", "..., start by recapping ..."): a verb of making or
# going on, not used as a noun ("Day two, plan was to hike" is a statement). The verbs of a to-do list are not
# here ("Next step: call the bank.", "Day one: pick up the keys." are the user's plans), and a verb a to-do list
# shares is read only in the form that shapes the answer: "start by ...", "end with a ...", "keep it short", "make it
# rhyme", "use the same ...", "give it a name" -- never "start the new job", "make sure the car is charged", "keep to
# the coast road", "give notice".
_INSTRUCTION_V12 = re.compile(
    r"(?:let'?s\s+)?(?:(?:list|name|choose|describe|suggest|recap|explain|summari[sz]e|draft|compose|create|design"
    r"|come\s+up\s+with|think\s+(?:of|up)|jot\s+down|draw\s+up|sketch|map\s+out|outline|expand|title|shorten"
    r"|lengthen|carry\s+on|keep\s+going)\b"
    r"|write\b(?!\s+(?:to|back|in|off)\b)|include\s+(?:a|an|the|some|at\s+least|exactly|" + _NUMBER_V12 + r")\b"
    r"|(?:start|begin)\s+(?:by|with\s+(?:a|an|one|" + _COUNT_V12 + r"))\b"
    r"|(?:end|finish)\s+(?:it|them|by|with\s+(?:a|an|one|" + _COUNT_V12 + r"))\b"
    r"|keep\s+(?:it|them|things|each|every|the\s+(?:same|tone|format|style|length|structure))\b"
    r"|make\s+(?:it|them|each|every|the\s+(?:next|same|ending|opening|tone|style))\b"
    r"|use\s+(?:the\s+same|a\s+different|more|less|fewer|only|just|exactly)\b|add\s+(?:a|an|another|some|more|"
    + _NUMBER_V12 + r")\b|build\s+(?:on|from)\b|follow\s+(?:on\s+from|the\s+same)\b|continue\s+(?:with|from|where"
    r"|the)\b|give\s+(?:it|them|me|us|each|every|this|that|the\s+[\w'-]+(?:\s+[\w'-]+)?\s+(?:a|an))\b)"
    r"(?!\s+(?:is|are|was|were|has|had|will|would|can|could|went|came|got|seems|seemed)\b)(?!'s\b)")
# What the part is to hold, said as a noun phrase that is plainly a request: with a layout, a name or title to be
# made, or a courtesy ("a short title on the first line, then exactly three events, one per line", "a name and three
# stops", "three stops, please"). "More rain.", "Another flat tyre.", "Something strange happened.", "A total
# washout.", "Two flat tyres and a missed ferry." and "Exactly 10,000 steps." are the user's day.
_SPEC_V12 = re.compile(r"(?:a|an|one|some|a\s+few|a\s+couple\s+of|around|about|roughly|exactly|another|more"
                       r"|the\s+same|same|something|anything|no\s+more\s+than|up\s+to|at\s+least|at\s+most|"
                       + _NUMBER_V12 + r")\b")
_SPEC_TASK_V12 = re.compile(r"\b(?:a|an|one)\s+(?:short\s+|catchy\s+|new\s+|working\s+)?(?:name|title|heading|headline"
                            r"|tagline|slogan)\b|\b(?:please|pls|plz)\W*$")
_LAYOUT_V12 = re.compile(
    r"\bone\s+(?:per|a|each|to\s+a)\s+line\b|\bon\s+(?:the\s+)?(?:first|second|third|next|last|top|bottom|separate|new"
    r"|its\s+own|their\s+own|one)\s+lines?\b|\bon\s+separate\s+lines\b|\bnumbered\b"
    r"|\bas\s+a\s+(?:numbered\s+|bulleted\s+|bullet\s+point\s+)?list\b|\bbullet(?:ed)?\s+points?\b|\bline\s+by\s+line\b"
    r"|\bin\s+a\s+table\b")
_COUNTED_V12 = re.compile(r"\b(?:exactly\s+)?(?:" + _NUMBER_V12 + r")\s+(?:[a-z-]+\s+){0,2}?[a-z]+s\b")
# The layout of an answer set out line by line, which no day has ("a short name on the first line, then three stops,
# one per line"): a spec with it needs no cue.
_LINES_V12 = re.compile(r"\bone\s+(?:per|a|each|to\s+a)\s+line\b|\bon\s+(?:the\s+)?(?:first|second|third|next|last|top"
                        r"|bottom|separate|new|its\s+own|their\s+own)\s+lines?\b|\bline\s+by\s+line\b")
# An instruction to go on, and what may follow it: nothing, a courtesy, what to go on with, where from, how.
_GO_ON_V12 = re.compile(
    r"(?P<verb>carry\s+on|keep\s+(?:on\s+)?going|keep\s+it\s+going|continue|press\s+on|proceed|resume|go\s+on"
    r"|do\s+the\s+next(?:\s+(?:one|bit|part|few))?|move\s+on\s+to\s+the\s+next(?:\s+one)?|(?:on\s+)?to\s+the\s+next"
    r"(?:\s+one)?|onto\s+the\s+next(?:\s+one)?|(?:the\s+)?next\s+one|next\s+" + _COUNT_V12 + r"|next|onwards?"
    r"|on\s+we\s+go)\b")
# The instructions that are also a remark on their own ("Go on, then!", "Onwards and upwards!", "Proceed with
# caution."): read only with "please" or a piece of writing to go on with ("Go on with the story.").
_GO_ON_REMARKS_V12 = re.compile(r"(?:go\s+on|press\s+on|proceed|resume|onwards?|on\s+we\s+go)")
# The ones that only count on ("Next!", "On to the next one!"): read only with "please". "One more, please!" and
# "Another one, please!" are said at a bar, and are not read at all.
_GO_ON_COUNTS_V12 = re.compile(r"(?:next|next\s+" + _COUNT_V12 + r"|(?:on\s+)?to\s+the\s+next(?:\s+one)?"
                               r"|onto\s+the\s+next(?:\s+one)?)")
# What around a cue that rests on its cue words alone ("Week three now.", "Keep going!") is a remark on the answer
# before -- thanks and praise, nothing told -- so the cue still asks: "Lovely, thanks! Day two now." The cue beside
# anything else is the user's news ("Week three now. Still no reply from the council.", "It was lovely. Day two
# now."), read as v1.1 reads it.
_REMARK_V12 = re.compile(
    r"(?:\W*(?:thanks|thank\s+you(?:\s+(?:so|very)\s+much)?|cheers|ta|great|perfect|lovely|brilliant|nice|cool|awesome"
    r"|wonderful|fantastic|excellent|amazing|superb|super|ok|okay|alright|all\s+right|right|fine|sure|yes|yeah|yep|good"
    r"|(?:great|good|nice)\s+(?:job|work|one|stuff)|well\s+done|spot\s+on|love\s+(?:it|this|that)"
    r"|(?:that'?s|this\s+is)\s+(?:great|perfect|lovely|brilliant|fantastic|wonderful|amazing|excellent|good|nice"
    r"|spot\s+on)|(?:great|lovely|nice|good|brilliant|perfect)\s+(?:story|poem|list|plan|answer|chapter|scene|verse"
    r"|idea|ideas|draft|menu|itinerary)))+\W*")
_GO_ON_LEAD_V12 = re.compile(r"(?:" + _FIRST_WORDS_V12 + r"|so|and|just|now|then|let'?s)\b[\s,!.:;—–-]*")
# What to go on with: a piece of writing the task is making ("... with the story", "... the list", "... it"),
# ending the sentence or followed by how to go on. Not "the programme" or "the plan" ("Continue the programme for
# six more weeks, the physio said."), not "with caution", and never "to" somewhere ("Continue to the third stop.").
_GO_ON_TASK_V12 = re.compile(
    r"(?:(?:with|on\s+with)\s+)?(?:the|this|that|your|our)\s+(?:story|list|poem|song|text|draft|outline|series|sequence"
    r"|piece|essay|script|article|letter|speech|chapter|scene|tale|saga|answer|explanation|translation|code|function"
    r"|writing|plot|lyrics|rhyme)\b")
_GO_ON_OBJECT_V12 = re.compile(_GO_ON_TASK_V12.pattern + r"|(?:with|on\s+with)\s+(?:it|that|this|them)\b"
                               r"|(?:with\s+)?(?:it|them|writing|the\s+rest)\b")
# The words an imperative of making may stand behind, one at a time: a word a user puts first, or a lead that
# sequences (`_SEQUENCE_V12`), which makes a list, a words-only verb or a shaping of the answer a step of a task.
_IMP_LEAD_V12 = re.compile(
    r"(?P<lead>" + _FIRST_WORDS_V12 + r"|so|and|also|just|now\s+let'?s|let'?s|now|then|next|first|finally|lastly"
    r"|after\s+that|this\s+time|to\s+(?:start|begin|finish|end))\b[\s,!.:;—–-]*")
_SEQUENCE_V12 = frozenset({"now", "then", "next", "first", "finally", "lastly", "after that", "this time", "to start",
                           "to begin", "to finish", "to end", "now let's", "now lets"})
# Naming a thing of the task: "give it a short name", "give each session a theme", "give me a title for ...". Not
# a colour or a label, which a home has too ("Finally, give the hallway a new colour.").
_NAMING_V12 = (r"(?:name|title|heading|headline|nickname|theme|caption|tagline|slogan|motto|subtitle|codename"
               r"|catchphrase)")
_GIVE_NAME_V12 = re.compile(
    r"give\s+(?!(?:me|us)\b)(?:[\w'-]+\s+){1,5}?(?:a|an|one|its\s+own|their\s+own|new)\s+(?:[\w-]+\s+){0,3}?"
    + _NAMING_V12 + r"s?\b"
    r"|give\s+(?:me|us)\s+(?:a|an|one|some|a\s+few|" + _NUMBER_V12 + r")\s+(?:[\w-]+\s+){0,2}?" + _NAMING_V12
    + r"s?\s+for\b"
    # A part of the task given a name in quotes: "Call the first room 'The Pantry'." ("Call it 'a learning
    # experience'." is a remark; "Call it a day." and "Call me Sam." quote nothing.)
    r"|call\s+(?:each\s+" + _PARTS_V12 + r"|" + _PART_REF_V12.pattern + r")\s+[\"'“]")
# Asking for a name for a thing of the task: "Come up with a name for it.", "Think of a title for the second room."
# A name for anything else ("... for a goldfish") is a request of its own, not a step.
_NAME_FOR_V12 = re.compile(
    r"(?:come\s+up\s+with|think\s+(?:of|up)|dream\s+up|suggest|pick|choose|invent)\s+(?:a|an|one|some|a\s+few|"
    + _NUMBER_V12 + r")\s+(?:[\w-]+\s+){0,2}?" + _NAMING_V12 + r"s?\s+for\s+(?:it|them|this|that|each\b|every\b|"
    + _PART_REF_V12.pattern + r")")
_LIST_NAME_V12 = re.compile(r"(?:list|name)\s+(?:out\s+)?(?:exactly\s+|just\s+|only\s+|at\s+least\s+|up\s+to\s+)?"
                            r"(?:the|a|an|some|a\s+few|all|each|every|another|more|them|these|those|it|"
                            + _NUMBER_V12 + r")\b")
# The verbs that only ever make words or ideas, read with a mark of a longer task in their own clause ("Lovely, now
# write chapter two in the same style.") or, with an object, behind a lead that sequences ("Next, sketch out the
# plot.", "Great, now summarise it."); never as a noun ("Change of plan: ...").
_CRAFT_V12 = re.compile(
    r"(?:write(?!\s+(?:to|back|in|off)\b)|draft|compose|sketch(?:\s+out)?|outline|describe|create|design|invent"
    r"|devise|come\s+up\s+with|think\s+(?:of|up)|dream\s+up|jot\s+down|brainstorm|draw\s+up|map\s+out|flesh\s+out"
    r"|put\s+together|title|rename|rewrite|expand|summari[sz]e|explain|translate|suggest|recap)\b(?!\s+of\b)(?=\s+\S)")
_CRAFT_OBJECT_V12 = re.compile(_CRAFT_V12.pattern + r"\s+(?:up\s+|out\s+|down\s+)?(?:a|an|the|some|another|each|every"
                               r"|it|them|this|" + _NUMBER_V12 + r")\b")
# What a lead that sequences makes a step of a task without a mark: shaping the answer ("Next, make it funnier.",
# "Finally, make it rhyme.", "Next, give it a twist.") -- never what the user does ("Next, use the same password.",
# "Then keep it under 50 quid.").
_OUTPUT_V12 = re.compile(
    r"make\s+(?:it|them)\s+(?:(?:a\s+(?:bit|little|lot)|much|even|slightly)\s+)?(?:funnier|shorter|longer|darker"
    r"|lighter|simpler|sadder|happier|scarier|punchier|snappier|catchier|clearer|tighter|sillier|rhyme|more\s+[a-z]+"
    r"|less\s+[a-z]+)\b|give\s+(?:it|them)\s+(?:a|an)\s+(?:(?:[a-z-]+\s+)?(?:twist|ending|title|name|moral|punchline"
    r"|refrain|chorus|heading|cliffhanger))\b|end\s+(?:it|them)\s+(?:with|on)\s+(?:a|an)\b")
# What makes a making verb a step of a longer task, besides a part (`_PART_REF_V12`) and a layout (`_LAYOUT_V12`):
# "the next ...", each of the parts ("each session"), and for a list, "N more".
_NEXT_V12 = re.compile(r"\bthe\s+(?:next|following)\b")
_EACH_V12 = re.compile(r"\beach\s+" + _PARTS_V12 + r"\b")
_MORE_V12 = re.compile(r"\b(?:" + _NUMBER_V12 + r"|a\s+few|a\s+couple(?:\s+of)?|some)\s+more\b")


def _plain_v12(text: str) -> str:
    """``text`` lower-cased with straight apostrophes and single spaces, which every expression above reads."""
    return " ".join(_plain(text).split())


def _rest_v12(rest: str) -> str | None:
    """What ``rest``, the words after a part, says: ``instruction`` (`_INSTRUCTION_V12`), ``spec`` (what the part
    is to hold), ``going-on`` (how to go on: `_GOING_ON_V12`) or ``polite``; None for anything else -- a statement
    above all. A leading "and" or "then" is read past ("..., and give it a name")."""
    rest = re.sub(r"^(?:and|then|also|but|plus)\s+", "", rest.strip())
    if not rest or _STATEMENT_V12.match(rest):
        return None
    if _INSTRUCTION_V12.match(rest):
        return "instruction"
    if _SPEC_V12.match(rest) and (_LAYOUT_V12.search(rest) or _SPEC_TASK_V12.search(rest)):
        return "spec"
    if _GOING_ON_V12.match(rest):
        return "going-on"
    if _POLITE_TAIL_V12.match(rest):
        return "polite"
    return None


def _continuation_v12(piece: str) -> tuple[str | None, bool]:
    """`continuation_v12`'s reading of one sentence, and whether it rests on cue words alone (a part that names its
    place, a cue word beside it, and nothing else: "Week three now."), which `task_cue_v12` reads only beside
    remarks.

    A question is never read: one about the user's own plans asks the memory ("Can we continue with the payments
    next month?"). The part is found after its leads (`_CUE_LEAD_V12`), each tried only where no part starts, so
    "next scene" is a part and "next week" a lead before none. Then come its cue words (`_CUE_TAIL_V12`) and the
    end, or what follows it (`_rest_v12`): an instruction or a courtesy makes the sentence a request, and with a cue
    beside the part so does a phrase of going on, a spec after a separator, or a "please" among the cue words before
    a modifier ("Day two, with the same weather." is the user's day). Ending at the part, it is one with a courtesy
    or behind a lead that asks (`_ASKING_V12`); or with any cue, for a part that names its place (`_NUMBERED_V12`:
    "Week three now."), or with a cue that is no idiom (`_ONWARD_V12`), for the next one ("Now the next one." asks,
    "On to the next chapter!", "Now the finale!" and "Now the last day of the trip." are remarks)."""
    if is_question(piece):
        return None, False
    s = _plain_v12(piece)
    pos, cue, plain, asking, going_to = 0, False, False, False, False
    for _ in range(8):
        part = _PART_REF_V12.match(s, pos)
        if part:
            break
        lead = _CUE_LEAD_V12.match(s, pos)
        if not lead:
            return _go_on_v12(s)
        word = " ".join(lead.group("lead").split())
        cue = cue or word not in _NOT_CUES_V12
        plain = plain or (word not in _NOT_CUES_V12 and not _ONWARD_V12.fullmatch(word))
        asking = asking or bool(_ASKING_V12.match(word))
        going_to = going_to or bool(_GOING_TO_V12.match(word))
        pos = lead.end()
    else:
        return None, False
    text = part.group(0)
    cue = cue or bool(re.match(r"(?:the\s+)?(?:next|following)\b", text)) or bool(_ENDS_POLITE_V12.search(s))
    tail = _CUE_TAIL_V12.match(s, part.end())
    cue = cue or bool(tail.group(0).strip(" ,"))
    rest = s[tail.end():]
    if not re.search(r"[a-z0-9]", rest):
        # Nothing but punctuation or an emoji after the part and its cue words: the sentence ends there.
        if going_to and any(w.removesuffix("s") in V12_PLACE_PARTS for w in words(text)):
            # A way somewhere ("Then carry on to the last stop.", "Keep going to level 3.", "Move on to the next
            # stop.") or a stay ("... to the second night"), never a part of the task -- unless the sentence goes
            # on to how ("On to the next room, picking up where the work on the first one finished.").
            return None, False
        if _ENDS_POLITE_V12.search(s) or asking:
            return "part", False
        # The bare reading needs a cue that is no idiom of a life moving on: "Day two now." and "Next, chapter
        # three." ask; "On to week three of the new job!" and "Moving on to day two of the trip." tell.
        plain = plain or bool(tail.group(0).strip(" ,"))
        if _NUMBERED_V12.search(text):
            return ("part", True) if plain else (None, False)
        # Behind a plain cue only the next one is asked for: "Now the finale!" may be said of anything.
        upcoming = bool(re.match(r"(?:the\s+)?(?:next|following)\b", text))
        return ("part", True) if plain and upcoming else (None, False)
    sep = re.match(r"\s*(?:[,:;(]|—|–|-{1,2}(?=\s)|\.\.\.|…)?\s*", rest)
    after = rest[sep.end():]
    said = _rest_v12(after)
    if said in ("instruction", "polite"):
        return "part", False
    # How to go on needs a cue beside the part: "Week two, building on week one." describes a course.
    if said == "going-on" and cue:
        return "part", False
    if said == "spec" and sep.group(0).strip() and (cue or _LINES_V12.search(after)):
        return "part", False
    # A "please" among the cue words carries what modifies the request ("Week 4 next please, with a bit more
    # running.", "Chapter three, please, picking up from the cliffhanger."), not a clause of its own ("Next week,
    # please don't book anything.").
    if re.search(r"\b(?:please|pls|plz)\b", tail.group(0)) and re.match(
            r"(?:with|in|on|about|for|from|using|keeping|picking|building|following|carrying|continuing|starting|but"
            r"|only|just|a|an|the\s+same)\b", after.strip()):
        return "part", False
    return None, False


def continuation_v12(piece: str) -> str | None:
    """Row A41 v1.2's first shape on one sentence: ``part`` when a part of a long task heads it as a request for it
    (see the section and `_continuation_v12`), ``go-on`` when it is an instruction to go on and nothing else
    (`_go_on_v12`), else None."""
    return _continuation_v12(piece)[0]


def _go_on_v12(s: str) -> tuple[str | None, bool]:
    """``go-on`` when the plain sentence ``s`` is an instruction to go on (`_GO_ON_V12`) after the words a user
    puts first, with nothing after it (cue words alone: the flag is True), or only a courtesy, what to go on with
    (`_GO_ON_OBJECT_V12`), or how (`_rest_v12`); a remark-like one (`_GO_ON_REMARKS_V12`) only with "please"
    ("Next, please.", never "Next!" nor "Next, sketch out the plot.", an imperative read as one)."""
    pos = 0
    for _ in range(6):
        lead = _GO_ON_LEAD_V12.match(s, pos)
        if not lead or lead.end() == pos:
            break
        pos = lead.end()
    m = _GO_ON_V12.match(s, pos)
    if not m:
        return None, False
    rest = s[m.end():].strip(" ,")
    verb = " ".join(m.group("verb").split())
    counts, remark = bool(_GO_ON_COUNTS_V12.fullmatch(verb)), bool(_GO_ON_REMARKS_V12.fullmatch(verb))
    if not re.search(r"[a-z0-9]", rest):
        return (None, False) if counts or remark else ("go-on", True)
    # A remark asks only with "please" ("Next, please."); an instruction to go on, with thanks as well.
    if re.fullmatch(r"(?:please|pls|plz)\W*" if counts or remark else r"(?:please|pls|plz|thanks|thank\s+you)\W*", rest):
        return "go-on", False
    if counts:
        # Never with more after it: "Next, sketch out the plot." is an imperative, read as one.
        return None, False
    if remark:
        # Only with a piece of writing: "Go on with the story.", never "Proceed with caution.".
        task = _GO_ON_TASK_V12.match(rest)
        return ("go-on", False) if task and not re.search(r"[a-z0-9]", rest[task.end():].replace("please", "")) \
            else (None, False)
    target = _PART_REF_V12.match(rest) or _GO_ON_OBJECT_V12.match(rest)
    if target:
        # What to go on with ends the sentence, or is followed by how to go on or a courtesy ("Carry on with the
        # story from where you stopped."); "Continue the programme for six more weeks, the physio said." is news.
        after = rest[target.end():].strip(" ,")
        if not re.search(r"[a-z0-9]", after) or re.fullmatch(r"(?:please|pls|plz|thanks|thank\s+you)\W*", after) \
                or _rest_v12(after) in ("going-on", "polite"):
            return "go-on", False
        return None, False
    return ("go-on", False) if _rest_v12(rest) in ("going-on", "instruction") else (None, False)


def imperative_v12(piece: str) -> str | None:
    """Row A41 v1.2's second shape on one sentence: ``name`` ("give X a name", "come up with a name for it"),
    ``list`` ("list ...", "name three ...") or ``make`` when an imperative of making, after the words a user puts
    first (`_IMP_LEAD_V12`), is a step of a longer task. Never a question ("Do I need another jab?").

    Naming a thing of the task always; listing or naming with a mark of a task in its own clause (a part, "the
    next", "each <part>", a layout), "N more" or a count, and a list behind a lead that sequences too; a verb that
    only makes words (`_CRAFT_V12`) with a mark, or with an object behind such a lead; and behind such a lead, a
    shaping of the answer (`_OUTPUT_V12`). An edit ("Add a fourth stop.") is never read: the same words update the
    user's own plans, lists and meals ("Add a second night.", "Change the second course to fish.")."""
    if is_question(piece):
        return None
    s = _plain_v12(piece)
    pos, sequenced = 0, False
    for _ in range(6):
        lead = _IMP_LEAD_V12.match(s, pos)
        if not lead or lead.end() == pos:
            break
        sequenced = sequenced or " ".join(lead.group("lead").split()) in _SEQUENCE_V12
        pos = lead.end()
    head = s[pos:]
    if _GIVE_NAME_V12.match(head) or _NAME_FOR_V12.match(head):
        return "name"
    # The mark is read in the verb's own clause ("Change of plan: two more guests are coming." marks nothing), and
    # a part a task has once ("the rest", "the twist") marks a cue, not an errand ("Then make the rest of the
    # payment on Friday.").
    clause = re.split(r"[:;]|\s[—–-]\s", head, maxsplit=1)[0]
    part = _PART_REF_V12.search(clause)
    once = bool(part) and part.group(0).split()[:2] in [["the", w] for w in V12_ONE_PARTS]
    marked = (bool(part) and not once) or any(p.search(clause) for p in (_NEXT_V12, _EACH_V12, _LAYOUT_V12))
    counted = bool(_COUNTED_V12.search(clause) or _MORE_V12.search(clause))
    listing = _LIST_NAME_V12.match(head)
    # A list behind a lead that sequences is a step ("Next, list them one per line."); naming one thing is not
    # ("Next, name the boat.").
    if listing and (marked or counted or (sequenced and head.startswith("list"))):
        return "list"
    if (_CRAFT_V12.match(head) and (marked or _MORE_V12.search(clause))) or (_CRAFT_OBJECT_V12.match(head) and sequenced):
        return "make"
    return "make" if sequenced and _OUTPUT_V12.match(head) else None


def _remark_v12(piece: str) -> bool:
    """Is ``piece`` only a remark on the answer before ("Lovely, thanks!", "Great job!", `_REMARK_V12`)?"""
    return bool(_REMARK_V12.fullmatch(_plain_v12(piece)))


def task_cue_v12(text: str, pieces: list[str] | None = None) -> str | None:
    """Row A41 v1.2's detector: the reading that fires on a sentence of the message (`continuation_v12`, then
    `imperative_v12`), or None -- None whenever the message has what a turn about the user's own life has
    (`about_life_v11`, v1.1's guard, read on the whole message). A cue that rests on its cue words alone is read
    only when every other sentence is a remark (`_remark_v12`): "Week three now. Still no reply from the council."
    is news."""
    if about_life_v11(text):
        return None
    pieces = split_sentences(text) if pieces is None else list(pieces)
    for i, piece in enumerate(pieces):
        cue, bare = _continuation_v12(piece)
        if cue and bare and not all(_remark_v12(p) for j, p in enumerate(pieces) if j != i):
            cue = None
        cue = cue or imperative_v12(piece)
        if cue:
            return cue
    return None


def whole_turn_plan_v12(text: str, pieces: list[str] | None = None, wheres: list[str] | None = None) -> dict:
    """Row A41 v1.2: v1.1's plan (`whole_turn_plan_v11`), and a message v1.1 does not read whole that
    `task_cue_v12` fires on goes to the chat route whole. Returns v1.1's keys, with ``rule`` "v1.2", and one
    more: ``cue``, the reading that fired (``part``, ``go-on``, ``name``, ``list`` or ``make``; None when v1.1's
    plan stands). ``why`` is `WHOLE_CONTINUATION` or `WHOLE_IMPERATIVE`.

    A single piece decision 18 already sends to the chat route is left there, as v1.1 leaves it: the same route
    either way. A message the shapes read whole tells what v1 would tell inside a task (`tellable_in_task`).
    Every other message is v1.1's plan, key for key."""
    text = str(text)
    pieces = split_sentences(text) if pieces is None else list(pieces)
    wheres = [route(p) for p in pieces] if wheres is None else list(wheres)
    plan = whole_turn_plan_v11(text, pieces, wheres)
    base = {"rule": WHOLE_TURN_V12}
    single_chat = len(pieces) == 1 and wheres[0] == CHAT
    cue = None if plan["whole"] or single_chat else task_cue_v12(text, pieces)
    if cue is None:
        return {**plan, **base, "cue": None}
    why = WHOLE_CONTINUATION if cue in ("part", "go-on") else WHOLE_IMPERATIVE
    tell = [i for i, (p, w) in enumerate(zip(pieces, wheres)) if tellable_in_task(p, w)]
    return {"whole": True, "why": [why], "tell": tell, "ask": [], **base, "shape": None, "cue": cue}


# Where row A41 v1.2's section of this module starts and ends, each at the start of a line.
_V12_SECTION = ("\n# ----- row A41 v1.2: ", "\ndef _whole_turn_parts_v12(")


def _whole_turn_parts_v12() -> dict:
    """What v1.2 adds to v1.1's fingerprint: its section's source and the value each name it assigns holds now
    (`_section_parts`), as v1.1's are taken."""
    return _section_parts(_V12_SECTION)


# ----- row A41 v1.3: a recall-probe route for memory questions (pre-registered 2026-10-24, A62) ---------------------
# v1.2's rules still leave on the chat route a memory question that is neither first-person nor back-referring: `route`
# sends a detected question to ask only when `about_the_user`, and `whole_turn_plan`'s own ask rescue needs
# `refers_back`, so "What's Bastiaan's mum's first name?" goes to chat. A55's failure hunt made this the top
# recoverable miss (row A62). A textual rule cannot fix it: a bare third-person question is the same surface form as a
# general-knowledge one ("what time is it in tokyo" vs "what time's the mot drop off"), so any such rule is a 100 %
# false positive (A62's grounding, 2026-10-25). v1.3 therefore only MARKS the candidates here, in the text, and leaves
# the decision to the Mind -- `Mind._recall_probe_hit` promotes a marked piece to ask only when the memory actually
# holds something above the ask route's recall floor for it, which is why A1-A3 world questions (no told entry) never
# move. So this pure plan moves no route and changes none of v1.2's keys; it adds two: `probe`, the chat-routed
# detected questions that are not requests, not about the user and do not refer back (the ones the memory could
# rescue), and `deixis`, the subset that also carries a back-reference tell. It calls v1.2's plan and edits nothing of
# it, so v1, v1.1 and v1.2 are byte for byte what they were (`whole_turn_fingerprint`).
_WHOLE_DEIXIS = re.compile(
    r"\bagain\b|\byou (came up with|mentioned|said|gave me|suggested|reckoned|told me)\b|\bthat (you|we|i)\b", re.I)


def whole_turn_plan_v13(text: str, pieces: list[str] | None = None, wheres: list[str] | None = None) -> dict:
    """Row A41 v1.3 (A62): v1.2's plan (`whole_turn_plan_v12`), with two markers added for the Mind's recall probe.

    Returns v1.2's keys, with ``rule`` "v1.3", and two more: ``probe``, the indices of chat-routed question pieces
    that are not requests, not about the user and do not refer back to an earlier piece -- the memory questions
    `route` and v1.2 leave on the chat route, which the memory could rescue to ask; and ``deixis``, the subset of
    ``probe`` that also carries a back-reference tell. This plan moves no route: `Mind._recall_probe_hit` decides,
    per marked piece, whether the memory holds the answer, and only then is the piece asked, so v1.2's
    whole/why/tell/ask are left exactly as they were."""
    text = str(text)
    pieces = split_sentences(text) if pieces is None else list(pieces)
    wheres = [route(p) for p in pieces] if wheres is None else list(wheres)
    plan = whole_turn_plan_v12(text, pieces, wheres)
    probe = [i for i, (p, w) in enumerate(zip(pieces, wheres))
             if w == CHAT and is_question(p) and not is_request(p) and not about_the_user(p)
             and not refers_back(p, pieces[:i], wheres[:i])]
    deixis = [i for i in probe if _WHOLE_DEIXIS.search(pieces[i])]
    return {**plan, "rule": WHOLE_TURN_V13, "probe": probe, "deixis": deixis}


# Where row A41 v1.3's section of this module starts and ends, each at the start of a line.
_V13_SECTION = ("\n# ----- row A41 v1.3: ", "\ndef _whole_turn_parts_v13(")


def _whole_turn_parts_v13() -> dict:
    """What v1.3 adds to v1.2's fingerprint: its section's source and the value each name it assigns holds now
    (`_section_parts`), as v1.2's are taken."""
    return _section_parts(_V13_SECTION)


# ----- row A41 v1.4: v1.3's probe for the simple route (decision 63, 2026-10-26) ----------------------------------------
# Gate (b) of decision 63 (`docs/log/a55-product-dev.json`): the router kept 46 of A55 dev's 98 answerable memory
# questions on the chat route, and only 18 of them were v1.3 candidates. The rest are the two shapes v1.3's text test
# turns away: a memory question written as a request ("remind me where I keep my diving logbook", "could you tell me
# the date of Tugdual's birthday?"), which `is_request` reads as a task, and an informal question with no question mark
# that `is_question` cannot read ("whats my crewmate's surname"). v1.4 marks both as candidates too, about the user or
# not, and leaves the decision where v1.3 leaves it: with the memory. Under the simple route the memory asked is the
# exchange store (`simple.SimpleAnswerer.probe`, the closest exchange's cosine at `SIMPLE_PROBE_FLOOR`), so a world
# question or a task asked of a store that holds nothing like it stays on the chat route. "Remind me to ..." is a task
# (a reminder), not a recall, and is never marked.
_RECALL_REQUEST = re.compile(r"^(?:(?:can|could|would|will) you\s+|please\s+)*(?:remind me|tell me|let me know)\b"
                             r"(?!\s+to\b)|\bdo you (?:remember|recall)\b", re.I)
_LOOSE_LEAD = re.compile(r"^(?:(?:right|ok|okay|so|hey|um+|uh+|oh|ugh|hmm+|sorry|quick one|anyway)\b[\s,!.-]*)+",
                         re.I)
_LOOSE_FIRST = re.compile(r"^(?:what|whats|where|wheres|when|whens|who|whos|whose|which|how|hows)(?:'s|'re|'d)?\b",
                          re.I)
# The floor `scripts/a55_routing.py` picked by its pre-registered rule (`docs/log/a55-routing-dev.json`): the best dev
# reach (0.72 of answerable probes, against v1.2's 0.53) with spill within a point of v1.2's and world misroutes
# under 1 %; a lower floor reaches more but sends the conversation's own told and social turns to the route.
SIMPLE_PROBE_FLOOR = 0.7


def is_loose_question(text: str) -> bool:
    """A question however it is written: `is_question`'s, or one whose first word, past an opening "right," or
    "ugh," and the like, is an interrogative even if it lost its apostrophe ("whats") or ends in a full stop. A
    fronted auxiliary is not enough here, as it is in `is_question`: "Have a good weekend." and a told "were doing a
    flash day sat the 23rd" open with one."""
    text = str(text).strip()
    return is_question(text) or bool(_LOOSE_FIRST.search(_LOOSE_LEAD.sub("", text)))


def whole_turn_plan_v14(text: str, pieces: list[str] | None = None, wheres: list[str] | None = None) -> dict:
    """Row A41 v1.4: v1.3's plan (`whole_turn_plan_v13`) with ``probe`` widened to every piece routed to chat or to
    tell that is a loose question or a recall request and does not refer back to an earlier piece. `route` reads a
    first-person line with no question mark as told ("whats my crewmate's surname", "Remind me where I keep my
    diving logbook."), so such a question was written to memory as a fact and answered by chat. Like v1.3's, the plan
    moves no route: `Mind._recall_probe_hit` decides each marked piece."""
    text = str(text)
    pieces = split_sentences(text) if pieces is None else list(pieces)
    wheres = [route(p) for p in pieces] if wheres is None else list(wheres)
    plan = whole_turn_plan_v13(text, pieces, wheres)
    wider = {i for i, (p, w) in enumerate(zip(pieces, wheres))
             if w in (CHAT, TELL) and not refers_back(p, pieces[:i], wheres[:i])
             and (_RECALL_REQUEST.search(str(p).strip()) or (is_loose_question(p) and not is_task_request(p)))}
    return {**plan, "rule": WHOLE_TURN_V14, "probe": sorted(set(plan["probe"]) | wider)}


# Where row A41 v1.4's section of this module starts and ends, each at the start of a line.
_V14_SECTION = ("\n# ----- row A41 v1.4: ", "\ndef _whole_turn_parts_v14(")


def _whole_turn_parts_v14() -> dict:
    """What v1.4 adds to v1.3's fingerprint: its section's source and the value each name it assigns holds now."""
    return _section_parts(_V14_SECTION)


# ----- row A41 L1: a learned whole-turn route (pre-registered 2026-10-03) -------------------------------------------
# Three word rules (v1.1, v1.2 and v3) each stopped at their dev data's edge: a continuation that names its part by a
# weekday or by its content, a verb outside the lists, a casual request (`docs/plan/endgame.md`, "A41 v1.2
# measured"). L1 reads the decision off the reader's own language model instead, as rows A35 and A33 routing v4 do
# (`lm_state`): a logistic head (`worth.WorthScorer`) on one layer's pooled state, every adapter off, of the plain
# message or of the message inside one fixed question through the chat template, thinking off -- the configuration
# chosen on design data from the probes' grid by `scripts/whole_turn_probe.py --mode fit`, which writes the head with
# its cut. L1 runs after v1.2 and only adds. A message v1.2 reads whole stays whole and the head is not read; a single
# piece decision 18 already sends to the chat route stays there, the same route either way; any other message goes
# to the chat route whole when the head's score is at or above its cut, telling what v1.2 tells inside a whole
# message (`tellable_in_task`), and is otherwise v1.2's plan, key for key. The head is read once per message it
# consults: one adapters-off forward of that message alone (`WHOLE_TURN_L1_BATCH`), the forward a chat turn pays,
# which is also how the probe computed every feature the head was fitted and cut on, so there is no padding for the
# two to differ by. Amended 2026-10-03 before any feature existed: a message the self route sends to the self store
# is never taken, so A33 v5's answers from its own replies are not bypassed (`Mind._whole_turn_l1_self_claims`, asked
# before the head). Chosen with ``Mind(whole_turn="L1", whole_turn_head=...)``. It calls v1.2's plan and edits
# nothing of v1.2's, so v1, v1.1 and v1.2 are what they were (`whole_turn_fingerprint`); its own fingerprint is taken
# over its code, the rules it calls, the feature and the head file (`whole_turn_l1_fingerprint`).
# What the probe writes in the head's ``meta["row"]``. A35's write gate and routing v4's head are the same file format
# over the same features, and name other rows.
WHOLE_TURN_L1_ROW = "A41 L1"
# ``why`` of a message the head reads whole.
WHOLE_LEARNED = "learned"
# The feature as the probe computes it for every design, gate and held-out line and as the head's meta records it:
# one message to a forward, so nothing is padded, cut at this many tokens.
WHOLE_TURN_L1_BATCH = 1
WHOLE_TURN_L1_MAX_LEN = 1024


def whole_turn_l1_consults(plan: dict, pieces: list[str], wheres: list[str]) -> bool:
    """Does row A41 L1 read its head for this message? Not when v1.2's ``plan`` reads it whole, not when it is a
    single piece decision 18 sends to the chat route (the same route either way, as v1.1 and v1.2 leave it), and not
    when it has no piece at all."""
    return bool(pieces) and not plan["whole"] and not (len(pieces) == 1 and wheres[0] == CHAT)


def whole_turn_plan_l1(text: str, pieces: list[str] | None = None, wheres: list[str] | None = None, *, score,
                       cut: float, claims=None) -> dict:
    """Row A41 L1: v1.2's plan (`whole_turn_plan_v12`), and a message it consults (`whole_turn_l1_consults`) whose
    head score -- ``score(text)``, read on the message as typed -- is at or above ``cut`` goes to the chat route
    whole. ``claims(pieces, wheres, plan)``, when given, is asked first, before the head: a message it says the self
    route sends to the self store keeps v1.2's plan and the head is not read (amended 2026-10-03: A33 v5's answers
    from its own replies must not be bypassed; `Mind._whole_turn_l1_self_claims`). Returns v1.2's keys with ``rule``
    "L1" and two more: ``score`` (None when the head was not read) and ``self_route`` (whether the self route kept the
    message). A message the head reads whole has ``why`` `WHOLE_LEARNED` and tells what v1.2 tells inside a whole
    message (`tellable_in_task`): a first-person statement about the user's life is still offered to the write gate.
    Every other message is v1.2's plan, key for key."""
    text = str(text)
    pieces = split_sentences(text) if pieces is None else list(pieces)
    wheres = [route(p) for p in pieces] if wheres is None else list(wheres)
    plan = whole_turn_plan_v12(text, pieces, wheres)
    base = {"rule": WHOLE_TURN_L1}
    if not whole_turn_l1_consults(plan, pieces, wheres):
        return {**plan, **base, "score": None, "self_route": False}
    if claims is not None and claims(pieces, wheres, plan):
        return {**plan, **base, "score": None, "self_route": True}
    got = float(score(text))
    if not got >= float(cut):
        return {**plan, **base, "score": got, "self_route": False}
    tell = [i for i, (p, w) in enumerate(zip(pieces, wheres)) if tellable_in_task(p, w)]
    return {"whole": True, "why": [WHOLE_LEARNED], "tell": tell, "ask": [], **base, "shape": None, "cue": None,
            "score": got, "self_route": False}


def whole_turn_l1_model(reader):
    """The model row A41 L1 reads its feature off: the reader's own (`reader.MindReader.model`), which holds the
    language model, its tokenizer and ``adapters_off``. Refused when the reader has none, and when its read adapter
    was merged into the base weights, where switching the adapters off would not give the published model back."""
    model = getattr(reader, "model", None)
    if model is None or not all(hasattr(model, name) for name in ("lm", "tok", "adapters_off")):
        raise ValueError(f"whole_turn='L1' reads the reader's own language model with its adapters off, and this "
                         f"reader ({type(reader).__name__}) has none")
    if getattr(model, "lora_merged", False):
        raise ValueError("whole_turn='L1' reads the published model under the adapters, and this reader's read "
                         "adapter is merged into its base weights; load it with merge=False")
    return model


def whole_turn_l1_compute(model) -> tuple[str | None, str | None]:
    """The dtype and the device type a reader's language model computes its states in (``"bfloat16"``, ``"cuda"``
    for the laptop's reader), as the features job records them with every store and the head carries them; None for
    what the model does not say."""
    lm = getattr(model, "lm", None)
    dtype = getattr(lm, "dtype", None)
    device = getattr(getattr(lm, "device", None), "type", None)
    return (None if dtype is None else str(dtype).split(".")[-1]), (None if device is None else str(device))


def load_whole_turn_head_l1(head, *, d_lm: int | None = None, n_layers: int | None = None, dtype: str | None = None,
                            device: str | None = None):
    """Row A41 L1's head: a `worth.WorthScorer` read from ``head`` (a path) or one already loaded.

    Refused when its ``meta`` does not name it L1's (``row``); when its ``config`` is not a configuration the probes
    measured (`lm_state.parse_config`); when it carries no cut in [0, 1]; when, prompted, it carries no prompt with
    ``{text}`` in it; when it was fitted on features read another way than this module reads them (``batch``,
    ``max_len``: a head cut on one feature and scored on another moves lines across its cut); when it does not record
    the dtype and device its feature was computed in, or (amended after the audit) they are not the ``dtype`` and
    ``device`` this reader computes in (`whole_turn_l1_compute`; the cut sits one float step above a design line's
    score, and another precision or another card reads other numbers); when it reads states of another width than
    ``d_lm``; and when it reads a layer past ``n_layers``."""
    from .lm_state import parse_config
    from .worth import WorthScorer

    scorer = head if isinstance(head, WorthScorer) else WorthScorer.load(head)
    meta = scorer.meta or {}
    if meta.get("row") != WHOLE_TURN_L1_ROW:
        raise ValueError(f"{head!s} is not a row A41 L1 head (meta row {meta.get('row')!r}, want {WHOLE_TURN_L1_ROW!r}):"
                         " scripts/whole_turn_probe.py --mode fit writes one")
    inp, layer, _ = parse_config(meta.get("config"))
    cut = meta.get("cut")
    if isinstance(cut, bool) or not isinstance(cut, (int, float)) or not 0.0 <= float(cut) <= 1.0:
        raise ValueError(f"the L1 head's cut must be a score in [0, 1], got {cut!r}")
    prompt = meta.get("prompt")
    if inp == "prompted" and not (isinstance(prompt, str) and "{text}" in prompt):
        raise ValueError("a prompted L1 head must carry the prompt it was fitted with, '{text}' in it")
    if meta.get("batch") != WHOLE_TURN_L1_BATCH or meta.get("max_len") != WHOLE_TURN_L1_MAX_LEN:
        raise ValueError(f"the L1 head was fitted on features read {meta.get('batch')!r} to a forward and cut at "
                         f"{meta.get('max_len')!r} tokens, and this system reads them {WHOLE_TURN_L1_BATCH} to a "
                         f"forward, cut at {WHOLE_TURN_L1_MAX_LEN}")
    fitted_dtype, fitted_device = meta.get("dtype"), meta.get("device")
    if not (isinstance(fitted_dtype, str) and fitted_dtype and isinstance(fitted_device, str) and fitted_device):
        raise ValueError("the L1 head must record the dtype and device its feature was computed in (meta 'dtype' and "
                         "'device'): scripts/whole_turn_probe.py --mode fit writes them")
    if (dtype is not None and dtype != fitted_dtype) or (device is not None and device != fitted_device):
        raise ValueError(f"the L1 head was fitted on {fitted_dtype} states computed on {fitted_device}, and this "
                         f"reader computes {dtype} on {device}: the same message would score otherwise")
    if d_lm is not None and scorer.d != int(d_lm):
        raise ValueError(f"the L1 head reads {scorer.d}-dimensional states and this language model's are {d_lm}")
    if n_layers is not None and layer > int(n_layers):
        raise ValueError(f"the L1 head reads layer {layer} and this language model has {n_layers}")
    return scorer


def whole_turn_l1_features(model, texts: list[str], head) -> np.ndarray:
    """Row A41 L1's feature for each text, ``[n, d]``: the head's configuration (``meta["config"]``) read off
    ``model``'s language model with its adapters off, asking the head's own prompt, by `lm_state.features` -- the
    code the probe computed the design features with -- one text to a forward, cut at `WHOLE_TURN_L1_MAX_LEN`
    tokens. The answer logit is not read."""
    from .lm_state import features, parse_config

    inp, layer, how = parse_config(head.meta["config"])
    got, _ = features(model, [str(t) for t in texts], prompted=inp == "prompted", layers=(layer,), pools=(how,),
                      batch=WHOLE_TURN_L1_BATCH, max_len=WHOLE_TURN_L1_MAX_LEN, prompt=head.meta.get("prompt"))
    return got[(layer, how)]


# Where row A41 L1's section of this module starts and ends, each at the start of a line.
_L1_SECTION = ("\n# ----- row A41 L1: ", "\ndef _whole_turn_parts_l1(")


def _whole_turn_parts_l1() -> dict:
    """What L1 adds to v1.2's parts: its section's source and the value each name it assigns holds now
    (`_section_parts`), as v1.1's and v1.2's are taken."""
    return _section_parts(_L1_SECTION)


def whole_turn_l1_fingerprint(head) -> str:
    """sha256 over row A41 L1: the parts of every rule it calls (v1, v1.1 and v1.2, as `whole_turn_fingerprint`
    takes them), its own section, the feature (`lm_state`'s forward and pooling), the logistic arithmetic
    (`worth.WorthScorer.predict`), the `Mind` methods that send a message through them, and the head file's sha256,
    which carries the weights, the cut, the configuration and the prompt. The one held-out run records it, so a
    number is tied to the route that produced it."""
    import inspect
    import json

    from . import lm_state, worth

    parts = {"v1": _whole_turn_parts_v1(), "v1.1": _whole_turn_parts_v11(), "v1.2": _whole_turn_parts_v12(),
             "L1": _whole_turn_parts_l1(),
             "source": [inspect.getsource(f) for f in (lm_state.parse_config, lm_state.pool, lm_state.features,
                                                         worth.WorthScorer.predict, worth._sigmoid,
                                                         Mind._whole_turn_plan_l1, Mind._whole_turn_l1_score,
                                                         Mind._whole_turn_l1_self_claims)],
             "head_sha256": hashlib.sha256(Path(head).read_bytes()).hexdigest()}
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode("utf-8")).hexdigest()


# ----- row A38 step 8: no system message on a task turn that recalls nothing (pre-registered 2026-10-04) -----
# Any system message, the identity line alone included, takes Qwen3-1.7B out of the thinking it does on a bare user
# turn: a third as long, 11 of 100 GSM8K answers boxed against 100, weaker code after a forced close (A38 step 7's
# diagnosis, `docs/research/06-iterative-refinement-and-beyond-gpu.md`). So with ``Mind(no_system_on_tasks=True)`` a
# turn the chat route answers as one call with the whole message, and that is a task or a request, is asked with no
# system message when it recalls nothing to show (`bridge.build_chat_messages`). Every other chat turn keeps its prompt:
# conversation, a turn about the assistant itself, a turn that shows an entry, A43 v2's continuation of a told turn.
# Kept outside every whole-turn rule's section, so no rule's fingerprint moves: it reads a plan and changes none.
TASK_REQUEST = "request"
# Row A38 step 9 (pre-registered 2026-10-04): ``Mind(no_system_on_tasks=NO_SYSTEM_IMPERSONAL)`` is step 8's setting
# except on a task turn about the user (`about_the_user`), which keeps step 6's prompt and its honesty rule.
NO_SYSTEM_IMPERSONAL = "impersonal"
# Row A38 step 9c (pre-registered 2026-10-05): step 9's setting with the personal reading widened. A task turn the plan
# reads no handed-over shape in (`WHOLE_SHAPES`) also keeps step 6's prompt when it names the user's own people, pets
# or home without a first-person word (`about_the_users_people`).
NO_SYSTEM_IMPERSONAL_WIDE = "impersonal-wide"
NO_SYSTEM_SETTINGS = (NO_SYSTEM_IMPERSONAL, NO_SYSTEM_IMPERSONAL_WIDE)
# A message about the assistant itself -- who or what it is, its name, its maker, how it is -- is conversation and keeps
# the identity line, which exists because of the 2026-09-20 session ("I am called Claude"; decision 22), whatever its
# form: "Tell me about yourself." is a request and "Hi! Who are you?" a task to A41's plan. A false match only keeps a
# turn's prompt as it is today; a message shaped like a task is a task whatever its words (HellaSwag's "yourself").
_ABOUT_ASSISTANT = re.compile("|".join((
    r"\byourself\b",
    r"\byour\s+(?:own\s+)?(?:name|maker|makers|creator|creators|developer|developers|identity)\b",
    r"\b(?:who|what)\s+(?:are|were)\s+you\b",
    r"\b(?:who|what)\s+you\s+(?:are|were)\b",
    r"\b(?:made|built|created|trained|developed|designed|programmed)\s+you\b",
    r"\b(?:what|which)\s+(?:\w+\s+){0,3}(?:model|ai|assistant|llm|bot|chatbot)\s+(?:are|were)\s+you\b",
    r"\bare\s+you\s+(?:an?\s+|the\s+)?(?:human|person|real|ai|bot|robot|chatbot|chatgpt|gpt|claude|gemini|llama|qwen"
    r"|assistant|language\s+model|model)\b",
    # Small talk to it, at the end of a line: "How are you?", "How have you been lately?", not "How are you going to".
    r"\bhow\s+(?:are|have)\s+you(?:\s+\w+){0,2}\s*[?!.]*\s*$",
)), re.I | re.M)


def about_the_assistant(text: str) -> bool:
    """Is this message about the assistant itself (`_ABOUT_ASSISTANT`): "who are you?", "what model are you?",
    "tell me about yourself", "who made you?", "are you ChatGPT?", "how are you?"."""
    return bool(_ABOUT_ASSISTANT.search(str(text)))


def task_turn(text: str, pieces: list[str], wheres: list[str], plan: dict | None) -> str | None:
    """Row A38 step 8: is this turn a task or a request that the chat route answers as one call with the whole
    message? ``"whole"`` when the whole-turn plan reads it whole (`whole_turn_plan` and the rules after it: options,
    code, a word problem, lines handed over, a request or a chat question among several pieces, a formal request, a
    continuation, an imperative), ``"request"`` for a message of one piece that decision 18 sends to the chat route as a
    request (`route`'s first rule, `is_request`), and None for every other turn and with no plan (the whole-turn
    routing off). A message about the assistant itself (`about_the_assistant`) is None unless the plan reads a task's
    shape in it (`WHOLE_SHAPES`). ``pieces`` and ``wheres`` are what `Mind.turn_detail` routed, ``plan`` its plan."""
    if plan is None:
        return None
    if not set(plan.get("why") or ()) & set(WHOLE_SHAPES) and about_the_assistant(text):
        return None
    if plan.get("whole"):
        return "whole"
    if len(pieces) == 1 and list(wheres) == [CHAT] and is_request(pieces[0]):
        return TASK_REQUEST
    return None


# ----- row A33: it remembers what it said (pre-registered 2026-09-30) ---------------------------
# A reply is written to a store of its own (`Mind.said`) as one entry per reply, never per
# sentence, so a question about what the assistant said reads the exchange whole. The source bit
# is the memory's ``source`` field, which a saved file already carries.
SELF_SOURCE = "self"
# Where the self store starts issuing ids. Recall ids are what `Answer.via`, `collapse` and every
# record key on, and the told store counts from 0; a self entry sharing an id with a told one would
# be looked up in the wrong store. 2**40 is further than any told store will count.
SELF_ID_BASE = 1 << 40
# ``Answer.via`` of an entry read out of the self store.
VIA_SELF = "self"
# When the ask route reads the self store: on the rule (`about_self`, the system), never (row
# A33's mutant M2: the rule forced false) or on every ask as one extra slot (mutant M3). The last
# two are instruments and not settings of the product.
SELF_RECALL_RULE, SELF_RECALL_NEVER, SELF_RECALL_ALWAYS = "rule", "never", "always"
SELF_RECALLS = (SELF_RECALL_RULE, SELF_RECALL_NEVER, SELF_RECALL_ALWAYS)
# What the assistant did with words, in the past tense: "the name you suggested", "the function
# you wrote". A past form after "you" is a question about what it said.
SELF_PAST = frozenset("told said suggested wrote written recommended mentioned gave given answered replied "
                      "proposed picked chose chosen offered described explained listed came promised "
                      "advised".split())
# The same verbs in the base form count only behind "did": "what did you tell me about X?" is about
# what it said and "can you tell me X?" is a request, which `is_request` has already routed away.
SELF_BASE = frozenset("tell say suggest write recommend mention give answer reply propose pick choose offer "
                      "describe explain list come promise advise call name".split())
# Words that may sit between "you" and the verb: "you just said", "you had suggested".
SELF_BETWEEN = frozenset("just have had already earlier once previously originally first last also then "
                         "actually".split())


def about_self(text: str) -> bool:
    """Is this question about what the assistant itself said (row A33)?

    A pure rule on the words, like `route`: "you" followed -- past at most two of
    `SELF_BETWEEN` -- by a past form from `SELF_PAST` ("the function you wrote", "what have you
    told me"), or by a base form from `SELF_BASE` when the word in front of "you" is "did"
    ("what did you tell me about my sister?"). "Do you remember where I live?" is a question
    about the user and does not fire; nor does "what did Anna tell you?", where "you" is the
    object. Read only where self-memory is on.
    """
    said = words(text)
    for i, word in enumerate(said):
        if word != "you":
            continue
        j = i + 1
        while j < len(said) and j - i <= 2 and said[j] in SELF_BETWEEN:
            j += 1
        if j >= len(said):
            continue
        if said[j] in SELF_PAST:
            return True
        if said[j] in SELF_BASE and i > 0 and said[i - 1] == "did":
            return True
    return False


def self_entry_text(line: str, reply: str, *, prefix: bool = True) -> str:
    """The text one reply is written as: ``"You said: {line} I answered: {reply}"``.

    The request goes in with the reply because the question that finds it names the request
    ("the name you suggested for my boat") and not only the words of the answer. ``prefix=False``
    is row A33's mutant M1, the reply alone, which must cost the suggestion and code cells.
    """
    line, reply = " ".join(str(line).split()), " ".join(str(reply).split())
    return f"You said: {line} I answered: {reply}" if prefix else f"I answered: {reply}"


def said_path(path) -> Path:
    """Where the self store is saved beside a memory file: ``chat.npz`` -> ``chat.said.npz``."""
    p = Path(path)
    return p.with_name(f"{p.stem}.said{p.suffix}" if p.suffix else f"{p.name}.said")


def docs_path(path) -> Path:
    """Where row A52's document store is saved beside a memory file: ``chat.npz`` -> ``chat.docs.npz``. Here beside
    `said_path`, so the flags-off path can look for one without importing `docs`."""
    p = Path(path)
    return p.with_name(f"{p.stem}.docs{p.suffix}" if p.suffix else f"{p.name}.docs")


# ----- row A33 v2 (pre-registered 2026-09-30): verbatim, a binding check, routing v2 -------------
# Three flags on `Mind`, each off by default, and off every line below is unread.
#
# Routing v2 is a wider word rule, frozen on dev (v1's dev and test phrasings, and
# `scripts/eval_self.ROUTING_DEV`) before its one held-out run on the independent phrasings of
# `configs/a33-self-questions-independent.txt`. It keeps v1's shape -- "you" followed by a verb of
# saying -- and adds what v1's held-out 0.881 showed missing: verbs of producing ("which function
# name did you **use**"), contractions ("you'd suggested", "didn't you say"), particles ("came up
# with"), the assistant's output named as a thing ("your suggestion", "that function of yours"),
# and two refusals v1 lacked: a passive is about the user ("were you told my address?") and so is
# taking a note ("what did you write down about ...?").
SELF_ROUTE_V1, SELF_ROUTE_V2, SELF_ROUTE_V3, SELF_ROUTE_V4 = "v1", "v2", "v3", "v4"
# "v3" is row A33 routing v3, a learned head on the question's key, and "v4" row A33 routing v4, the same
# head on the language model's own state (each its own section, below).
SELF_ROUTES = (SELF_ROUTE_V1, SELF_ROUTE_V2, SELF_ROUTE_V3, SELF_ROUTE_V4)
# Past forms after "you". "came" leaves the list: v1 fired on "where did you come from?", and
# "came up with" is a particle below.
SELF_PAST_V2 = (SELF_PAST - {"came"}) | frozenset(
    "used named called sent shared showed shown provided made created generated drafted typed included quoted "
    "calculated computed estimated guessed meant stated claimed warned insisted recited spelled spelt translated "
    "summarised summarized defined specified responded selected coded outlined decided".split())
# Base forms, behind "did" / "didn't" only: "what did you use?" is about what it did, "what would
# you use?" asks for something new. "send" and "make" stay out ("did you send the email?" is a
# task's status, "what did you make of it?" an opinion).
SELF_BASE_V2 = (SELF_BASE - {"come"}) | frozenset(
    "use share show provide create generate draft type include quote calculate compute estimate guess mean state "
    "claim warn recite spell translate summarise summarize define specify respond select code outline put "
    "decide".split())
# Base forms that count only with the user as their recipient: "which recipe did you send me?".
SELF_BASE_TO_ME = frozenset({"send"})
# A saying in progress: "what were you saying about ...?", "what have you been telling me?".
SELF_ING = frozenset("saying telling suggesting recommending explaining describing proposing".split())
# A verb that counts only with its particle, and which of them are base forms (behind "did").
SELF_PARTICLES = {"came": "up", "come": "up", "ended": "up", "end": "up", "landed": "on", "land": "on",
                  "settled": "on", "settle": "on", "pointed": "out", "point": "out", "went": "with", "go": "with"}
SELF_PARTICLE_BASE = frozenset("come end land settle point go".split())
# Between "you" and the verb, as v1 plus the pieces `words` makes of "you'd" and "you've", "been"
# (read with the verb: a participle after it is a passive), and any adverb in -ly.
SELF_BETWEEN_V2 = SELF_BETWEEN | frozenset("d ve been recently initially finally eventually".split())
# "were you told", "are you called": a form of "be" before "you" makes a past participle passive.
SELF_BE = frozenset("am is are was were be being".split())
# "wrote down", "write down": a note taken of what the user said, not something the assistant said.
SELF_NOT_AFTER = frozenset({"down"})
# The assistant's output named as a thing: "your suggestion", "that function of yours", "the idea you had".
SELF_OUTPUT_NOUNS = frozenset(
    "suggestion suggestions recommendation recommendations answer answers reply replies response responses advice "
    "list lists code function functions script scripts snippet snippets program programs recipe recipes idea ideas "
    "pick picks explanation explanations summary summaries estimate estimates calculation calculations draft drafts "
    "version versions example examples solution solutions message messages words output translation translations "
    "proposal proposals poem story joke query regex formula instructions steps tip tips guess choice option "
    "options".split())
# ...counted only in a question that looks back: "what's your advice on X?" asks for new advice,
# "what was your advice on X?" asks what it said.
SELF_PAST_MARKERS = frozenset("was were did didn had earlier before previously last again remind originally "
                              "yesterday already ago".split())
# With no "you" at all: "what was that recipe again?", "can you repeat the function from earlier?" --
# the output named with a determiner, a word that points back, and no first person, which would make
# it the user's own ("what's on my list again?").
SELF_BACK_MARKERS = frozenset("again earlier before previously remind".split())
SELF_DETERMINERS = frozenset("that those the".split())
SELF_FIRST_PERSON = frozenset("i my mine".split())


def _adverb(word: str) -> bool:
    """An adverb in -ly that may sit before the verb ("you originally proposed"); "reply" is a verb."""
    return len(word) > 3 and word.endswith("ly") and word not in SELF_BASE_V2 and word not in SELF_PAST_V2


def _self_verb_follows(said: list[str], i: int) -> bool:
    """Does the "you" at ``said[i]`` say something, in routing v2's sense?"""
    prev = said[i - 1] if i > 0 else ""
    did = prev in ("did", "didnt") or (prev == "t" and i > 1 and said[i - 2] == "didn")
    j, skipped = i + 1, []
    # The cleft, where "you" is the subject the verb comes back to: "were you the one who suggested
    # ...?", "was it you who said ...?". The "were" in front is then no passive.
    if said[j:j + 2] == ["the", "one"] and said[j + 2:j + 3] in (["who"], ["that"]):
        j, prev = j + 3, ""
    elif said[j:j + 1] == ["who"]:
        j, prev = j + 1, ""
    while (j < len(said) and j - i <= 3
           and (said[j] in SELF_BETWEEN_V2 or _adverb(said[j]) or (did and said[j] == "ever"))):
        skipped.append(said[j])
        j += 1
    if j >= len(said):
        return False
    verb, nxt = said[j], (said[j + 1] if j + 1 < len(said) else "")
    if nxt in SELF_NOT_AFTER:
        return False
    if verb in SELF_PARTICLES:
        return nxt == SELF_PARTICLES[verb] and (did or verb not in SELF_PARTICLE_BASE)
    if verb in SELF_ING:
        return True
    if verb in SELF_PAST_V2:
        passive = prev in SELF_BE or "been" in skipped
        return not passive and not (verb == "made" and nxt == "of")
    # "did you send me" is what it gave the user; "did you send the email?" a task's status.
    return did and (verb in SELF_BASE_V2 or (verb in SELF_BASE_TO_ME and nxt in ("me", "us")))


def _output_noun_follows(said: list[str], i: int) -> bool:
    """Is the "your" at ``said[i]`` followed, within two modifiers, by a name for the assistant's
    output ("your last answer", "your list")?"""
    return any(w in SELF_OUTPUT_NOUNS for w in said[i + 1:i + 4])


def about_self_v2(text: str) -> bool:
    """Routing v2 (row A33 v2): is this question about what the assistant itself said?

    A pure rule on the words, like `about_self`, and a superset of its shape: "you" followed --
    past at most three of `SELF_BETWEEN_V2` or an adverb -- by a past form (`SELF_PAST_V2`, not
    after a form of "be" or "been", which makes it passive), a saying in progress (`SELF_ING`), a
    verb with its particle (`SELF_PARTICLES`), or a base form behind "did"/"didn't"
    (`SELF_BASE_V2`); never a verb followed by "down". The cleft counts too ("were you the one who
    suggested ...?"). Or, in a question that looks back
    (`SELF_PAST_MARKERS`), the assistant's output named as a thing: "your" before one of
    `SELF_OUTPUT_NOUNS`, one of them right before "you" ("the idea you had"), or one of them before
    "of yours". Or, with no first person and a word pointing back (`SELF_BACK_MARKERS`), one of them
    after a determiner ("what was that recipe again?"). Read only where self-memory is on and
    ``self_route="v2"``.
    """
    said = words(text)
    marked = any(w in SELF_PAST_MARKERS for w in said)
    back = any(w in SELF_BACK_MARKERS for w in said) and not any(w in SELF_FIRST_PERSON for w in said)
    for i, word in enumerate(said):
        if word == "you" and (_self_verb_follows(said, i)
                              or (marked and i > 0 and said[i - 1] in SELF_OUTPUT_NOUNS)):
            return True
        if word == "your" and marked and _output_noun_follows(said, i):
            return True
        if (word == "yours" and i > 1 and said[i - 1] == "of"
                and any(w in SELF_OUTPUT_NOUNS for w in said[max(0, i - 5):i - 1])):
            return True
        if back and word in SELF_OUTPUT_NOUNS and any(w in SELF_DETERMINERS for w in said[max(0, i - 2):i]):
            return True
    return False


def self_route_fingerprint() -> str:
    """sha256 over routing v2's word lists and the source of the functions that read them.

    The held-out run records it (`scripts/eval_self.py --mode routing-heldout`) and a test pins it,
    so the rule measured once on the independent phrasings is the rule that runs: a change to it
    after that run is a new rule and needs fresh held-out phrasings."""
    import inspect
    import json

    lists = {"past": SELF_PAST_V2, "base": SELF_BASE_V2, "ing": SELF_ING, "between": SELF_BETWEEN_V2,
             "be": SELF_BE, "not_after": SELF_NOT_AFTER, "nouns": SELF_OUTPUT_NOUNS, "markers": SELF_PAST_MARKERS,
             "particle_base": SELF_PARTICLE_BASE, "to_me": SELF_BASE_TO_ME, "back": SELF_BACK_MARKERS,
             "determiners": SELF_DETERMINERS, "first_person": SELF_FIRST_PERSON}
    parts = {name: sorted(value) for name, value in lists.items()}
    parts["particles"] = sorted(SELF_PARTICLES.items())
    parts["source"] = [inspect.getsource(f) for f in (words, _adverb, _self_verb_follows, _output_noun_follows,
                                                        about_self_v2)]
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode("utf-8")).hexdigest()


# ----- row A33 routing v3 (pre-registered 2026-10-01): a learned self route ------------------------
# A word list learns its author's vocabulary: v2 met 0.70 on an independent author's phrasings
# ("brainstormed", "pitched", text-speak). v3 is a logistic head -- `worth.WorthScorer`'s fit -- on
# the question's key, the 384-d bge-small CLS vector recall computes anyway, so the route adds no
# model call. `scripts/train_self_route.py` fits it on train-split phrasings, chooses its cut on dev
# so that it fires on no A1-A3 dev question, and writes both, with the encoder it read, to one file
# (`checkpoints/mind-self-route.npz`); ``Mind(self_route="v3", self_route_head=...)`` reads it. v1
# and v2 are not touched, and `self_route_fingerprint` still pins v2.
# What the trainer writes in the head's ``meta["kind"]``. A write gate is the same file format, and
# routing on one would read a cut chosen for another question.
SELF_ROUTE_HEAD_KIND = "a33v3-self-route"


def load_self_route_head(head, *, encoder_id: str | None = None, d_key: int | None = None):
    """Routing v3's head: a `worth.WorthScorer` read from ``head`` (a path) or one already loaded.

    Refused when its ``meta`` does not name it a self route or carries no cut in [0, 1], when it
    reads keys of another width than ``d_key``, and -- when both sides name one -- when it was
    fitted on another encoder's keys than ``encoder_id``. The whole id is compared, as a memory
    file's is: a head fitted beside one reader checkpoint is refused by the next, which over-refuses
    (the key is the backbone's alone, `memory.key_id`) in the direction that is safe."""
    from .worth import WorthScorer

    scorer = head if isinstance(head, WorthScorer) else WorthScorer.load(head)
    meta = scorer.meta or {}
    if meta.get("kind") != SELF_ROUTE_HEAD_KIND:
        raise ValueError(f"{head!s} is not a self-route head (meta kind {meta.get('kind')!r}, want "
                         f"{SELF_ROUTE_HEAD_KIND!r}): scripts/train_self_route.py writes one")
    cut = meta.get("cut")
    if cut is None or not 0.0 <= float(cut) <= 1.0:
        raise ValueError(f"the self-route head's cut must be a score in [0, 1], got {cut!r}")
    if d_key is not None and scorer.d != int(d_key):
        raise ValueError(f"the self-route head reads {scorer.d}-dimensional keys and this encoder writes {d_key}")
    theirs = meta.get("encoder_id")
    if encoder_id is not None and theirs is not None and theirs != encoder_id:
        raise EncoderMismatch(f"the self-route head was fitted on encoder {theirs!r}'s keys and this one is "
                              f"{encoder_id!r}")
    return scorer


def self_route_scores(head, keys) -> np.ndarray:
    """The head's score, in [0, 1], for each question key."""
    return head.predict(np.stack([np.asarray(k, dtype=np.float64).ravel() for k in keys]))


def self_route_fires(head, keys) -> list[bool]:
    """Routing v3: a question goes to the self store when the head's score on its key is at least
    the head's cut (``meta["cut"]``)."""
    if not len(keys):
        return []
    cut = float(head.meta["cut"])
    return [bool(s >= cut) for s in self_route_scores(head, keys)]


def self_route_v3_fingerprint(head_path) -> str:
    """sha256 over routing v3's code -- the head's loader, its scoring and the cut's rule, the
    logistic arithmetic they call (`worth.WorthScorer.predict`) and the `Mind` method that sends a
    question through them -- and over the head file's own sha256, which carries the weights, the
    cut and the encoder they were fitted on. `scripts/eval_self_route.py --mode check` records it
    and refuses to score the held-out phrasings again under another."""
    import inspect
    import json

    from . import worth

    parts = {"kind": SELF_ROUTE_HEAD_KIND,
             "source": [inspect.getsource(f) for f in (load_self_route_head, self_route_scores, self_route_fires,
                                                         worth.WorthScorer.predict, worth._sigmoid,
                                                         Mind._self_route_fires)],
             "head_sha256": hashlib.sha256(Path(head_path).read_bytes()).hexdigest()}
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode("utf-8")).hexdigest()


# ----- row A33 routing v4 (pre-registered 2026-10-01): the language model's own state -----------------
# v3's head on the 384-d key reached 19 of 40 self lines on dev: the key barely carries who did a past
# action. v4 is the same head on Qwen3-1.7B's own state -- the reader's language model with every adapter
# off, asked the routing question through the chat template (the prompt travels in the head's meta) --
# read as S0 picked it, layer 28 mean-pooled, by `lm_state.features`, the code the probe fitted the head
# on. Held out it routed 54 of 60 self questions and 1 of 90 others (`docs/log/a33v4-check.json`): under
# its 0.95 bar, and taken on toward shipping as an improvement behind an end-to-end eval and the A1-A3
# guard (`docs/plan/endgame.md`, "A33 routing v4 measured 2026-10-02"). ``Mind(self_route="v4",
# self_route_head=...)`` reads the head (`scripts/self_route_probe.py --mode fit` writes and checks
# `checkpoints/mind-self-route-v4.npz`). Its price is one adapters-off forward per routed batch of up to
# `SELF_ROUTE_V4_BATCH` questions, kept in ``Mind.self_route_cost``. v1, v2 and v3 are not touched: their
# functions and `Mind._self_route_fires` are what their fingerprints read.
# What the probe writes in the head's ``meta["row"]``. A35's write-gate head is the same file format over
# the same features, and names another row.
SELF_ROUTE_V4_ROW = "A33 routing v4"
# The feature as the one held-out check computed it (`configs/a33v4-check.json`: --batch 16 --max-len 160).
SELF_ROUTE_V4_BATCH = 16
SELF_ROUTE_V4_MAX_LEN = 160


def self_route_v4_model(reader):
    """The model routing v4 reads its feature off: the reader's own (`reader.MindReader.model`), which holds
    the language model, its tokenizer and ``adapters_off``. Refused when the reader has none, and when its
    read adapter was merged into the base weights, where switching the adapters off would not give the
    published model back (`bridge.TextBridge.from_reader` refuses a merged reader for the same reason)."""
    model = getattr(reader, "model", None)
    if model is None or not all(hasattr(model, name) for name in ("lm", "tok", "adapters_off")):
        raise ValueError(f"self_route='v4' reads the reader's own language model with its adapters off, and this "
                         f"reader ({type(reader).__name__}) has none")
    if getattr(model, "lora_merged", False):
        raise ValueError("self_route='v4' reads the published model under the adapters, and this reader's read "
                         "adapter is merged into its base weights; load it with merge=False")
    return model


def load_self_route_head_v4(head, *, d_lm: int | None = None, n_layers: int | None = None):
    """Routing v4's head: a `worth.WorthScorer` read from ``head`` (a path) or one already loaded.

    Refused when its ``meta`` does not name it routing v4's (``row``); when its ``config`` is not a
    configuration the probes measured (`lm_state.parse_config`), since no other feature can be computed for
    it; when it carries no cut in [0, 1]; when, prompted, it carries no prompt with ``{text}`` in it; when it
    reads states of another width than ``d_lm``; and when it reads a layer past ``n_layers``. A v3 head
    (no row) and A35's write gate (row "A35", no cut) are refused by the first rule."""
    from .lm_state import parse_config
    from .worth import WorthScorer

    scorer = head if isinstance(head, WorthScorer) else WorthScorer.load(head)
    meta = scorer.meta or {}
    if meta.get("row") != SELF_ROUTE_V4_ROW:
        raise ValueError(f"{head!s} is not a routing v4 head (meta row {meta.get('row')!r}, want {SELF_ROUTE_V4_ROW!r}): "
                         "scripts/self_route_probe.py --mode fit writes one")
    inp, layer, _ = parse_config(meta.get("config"))
    cut = meta.get("cut")
    if not isinstance(cut, (int, float)) or not 0.0 <= float(cut) <= 1.0:
        raise ValueError(f"the routing v4 head's cut must be a score in [0, 1], got {cut!r}")
    prompt = meta.get("prompt")
    if inp == "prompted" and not (isinstance(prompt, str) and "{text}" in prompt):
        raise ValueError("a prompted routing v4 head must carry the prompt it was fitted with, '{text}' in it")
    if d_lm is not None and scorer.d != int(d_lm):
        raise ValueError(f"the routing v4 head reads {scorer.d}-dimensional states and this language model's are {d_lm}")
    if n_layers is not None and layer > int(n_layers):
        raise ValueError(f"the routing v4 head reads layer {layer} and this language model has {n_layers}")
    return scorer


def self_route_v4_features(model, texts: list[str], head) -> np.ndarray:
    """Routing v4's feature for each text, ``[n, d]``: the head's configuration (``meta["config"]``) read off
    ``model``'s language model with its adapters off, asking the head's own prompt, by `lm_state.features`
    -- the code the probe fitted the head on -- `SELF_ROUTE_V4_BATCH` texts to a forward, cut at
    `SELF_ROUTE_V4_MAX_LEN` tokens, as the check read them. The answer logit is not read."""
    from .lm_state import features, parse_config

    inp, layer, how = parse_config(head.meta["config"])
    got, _ = features(model, [str(t) for t in texts], prompted=inp == "prompted", layers=(layer,), pools=(how,),
                      batch=SELF_ROUTE_V4_BATCH, max_len=SELF_ROUTE_V4_MAX_LEN, prompt=head.meta.get("prompt"))
    return got[(layer, how)]


def self_route_v4_fingerprint(head_path) -> str:
    """sha256 over routing v4's code -- the head's loader, the feature (`lm_state`'s forward and pooling),
    the logistic arithmetic (`worth.WorthScorer.predict`) and the `Mind` methods that send a question
    through them -- the feature's batch and length, and the head file's own sha256, which carries the
    weights, the cut, the configuration and the prompt. `scripts/eval_self.py` records it beside every v4
    number, so a number is tied to the route that produced it."""
    import inspect
    import json

    from . import lm_state, worth

    parts = {"row": SELF_ROUTE_V4_ROW, "batch": SELF_ROUTE_V4_BATCH, "max_len": SELF_ROUTE_V4_MAX_LEN,
             "source": [inspect.getsource(f) for f in (load_self_route_head_v4, self_route_v4_features,
                                                         lm_state.parse_config, lm_state.pool, lm_state.features,
                                                         worth.WorthScorer.predict, worth._sigmoid,
                                                         Mind._self_routes, Mind._self_route_v4_fires,
                                                         Mind._about_self)],
             "head_sha256": hashlib.sha256(Path(head_path).read_bytes()).hexdigest()}
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode("utf-8")).hexdigest()


# The binding check (``self_bind``): the question's object must be named in the request line of a
# recalled self entry ("You said: ... my tortoise ..."), or the self route abstains. Aimed at v1's
# never-said failures, 120 of 123 of them a value read off another self entry ("call my cat?"
# answered with the name suggested for the tortoise). The object is the question's content words
# less its frame; a line binds when it holds at least ``theta`` of them, after a light stemming
# ("reverses" and "reverse" are one word). `bind.py`'s subject extraction does not fit as it is:
# it reads people, and "my" alone makes the user the subject of every question here, so a line
# naming the cat would bind "call my tortoise?". Its stoplist is reused.
SELF_SAID_PREFIX = "You said: "
SELF_ANSWER_SEP = " I answered: "
# Tuned on dev (`scripts/eval_self.py --mode check`, block ``bind_dev``): the largest theta at which
# every dev cell keeps its support entry bound on >= 0.98 of its questions.
SELF_BIND_THETA = 0.5
# The frame of a self question: what kind of answer it wants and how it asks, never what about.
SELF_OBJECT_FRAME = frozenset(
    "name names call called named calling function functions code snippet snippets script scripts program programs "
    "method methods routine routines helper helpers identifier identifiers variable dish dishes recipe recipes meal "
    "meals food idea ideas suggestion suggestions recommendation recommendations option options thing things city "
    "town place again earlier exactly ever python didn doesn isn wasn aren weren ve ll re".split())
_OBJECT_WORD = re.compile(r"[a-z0-9]+")


def _stem(word: str) -> str:
    """A light suffix stripper, enough that a task's two forms meet ("reverses", "reverse",
    "reversing" -> "revers"; "dishes" -> "dish"; "lives", "living" -> "liv")."""
    w = word.lower()
    if len(w) > 4 and w.endswith("ies"):
        w = w[:-3] + "y"
    elif len(w) > 4 and w.endswith(("sses", "shes", "ches", "xes", "zes")):
        w = w[:-2]
    elif len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        w = w[:-1]
    if len(w) > 5 and w.endswith("ing"):
        w = w[:-3]
    elif len(w) > 4 and w.endswith("ed"):
        w = w[:-2]
    if len(w) > 3 and w.endswith("e"):
        w = w[:-1]
    return w


def self_object(question: str) -> frozenset[str]:
    """The question's object: its content words, stemmed, less stop words (`bind`'s list), the
    verbs routing v2 reads and `SELF_OBJECT_FRAME`. Empty for "what did you just say?"."""
    from .bind import _STOP  # strings only; the list clarify.py reuses too

    skip = (_STOP | SELF_PAST_V2 | SELF_BASE_V2 | SELF_BASE_TO_ME | SELF_ING | SELF_BETWEEN_V2
            | frozenset(SELF_PARTICLES) | frozenset(SELF_PARTICLES.values()) | SELF_OBJECT_FRAME)
    return frozenset(_stem(w) for w in _OBJECT_WORD.findall(str(question).lower())
                     if len(w) > 1 and w not in skip and not w.isdigit())


def self_request_line(entry: str) -> str | None:
    """The "You said: ..." part of a self entry's text, or None for an entry that has none (row
    A33's mutant M1 writes the reply alone)."""
    text = str(entry)
    if not text.startswith(SELF_SAID_PREFIX):
        return None
    body = text[len(SELF_SAID_PREFIX):]
    cut = body.find(SELF_ANSWER_SEP)
    return body if cut < 0 else body[:cut]


def self_coverage(question: str, entry: str) -> float | None:
    """How much of the question's object the entry's request line names, in [0, 1]; None when the
    question names no object, 0.0 for an entry with no request line."""
    obj = self_object(question)
    if not obj:
        return None
    line = self_request_line(entry)
    if line is None:
        return 0.0
    have = {_stem(w) for w in _OBJECT_WORD.findall(line.lower())}
    return len(obj & have) / len(obj)


def self_bind_audit(question: str, entries: list[str], theta: float = SELF_BIND_THETA) -> dict:
    """The binding check over one question's recalled self entries (their texts, in order):
    ``bound[i]`` is whether entry i may be read -- its coverage is at least ``theta``, or the
    question names no object -- and ``rejected`` whether none of a non-empty recall may."""
    cover = [self_coverage(question, e) for e in entries]
    bound = [c is None or c >= theta for c in cover]
    return {"object": sorted(self_object(question)), "coverage": cover, "bound": bound, "theta": float(theta),
            "rejected": bool(entries) and not any(bound)}


# ----- row A33 v5 (pre-registered 2026-10-02): the chat route shows the self entry's stored words ------
# Up to v4 the chat route's self slot (`Mind.converse`) showed a recalled reply as the reader's
# reconstruction, capped at 48 tokens: on A37a dev it garbled the part one it showed in 6 of 12 episodes
# and cost about 1.2 s a chat turn (`docs/plan/endgame.md`, "A33 self-memory rolled back").
# ``Mind(self_chat="verbatim")`` shows the entry's kept text instead, capped and marked; told entries are
# reconstructed as before, and the ask route is not touched. "reconstruct" is v4's slot, the default.
SELF_CHAT_RECONSTRUCT, SELF_CHAT_VERBATIM = "reconstruct", "verbatim"
SELF_CHATS = (SELF_CHAT_RECONSTRUCT, SELF_CHAT_VERBATIM)
# The cap on one shown self entry, in the bridge's tokens (pre-registered).
SELF_CHAT_MAX_TOKENS = 400
# What the entry is, said first. The chat prompt calls its list "things that person told you", in the
# person's voice ("My sister lives in Oslo."), and the stored text is in the assistant's ("You said: ...
# I answered: ..."): shown as stored, "You said" would read as the assistant and "I answered" as the
# person. So the entry opens with the exception to the header, and its two labels name the speakers as
# the prompt names them (`self_chat_words`). The words between the labels are the stored ones.
SELF_CHAT_MARK = "(Your own earlier reply, not something the person told you.)"
SELF_CHAT_SAID = "They said: "
SELF_CHAT_ANSWERED = "You answered: "
# Put after an entry the cap cut, so the model is not shown half a reply as the whole of one.
SELF_CHAT_CUT = " ..."


def self_chat_words(entry: str) -> str:
    """A self entry's stored text with its two labels addressed to the chat model (row A33 v5): "You
    said: {line} I answered: {reply}" is "They said: {line} You answered: {reply}", and M1's "I answered:
    {reply}" is "You answered: {reply}". The line and the reply are the stored words; a text in neither
    shape is returned as it is."""
    text = str(entry)
    if text.startswith(SELF_SAID_PREFIX):
        body = text[len(SELF_SAID_PREFIX):]
        cut = body.find(SELF_ANSWER_SEP)
        if cut < 0:
            return SELF_CHAT_SAID + body
        return f"{SELF_CHAT_SAID}{body[:cut]} {SELF_CHAT_ANSWERED}{body[cut + len(SELF_ANSWER_SEP):]}"
    answered = SELF_ANSWER_SEP.lstrip()
    if text.startswith(answered):
        return SELF_CHAT_ANSWERED + text[len(answered):]
    return text


def cap_tokens(text: str, cap: int, count: Callable[[str], int]) -> tuple[str, bool]:
    """The longest prefix of ``text`` that ``count`` puts at ``cap`` tokens or fewer, cut back to a whole
    word where the cut fell inside one, and whether anything was cut. A binary search on the characters,
    so it holds for any counter and a text with no space in it is still cut."""
    text = str(text)
    if count(text) <= cap:
        return text, False
    lo, hi = 0, len(text)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if count(text[:mid]) <= cap:
            lo = mid
        else:
            hi = mid
    kept = text[:lo]
    if not text[lo].isspace():
        space = kept.rfind(" ")
        kept = kept[:space] if space > 0 else kept
    return kept.rstrip(), True


def self_chat_text(entry: str, count: Callable[[str], int], cap: int = SELF_CHAT_MAX_TOKENS) -> str:
    """What the chat route shows for one self entry at ``self_chat="verbatim"`` (row A33 v5): the mark,
    then the stored words (`self_chat_words`) capped at ``cap`` tokens by ``count``, and `SELF_CHAT_CUT`
    where the cap cut."""
    words, cut = cap_tokens(self_chat_words(entry), cap, count)
    return f"{SELF_CHAT_MARK} {words}{SELF_CHAT_CUT if cut else ''}"


# ----- row A42 v2 (pre-registered 2026-10-02, decision 36): a pasted block kept as a document -----
# A block the user pastes (`scripts/chat.py`'s ``/paste``) is kept so that single items come back
# exactly. A42 dev measured why the latent path cannot: of 57 recalled gold entries the reconstruction
# gave 12 back exact ("7001" as "701", "Maud" as "Maudert"), and the ask route's 24-token reader
# answered 4 of 18 questions with the gold recalled every time. So `Mind.tell_paste` writes the block's
# lines and sentences as the A42 ``lines`` arm split them, each table row with its header attached
# (`paste_units`), with the write gate bypassed (the user asked for the block to be kept), every entry
# marked with the paste's id (``source`` "paste:<id>") and -- away from "latent" -- its words kept
# (`LatentMemory.observe`'s ``kept_text``). What ``Mind(paste_mode=...)`` then does:
#
# * "latent": the entries are marked and keep no words, so they are shown reconstructed (row A42 v2's
#   breakdown-v2 arm, the latent-only comparison; chat.py does not offer it);
# * "verbatim": a recalled pasted entry is shown as its words, marked as pasted (`paste_text`);
# * "document": recalling any entry of a paste shows that paste's lines in order, within
#   `PASTE_DOC_TOKENS` (`paste_document`).
#
# At every mode a question whose recall hits a pasted entry is answered on the chat route and not by
# the reader (`Mind._paste_hit`), and two entries of one paste never collapse each other (`collapse`'s
# ``apart``) -- nor, in the memory, are they filed at one address or superseded or merged at sleep
# (`memory.PASTE_PREFIX`): a paste's lines are a document, not successive versions of one fact. This
# is the second deliberate exception to "the memory stores only vectors" (A33's self store is the
# first), and it is limited to a paste: told conversation stays latent-only. None, the default, is
# every path as it was.
PASTE_LATENT, PASTE_VERBATIM, PASTE_DOCUMENT = "latent", "verbatim", "document"
PASTE_MODES = (PASTE_LATENT, PASTE_VERBATIM, PASTE_DOCUMENT)
# A pasted entry's ``source``: this, then the paste's id. The memory's own prefix, by which its
# same-address rule and sleep leave one paste's lines apart (`memory.PASTE_PREFIX`).
PASTE_SOURCE = PASTE_PREFIX
# The document's budget (pre-registered): the paste's lines shown, in the bridge's tokens.
PASTE_DOC_TOKENS = 1000
# What a shown pasted entry is, said first. The chat prompt calls its list "things that person told
# you", and a pasted block is that, so the mark does not contradict the header: it says how it was told
# and that these are the person's own words, which the model may quote.
PASTE_MARK = "(From a block the person pasted, word for word:)"
PASTE_DOC_MARK = "(A block the person pasted, word for word, its lines in order:)"
# Between two shown lines of a document that the budget kept apart, and at an end it cut.
PASTE_GAP = "..."
# How a recalled entry reached the chat model (`Answer.paste`): its words, its paste's document, inside
# a document shown for another entry of the same paste, the reader's reconstruction, or a self entry's
# kept words (row A33 v5).
SHOWN_TEXT, SHOWN_DOCUMENT, SHOWN_IN_DOCUMENT, SHOWN_RECONSTRUCTED, SHOWN_SELF = (
    "text", "document", "in_document", "reconstructed", "self_text")
# ----- P5 (decision 64's next step, 2026-10-26): a chat call shown the exchange store's words -------------------------
# Gate (b)'s residual (`docs/log/a55-simple-dev-judged.json`): of A55 dev's memory questions the router left on the chat
# route, the store held the answer word for word while the chat route was shown the latent memory's reconstructions
# ("The memories don't specify where the landlady is traveling"). With the simple route attached and ``chat_notes`` at
# "simple", a chat call's told reconstructions are the store's own words instead (`Mind._simple_notes`); "latent",
# the default, is every call as it was.
CHAT_NOTES_LATENT, CHAT_NOTES_SIMPLE = "latent", "simple"
CHAT_NOTES = (CHAT_NOTES_LATENT, CHAT_NOTES_SIMPLE)
# ----- row A50b (pre-registered 2026-10-05, decision 41): a question about a paste asked as a reading task -----
# A50's diagnosis: on a long paste the memory found and showed the supporting line, and the reply declined. A chat
# question that shows a paste is asked under the chat system message, which frames the text as "a personal memory
# of what one person has told you" under the honesty rule, and any system message cuts Qwen3-1.7B's thinking (A38
# step 7). ``Mind(paste_ask=...)`` asks such a call as plain Qwen3 is asked to read a text: no system message, the
# document view's lines in the user's turn, then the message (`paste_ask_text`). "bare" is that alone; "note" adds
# one sentence after the message, `PASTE_NOTE_TEXT`. None, the default, is every call as it was.
PASTE_ASK_BARE, PASTE_ASK_NOTE = "bare", "note"
PASTE_ASKS = (PASTE_ASK_BARE, PASTE_ASK_NOTE)
# The registered sentence "note" asks with, after the message.
PASTE_NOTE_TEXT = "Answer from the text above; if it does not say, say so."
# A table's separators, in the order a line is tried, and the cells a header may have at most of words.
_TABLE_SEPS = ("|", "\t", ",")
_HEADER_WORDS = 4
_TABLE_RULE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)*\|?\s*$")
_LIST_START = re.compile(r"^\s*(?:[-*•+]|\(?\d{1,3}[.)])\s")
_VALUE = re.compile(r"^[\d\s.,:/%£$€+-]+$")


def paste_mode_setting(value) -> str | None:
    """``paste_mode`` as a `Mind` holds it: None (off) or one of `PASTE_MODES`, and a refusal else."""
    if value is None or value in PASTE_MODES:
        return value
    raise ValueError(f"paste_mode is None or one of {PASTE_MODES}, got {value!r}")


def paste_ask_setting(value, paste_mode) -> str | None:
    """``paste_ask`` as a `Mind` holds it (row A50b): None (off), or one of `PASTE_ASKS` at ``paste_mode``
    "document", and a refusal else. It asks a question over a paste's document view, which no other mode shows,
    so anywhere else it would silently do nothing."""
    if value is None:
        return None
    if not isinstance(value, str) or value not in PASTE_ASKS:
        raise ValueError(f"paste_ask is None or one of {PASTE_ASKS}, got {value!r}")
    if paste_mode != PASTE_DOCUMENT:
        raise ValueError(f"paste_ask={value!r} asks a question over a paste's document view, which only "
                         f"paste_mode={PASTE_DOCUMENT!r} shows; paste_mode is {paste_mode!r}")
    return value


def paste_ask_text(documents: list[str], message: str, ask: str) -> str:
    """The user's turn row A50b asks with (``Mind(paste_ask=...)``): each document view of ``documents`` as the
    view has it -- its lines in order, `PASTE_GAP` where it left lines out -- with its opening `PASTE_DOC_MARK`
    dropped, two views apart by a blank line; then a blank line and ``message``; and at "note" a blank line and
    `PASTE_NOTE_TEXT`. At 1k, where the view is the whole text, "bare" is A50's window prompt (the text, a blank
    line, the question) but for how the lines are joined: the view's are the paste's units, one a line."""
    if ask not in PASTE_ASKS:
        raise ValueError(f"paste_ask is one of {PASTE_ASKS}, got {ask!r}")
    bodies = []
    for doc in documents:
        mark, _, body = str(doc).partition("\n")
        if mark != PASTE_DOC_MARK:
            raise ValueError(f"not a document view (it does not open with {PASTE_DOC_MARK!r}): {str(doc)[:80]!r}")
        bodies.append(body)
    if not bodies:
        raise ValueError("a reading task needs a document view to read")
    parts = ["\n\n".join(bodies), str(message)]
    if ask == PASTE_ASK_NOTE:
        parts.append(PASTE_NOTE_TEXT)
    return "\n\n".join(parts)


# ----- row A52 (decision 44; pre-registered 2026-10-06): documents remembered, found again, and noted -------------
# ``Mind(doc_cards=...)`` keeps a card for every paste in a store beside the memory (`docs.DocStore`): "head" (True) is
# the cheapest version, a rule title and the first two sentences as the gist with no model call; "model" asks the chat
# model for the gist (`bridge.TextBridge.write_many`). None, the default, is every path as it was.
DOC_CARDS_HEAD, DOC_CARDS_MODEL = "head", "model"
DOC_CARDS = (DOC_CARDS_HEAD, DOC_CARDS_MODEL)


def doc_cards_setting(value) -> str | None:
    """``doc_cards`` as a `Mind` holds it: None (off: False or None), "head" (True or "head") or "model"."""
    if value is None or value is False:
        return None
    if value is True:
        return DOC_CARDS_HEAD
    if isinstance(value, str) and value in DOC_CARDS:
        return value
    raise ValueError(f"doc_cards is False, True or one of {DOC_CARDS}, got {value!r}")


def local_now() -> datetime:
    """The machine's local time, aware: `Mind.clock` unless one is injected (row A52)."""
    return datetime.now().astimezone()


def paste_source(paste: int) -> str:
    """The ``source`` every entry of paste ``paste`` is written with."""
    return f"{PASTE_SOURCE}{int(paste)}"


def paste_of(source) -> int | None:
    """The paste a ``source`` names, or None for anything not pasted (told, inferred, synthetic)."""
    text = str(source or "")
    if not text.startswith(PASTE_SOURCE):
        return None
    try:
        return int(text[len(PASTE_SOURCE):])
    except ValueError:
        return None


def table_cells(line: str, sep: str) -> list[str]:
    """``line``'s cells under ``sep``, stripped: a comma line is read as CSV (a quoted cell may hold a
    comma), a pipe line without its outer pipes (markdown's ``| a | b |``)."""
    text = str(line).strip()
    if sep == ",":
        try:
            cells = next(csv.reader([text]), [])
        except csv.Error:
            return []
    else:
        cells = (text.strip("|") if sep == "|" else text).split(sep)
    return [c.strip() for c in cells]


def _header_cells(line: str, sep: str) -> list[str] | None:
    """``line``'s cells when it can head a table under ``sep``, else None: two cells or more (three for a
    comma, which prose uses too), none empty, none a bare value, none longer than `_HEADER_WORDS` words,
    and not a list item -- a header names its columns."""
    cells = table_cells(line, sep)
    if len(cells) < (3 if sep == "," else 2) or not all(cells) or _LIST_START.match(str(line)):
        return None
    if any(_VALUE.match(c) or len(c.split()) > _HEADER_WORDS for c in cells):
        return None
    return cells


def table_row_text(header: list[str], cells: list[str]) -> str:
    """One table row with its header attached, as pre-registered: "Fenwick Harriers: Played 14, Won 7,
    Drawn 5, Lost 2, Points 26". The first cell names the row; every other non-empty cell follows its
    column's name."""
    rest = [f"{name} {value}" for name, value in zip(header[1:], cells[1:]) if value]
    first = cells[0] if cells else ""
    if not first:
        return ", ".join(rest)
    return f"{first}: {', '.join(rest)}" if rest else first


def find_tables(lines: list[str]) -> tuple[dict[int, str], set[int]]:
    """The tables in ``lines``: each row's index mapped to its text with the header attached
    (`table_row_text`), and the indices of markdown rule lines (``|---|---|``), which hold nothing.

    A table is a header (`_header_cells`) followed at once by rows with as many cells under the same
    separator -- one row at least for a pipe or a tab, two for a comma -- and it ends at the first line
    that is not one (a blank line, prose). The header line itself is left to be split as any line is."""
    rows: dict[int, str] = {}
    rules: set[int] = set()
    i = 0
    while i < len(lines):
        found = None
        for sep in _TABLE_SEPS:
            if sep not in lines[i]:
                continue
            head = _header_cells(lines[i], sep)
            if head is None:
                continue
            j, rule = i + 1, []
            if sep == "|" and j < len(lines) and _TABLE_RULE.match(lines[j]):
                rule, j = [j], j + 1
            body = []
            while (j < len(lines) and sep in lines[j] and not _TABLE_RULE.match(lines[j])
                   and len(table_cells(lines[j], sep)) == len(head)):
                body.append(j)
                j += 1
            if len(body) >= (2 if sep == "," else 1):
                found = (head, body, rule, sep)
                break
        if found is None:
            i += 1
            continue
        head, body, rule, sep = found
        for r in body:
            rows[r] = table_row_text(head, table_cells(lines[r], sep))
        rules.update(rule)
        i = body[-1] + 1
    return rows, rules


def paste_units(text: str) -> list[str]:
    """What one paste is stored as, in order: every table row as one unit with its header attached
    (`find_tables`), and everything else split into sentences and lines exactly as the tell path splits
    it (`split_sentences`, which A42's ``lines`` arm stored). A markdown rule line is dropped."""
    lines = str(text).splitlines()
    rows, rules = find_tables(lines)
    units: list[str] = []
    run: list[str] = []
    for i, line in enumerate(lines):
        if i in rules:
            continue
        if i in rows:
            units.extend(split_sentences("\n".join(run)))
            run = []
            units.append(rows[i])
            continue
        run.append(line)
    units.extend(split_sentences("\n".join(run)))
    return units


def paste_text(text: str, count: Callable[[str], int], cap: int = PASTE_DOC_TOKENS) -> str:
    """What the chat route shows for one recalled pasted entry at "verbatim": the mark, then its kept
    words, capped at ``cap`` tokens by ``count`` (`SELF_CHAT_CUT` where the cap cut, which one line of a
    paste under the relay's 4 KB line cap all but never reaches)."""
    words, cut = cap_tokens(str(text), cap, count)
    return f"{PASTE_MARK} {words}{SELF_CHAT_CUT if cut else ''}"


def paste_document(lines: list[str], hits: list[int], count: Callable[[str], int],
                   budget: int = PASTE_DOC_TOKENS) -> tuple[str, dict]:
    """What the chat route shows at "document" for a paste one of whose entries was recalled: the mark,
    then the paste's lines in order, within ``budget`` tokens (each line counted by ``count``, plus one
    for its newline), and a record of what was shown.

    A paste that fits is shown whole. One that does not keeps the recalled lines (``hits``, indices into
    ``lines``) and then their neighbours, nearest first, while they fit; what the budget left out is
    marked `PASTE_GAP` where it was. A recalled line alone over the budget is shown cut (`cap_tokens`)."""
    n = len(lines)
    cost = [int(count(line)) + 1 for line in lines]
    if sum(cost) <= budget:
        chosen = list(range(n))
    else:
        near = sorted(range(n), key=lambda k: (min(abs(k - h) for h in hits) if hits else k, k))
        chosen, used = [], 0
        for k in near:
            if used + cost[k] <= budget:
                chosen.append(k)
                used += cost[k]
        chosen.sort()
    return _shown_document(lines, chosen, cost, hits, count, budget, hits[0] if hits else 0)


def _shown_document(lines: list[str], chosen: list[int], cost: list[int], hits: list[int],
                    count: Callable[[str], int], budget: int, first: int) -> tuple[str, dict]:
    """A document view as the chat route shows it, for both views (`paste_document`, `paste_document_ranked`):
    the mark, the ``chosen`` lines in order with `PASTE_GAP` where lines were left out, and the record. With
    nothing chosen, line ``first`` is shown cut to ``budget`` (`cap_tokens`)."""
    n = len(lines)
    chosen = sorted(chosen)
    cut_line = False
    if chosen or not n:
        body = [(k, lines[k]) for k in chosen]
    else:
        words, cut_line = cap_tokens(lines[first], budget, count)
        body, chosen = [(first, words + (SELF_CHAT_CUT if cut_line else ""))], [first]
    out, prev = [], -1
    for k, words in body:
        if k > prev + 1:
            out.append(PASTE_GAP)
        out.append(words)
        prev = k
    if n and prev < n - 1:
        out.append(PASTE_GAP)
    tokens = int(count(body[0][1])) + 1 if cut_line else int(sum(cost[k] for k in chosen))
    return "\n".join([PASTE_DOC_MARK, *out]), {
        "lines": n, "shown_lines": len(chosen), "hits": sorted(int(h) for h in hits),
        "tokens": tokens, "whole": len(chosen) == n and not cut_line}


def paste_document_ranked(lines: list[str], sims: list[float], hits: list[int], count: Callable[[str], int],
                          budget: int) -> tuple[str, dict]:
    """Row A50's budgeted view (`docs/plan/endgame.md`, A50 "Amended 2026-10-05"; off unless `Mind.paste_budget`
    is set): as many of the paste's lines as fit in ``budget`` tokens, taken most similar to the question first
    (``sims``, each line's cosine to it, as recall computes one), then shown as `paste_document` shows its own
    choice -- in order, `PASTE_GAP` where lines were left out. `paste_document` grows a fixed `PASTE_DOC_TOKENS`
    from the recalled lines (``hits``) and their neighbours; this sizes the view to the room the context has.

    The budget holds what is shown, the gap marks included: lines picked far apart leave a `PASTE_GAP` line
    between every two, and at a few tokens each, hundreds of them would overrun a context sized to the token.
    So a line costs its tokens and its newline, plus the gap marks its taking adds (one where it starts a new
    run) or minus the one it removes (where it joins two runs). A paste that fits is shown whole; a line over
    what is left is passed for the next that fits, and when none fits the most similar is shown cut. The record
    is `paste_document`'s, with the recalled
    ``hits``, ``ranked`` (how many lines the similarity chose), the ``budget``, ``gaps`` and ``view_tokens``
    (the lines' tokens and the gap marks', which the budget bounds)."""
    n = len(lines)
    cost = [int(count(line)) + 1 for line in lines]
    gap = int(count(PASTE_GAP)) + 1
    order = sorted(range(n), key=lambda k: (-float(sims[k]), k))

    def gaps(runs: int, first: int, last: int) -> int:
        """The gap marks `_shown_document` writes for ``runs`` runs of lines from ``first`` to ``last``."""
        return 0 if not runs else runs - 1 + (first > 0) + (last < n - 1)

    taken = [False] * n
    chosen, used, runs, first, last = [], 0, 0, n, -1
    for k in order:
        joined = int(k > 0 and taken[k - 1]) + int(k < n - 1 and taken[k + 1])
        after = (runs + 1 - joined, min(first, k), max(last, k))
        step = cost[k] + gap * (gaps(*after) - gaps(runs, first, last))
        if used + step <= budget:
            taken[k] = True
            chosen.append(k)
            used += step
            runs, first, last = after
    text, record = _shown_document(lines, chosen, cost, hits, count, budget, order[0] if order else 0)
    return text, {**record, "ranked": len(chosen), "budget": int(budget), "gaps": gaps(runs, first, last),
                  "view_tokens": int(used)}


def parse_hops(value) -> int | str:
    """``1``, ``2`` or ``"learned"``, from a command line or a constructor, and a refusal else.

    One implementation, because ``Mind``, `scripts/chat.py` and `scripts/eval_mind.py` all take
    the setting and a value that means one thing here and another there is exactly the defect
    this project keeps finding (`docs/plan/failure-points.md`, shape 1).
    """
    if isinstance(value, str):
        text = value.strip().lower()
        if text == LEARNED:
            return LEARNED
        try:
            value = int(text)
        except ValueError:
            raise ValueError(f"hops is 1, 2 or {LEARNED!r}, got {value!r}") from None
    n = int(value)
    if n not in (1, 2):
        raise ValueError(f"hops is 1, 2 or {LEARNED!r}, got {value!r}: a third round of recall is not built, and a "
                         "parameter that silently does nothing past 2 is worse than a refusal")
    return n


def parse_hop_fire(value) -> tuple | None:
    """Row A31's fire rule from a command line or a constructor: ``"step:0"``, ``"p_abstain:0.3"``,
    ``"entropy:2.0:6"``, ``"p_abstain_band:0.02:0.075"`` (fires where ``lo <= p_abstain < hi``),
    ``"gate:0.4"`` (R4: `reader.FireGate`'s probability at the think step is at least 0.4; needs a
    reader with the gate), ``"random:0.15"`` (R4's control: fires on a draw seeded by the
    question text, at the gate's rate and without its choice) and ``"call:0.5"`` (the call route:
    the reader's trained `reader.CallHead` probability at the answer cue is at least 0.5; needs a
    reader with the head), the same as a tuple, or None; a refusal else. The reader's
    ``("rows", mask)`` is internal to `Mind._look_again` and is not spelled here.

    Parsed here, numpy-free, so ``Mind`` refuses a bad rule at construction rather than at the
    first question of a two-hour run; `reader.FireRule` checks it again where it is used.
    """
    if value is None:
        return None
    parts = [p.strip() for p in value.split(":")] if isinstance(value, str) else list(value)
    usage = ("a fire rule is 'step:<t>', 'p_abstain:<tau>', 'entropy:<tau nats>:<t_max>', "
             "'p_abstain_band:<lo>:<hi>' with 0 <= lo < hi <= 1, 'gate:<tau>' with 0 <= tau <= 1, 'random:<p>' "
             "with 0 < p <= 1 or 'call:<tau>' with 0 <= tau <= 1 (R0, R1, R2 of row A31, R1 with a ceiling, R4 and "
             f"its control, the call route), got {value!r}")
    if not parts or parts[0] not in HOP_FIRE_KINDS:
        raise ValueError(usage)
    kind = str(parts[0])
    try:
        if kind == "step" and len(parts) == 2 and float(parts[1]) == int(float(parts[1])) >= 0:
            return (kind, int(float(parts[1])))
        if kind == "p_abstain" and len(parts) == 2 and 0.0 <= float(parts[1]) <= 1.0:
            return (kind, float(parts[1]))
        if (kind == "entropy" and len(parts) == 3 and float(parts[1]) >= 0.0
                and float(parts[2]) == int(float(parts[2])) >= 0):
            return (kind, float(parts[1]), int(float(parts[2])))
        # nan fails every comparison and inf fails <= 1, so both are refused here as well.
        if kind == "p_abstain_band" and len(parts) == 3 and 0.0 <= float(parts[1]) < float(parts[2]) <= 1.0:
            return (kind, float(parts[1]), float(parts[2]))
        if kind in ("gate", "call") and len(parts) == 2 and 0.0 <= float(parts[1]) <= 1.0:
            return (kind, float(parts[1]))
        # 0 would be a control that never fires, which reads as "the hop did nothing".
        if kind == "random" and len(parts) == 2 and 0.0 < float(parts[1]) <= 1.0:
            return (kind, float(parts[1]))
    except (TypeError, ValueError):
        pass
    raise ValueError(usage)


def hop_fire_text(rule: tuple | None) -> str | None:
    """The spelling ``parse_hop_fire`` reads back, for artefacts: ``("entropy", 2.0, 6)`` is
    ``"entropy:2.0:6"``."""
    return None if rule is None else ":".join(str(p) for p in rule)


@dataclass
class Answer:
    """One answer and what it was built from.

    ``recalled`` is in the order the reader was given it -- oldest first, already truncated to
    what the reader can read -- so it is the evidence for the answer and not a superset of it.
    ``seconds`` is the wall time of the call; when several questions were asked in one batch it
    is that call's time divided by the batch.

    ``hops`` is how many rounds of recall produced it (1, 2, or ``"learned"``) and ``via`` maps
    each recalled entry id to the entry that pulled it in, ``"query"`` when the reader's own
    emitted query found it (row A12), ``"composite"`` when it came back in the reserved slot for
    what the system inferred (row A11), or None when the question's own key did. At ``hops=1``
    with nothing composed it is Nones and nothing else; ``Recall`` itself carries no round,
    because it is a contract in `types.py` that three packages are built against and the
    provenance of a recall is this module's business.

    ``query_key`` is the vector the reader asked the memory for at ``hops="learned"`` and
    ``query_sims`` every entry that vector brought back, by id, **including the ones the cap then
    left out** -- the diagnostic that says whether the hop failed because the query was wrong or
    because there was no room. Both are None/empty at every other setting, and also on a look the
    hop did not run on: at ``hop_when="second_look"`` a first-look answer carries ``hops="learned"``
    (the rule it was asked under) with ``query_key`` None (no query was emitted for it), which is
    how a reader of a record tells the look that hopped from the look that did not.

    ``p_abstain`` is how close this answer came to being a refusal: the probability the reader
    gave the abstention's first token at the first generated position
    (`reader.ReaderModel.generate_scored`). It is None when nothing was read (an empty recall
    abstains without a forward pass), when the reader is one that does not report it, and on an
    **ungated** bridge answer -- the bridge is a different model and has no such number. At
    ``bridge_gate="reader"`` the reader is asked first, so a bridge answer carries the reader's
    number too and it is the number the gate was decided on. ``second_look`` says this answer is
    the second of two, after the first refused.

    ``answerer`` is who put it into words, ``"reader"`` or ``"bridge"`` (row A14), and
    ``reconstructed`` is the reader's reconstruction of each recalled entry, in the same order
    as ``recalled``: what the bridge was actually shown, which is the only way to tell a wrong
    answer that was read wrong from one that was reconstructed wrong. It is None at
    ``answerer="reader"``, where nothing is reconstructed at ask time. On the chat route at
    ``self_chat="verbatim"`` (row A33 v5) the self slot's place holds the entry's stored words as shown
    (`self_chat_text`), not a reconstruction.

    ``bridge_gated`` says the **reader's gate** refused this question and the bridge was never
    asked it (row A14, ``bridge_gate="reader"``): ``text`` is then the reader's own refusal,
    ``abstained`` is True and ``answerer`` is still ``"bridge"``, because the arm is the bridge's
    and a refusal it was gated out of is the arm's refusal. False on a bridge answer the gate let
    through, and None where no gate ran -- the reader path, ``bridge_gate="none"``, and a
    question that recalled nothing, which no gate had to refuse.

    ``bridge_collapsed`` is the entry ids the recency collapse kept **out** of what the bridge was
    shown (``bridge_collapse``, row A14): each had a newer recalled told entry inside the memory's
    ``topic_sim`` of its own address, which is the rule sleep supersedes by. ``recalled`` is
    still the whole recall, so ``support_recalled`` and ``n_recalled`` mean what they always did;
    ``reconstructed`` is the survivors alone, in their order, which is what the model read. It is
    ``[]`` when the collapse ran and dropped nothing, and None wherever it did not run: the reader
    path, ``bridge_collapse=False``, the gold-text ceiling, and a question the gate refused or
    that recalled nothing -- where a ``[]`` would be counted as a question the collapse looked at.

    ``bridge_raw``, ``bridge_grounding`` and ``bridge_replaced`` are the bridge's grounding check
    (`bridge.grounding_score`): what the instruct model actually said, the fraction of its
    content words that the memory, the question or the history had supplied, and whether ``text``
    is therefore the refusal rather than what it said. All three are None on the reader path and
    on a bridge answer the check did not run on (a refusal, or ``grounding=0.0``). ``bridge_raw``
    is kept because the price of the check is the right answers it throws away, and a price
    nobody can count is a price nobody pays attention to.

    ``hops`` is 0 on an answer that recalled nothing because it was never asked to -- the
    ceiling arm's `Mind.answer_from_texts`, which is handed its words.

    ``route`` is which of the three things the turn was (decision 18): ``"ask"`` on everything
    that came through `ask`/`ask_many`, which is every number this project has measured, and
    ``"chat"`` on a reply from `converse`. It is on the answer and not only in the chat's
    records because the two are read differently -- an ``ask`` that says "I don't know." is row
    A3 working and a ``chat`` that says it is the assistant failing to do a task.

    ``from_memory`` is the chat route's label (`bridge.BridgeAnswer`): True when the reply's
    words came out of the entries it was shown, False when it recalled something and used none of
    it, None when it recalled nothing and on every ``ask``. It is not a check and replaces
    nothing: a request the memory has no bearing on is *supposed* to be answered without it.

    ``corrected`` and ``correction`` are row A19's corrector (``Mind.correct``, decision 26):
    what it produced, and the audit `jepa.mind.correct` returned for it -- which runs it
    replaced and with what, or which rule stopped it -- with the **draft it was given** under
    ``draft``, because `correct.py` takes the draft as an argument and does not repeat it in its
    own audit, and a corrected answer whose draft is gone cannot be read. Both are None wherever
    the corrector did not run: ``correct="off"``, a refusal (never corrected), a question that
    recalled nothing, every reply on the **chat** route (``converse`` -- a task answer is not a
    memory claim and there is no recalled spelling for it to disagree with), and row A14's
    gold-text ceiling (``answer_from_texts``, which recalls nothing and must keep bounding the
    round trip rather than the corrector).

    **``text`` is the corrected string, and this is the one thing that ever replaces it.** The
    difference from ``phrased`` above is not taste: a phrasing is a way of *saying* the answer
    and the span it was written from is still the answer, so it is a second field and every row
    stays scored on ``text``; a correction changes *which string the answer is* -- ``JW-8928``
    becomes ``WJ-8928`` -- and a row scored on the draft would be scoring the thing the
    mechanism exists to replace. So the corrected answer is ``text``, ``corrected`` is the same
    string as a record that the corrector ran, and ``correction["draft"]`` is what it was before.
    ``abstained`` is decided on the **draft** and never re-read from the corrected text, so a
    refusal is a refusal at either setting and ``_look_again`` asks again on exactly the
    questions it would have asked again on with the corrector off.

    ``tool_calls`` is row A17's record (decision 25): the calls the model made on the **chat**
    route, in order, each as `tools.ToolBox.run` recorded it -- the tool's name, the arguments the
    model sent, what it was shown back, any error, and whether it ran. None wherever no toolbox
    was attached, and ``[]`` on a chat turn that had one and called nothing. It is on the
    ``Answer`` and not only in the chat's records because the row is judged from it: a call that
    is not here is a call the model did not make, and the rubric credits nothing else.

    ``closed_book`` is row A18 and is None on every answer that came from the memory. It is
    ``"weights"`` on an answer produced by `Mind.ask_closed_book` with the consolidation adapter
    on -- the row's own number, read out of what sleep trained into weights -- and ``"base"`` on
    the same question through the same path with every adapter switched off, which is the row's
    floor. Such an answer recalled nothing because it was never allowed to: ``recalled`` is empty,
    ``hops`` is 0, and no key was computed for it at all.

    ``phrased`` and ``phrase_kept`` are decision 20's phrasing (``Mind.phrase``,
    `bridge.TextBridge.phrase_many`), and **``text`` is the reader's span either way**: the
    sentence is a second field and never an overwrite, so every number this project measures off
    ``text`` is the same number at both settings. ``phrased`` is what the model wrote,
    ``phrase_kept`` whether that sentence still contained the span, and ``said`` is the one of
    the two a person is shown. Both are None where no phrasing ran -- the setting off, a refusal
    (never phrased), and every bridge answer, which is a sentence already.

    ``hop_steps`` and ``hop_added`` are row A31's hop **during the answer** (``hop_when="during"``):
    the decode steps at which it fired and how many entries it put in front of the reader. They
    are None at every other setting, and ``[]``/0 on a during-ask that did not fire -- including
    one that recalled nothing and never reached the reader -- so a fire rate has every question
    of the arm in its denominator. At that setting ``via`` says ``"query"`` of what the hop added,
    ``recalled`` is the first round **then** those entries, in the order the reader was handed
    them (newest ranks), ``query_key`` is the vector the memory was asked for at the first firing
    (the seeded random one on A12's floor arm, one emitted over another memory on the shuffled
    control) and ``query_sims`` everything every firing found. ``hop_steps_first_look`` is set
    only on a second-look answer at that setting: the steps the refused first look fired at,
    which the answer that replaced it would otherwise take out of the record.
    ``hop_query_fallbacks`` is set only on the shuffled control: how many firings found no other
    memory's query to take and asked a seeded random vector instead. ``hop_dropped`` is the
    reader's count of entries the hop pushed out of, or could not fit into, its context
    (`reader.Generation.hop_dropped`): 0 whenever the reader's cap is this system's
    ``max_entries``, because `hop` leaves only the room there is. On a second-look answer both
    are summed over **both** looks' decodes, since they are costs and the first look paid too.

    ``hop_added_first_look`` is the same cost for entries, at ``hops="learned"`` and any
    ``hop_when``: set only on a second-look answer, it is how many entries the replaced first
    look's hop added (the during-hop's or the pre-answer hop's, counted the same way, by
    ``via == "query"``). ``hop_added`` and ``via`` stay the answer's own look, so they still
    describe ``recalled``; "entries added per question" is the two together.

    ``think_hidden`` and ``think_query`` are R4's dump path (``Mind(record_think=True)``): the
    reader's state at a think step fed at the answer cue of **this** answer's decode, and the
    query the head read off it, float32, in a decode where nothing fired. None on every other
    answer and on a question that recalled nothing (no decode ran). ``first_look`` is set on a
    second-look answer: the refused first look's own ``Answer``, so what that look recalled, its
    ``p_abstain`` and its think state are not lost when this one replaces it.

    ``bind_rejected`` and ``bind`` are row A14's binding check (M3, ``Mind(bind_check=True)``,
    `jepa.mind.bind`): whether the check turned this answer into a refusal, and its audit -- the
    subject it read off the question, which reconstructions carried the span, the bridge entry
    on a two-hop keep, the reason, and under ``draft`` the answer it judged (the corrected one,
    where the corrector ran). Both None wherever the check did not run: the setting off, a
    refusal, a question that recalled nothing, and the chat route. **A rejected answer is a
    refusal in every field a row is scored on** -- ``text`` is the refusal and ``abstained`` is
    True -- and it is the one exception to "``abstained`` is decided on the draft": the check
    exists to turn an answer into a refusal, and a rejection that A3 could not see would be a
    rejection nobody counted. It does **not** trigger the second look (`_look_again` skips it):
    the answer was read and then refused for whom it was about, and a wider recall of the same
    memory would hand the reader the same decoy.

    ``attr_rejected`` and ``attr`` are row A14's attribute check (M4, ``Mind(attr_check=True)``,
    `jepa.mind.attr`), with exactly the binding check's conventions: None wherever it did not
    run (off, a refusal -- including one the binding check made -- nothing recalled, the chat
    route); a rejection is a refusal in every scored field and is not re-asked by the second look.
    ``attr`` holds ``draft``, ``reason``, ``top`` (the question head's top probability), ``best``,
    ``carriers`` and ``scores`` (each carrier's agreement pe . pq), ``asked`` (the question head's
    top attribute) and ``tau``.

    ``call_prob`` and ``call_fired`` are row A31's call route (``hop_fire="call:<tau>"``): the
    probability the reader's `reader.CallHead` gave at the answer cue and whether this question
    called (fired at step 0). None at every other rule and on a question that recalled nothing
    (no decode ran, so nothing was decided). On a second-look answer both are the **first
    look's**: the second look does not decide again, it inherits (`Mind._look_again`). Under
    ``Mind(record_call=True)`` nothing decides: every look carries its own score, ``call_fired``
    is False, and a second-look answer's first-look score is ``first_look.call_prob``.

    ``about_self`` is row A33's: True on an ask answered from the self store (`about_self` fired,
    self-memory on), None everywhere else, so an answer from before the row reads as it did. Such
    an answer's ``via`` says ``"self"`` of every entry read out of that store. ``self_bind`` is row
    A33 v2's binding check on that route (`self_bind_audit`, plus the recalled ``ids``), None
    wherever it did not run.

    ``asked`` is row A40's (``Mind(clarify=True)``): the question the turn put back to the user
    **instead of** this answer, because a signal of `jepa.mind.clarify` fired; None everywhere
    else. ``text`` is left as the answer it would have given, so a scorer that reads ``text``
    scores what it always did and one that counts asks reads this field; the reply the user saw
    is ``asked``. On the chat route an underspecified request is asked about before any model
    call, and that ``Answer``'s ``text`` is the question too. At ``clarify_chat="tool"`` (v2) the
    chat route's ``asked`` is the question of the model's own ``ask_user`` call, and ``text`` is
    whatever prose came with the call.

    ``paste`` is row A42 v2's (``Mind(paste_mode=...)``), on a chat-route answer only: what each entry
    the model was shown was (``shown``: its id, its paste or None, and how it was shown -- its words,
    its paste's document, inside another entry's document, reconstructed, or a self entry's words), the
    pastes the recall hit (``pastes``), each document's record (`paste_document`), and ``rerouted``,
    True when the question would have gone to the ask route and went to chat because its recall hit a
    pasted entry. None everywhere else, so with the setting off every answer is what it was.

    ``text_read`` is decision 46's (row A54, ``Mind(reader_form="text")``), on an ask answer whose
    recall reached the text reader: ``form`` ("text"), ``reads`` (``"after-fetch"`` or ``"own"``),
    ``words_from`` (``text_words``), ``checks`` (what the binding, attribute and snap checks read),
    ``words`` -- the strings the text reader was handed, in ``recalled``'s order -- and ``as``, how
    each was made: ``"words"`` (the archive, or a pasted line's words), ``"reconstructed"`` (the
    entry had none, so the latent reader's reconstruction), or a mutant's mark. Under shape H on a
    look that hopped, ``latent_text`` and ``latent_p_abstain`` are the latent reader's own answer to
    the decode whose call fetched. None everywhere else. It is a class attribute set on the answer and
    not a dataclass field, so at ``reader_form="latents"`` every answer -- and every dump of one, field by
    field -- is what it was.
    """

    text: str
    recalled: list[Recall] = field(default_factory=list)
    abstained: bool = False
    seconds: float = 0.0
    question: str = ""
    hops: int | str = 1
    via: dict[int, int | str | None] = field(default_factory=dict)
    p_abstain: float | None = None
    second_look: bool = False
    query_key: np.ndarray | None = None
    query_sims: dict[int, float] = field(default_factory=dict)
    reconstructed: list[str] | None = None
    answerer: str = READER
    route: str = ASK
    from_memory: bool | None = None
    bridge_raw: str | None = None
    bridge_grounding: float | None = None
    bridge_replaced: bool | None = None
    bridge_gated: bool | None = None
    bridge_collapsed: list[int] | None = None
    phrased: str | None = None
    phrase_kept: bool | None = None
    corrected: str | None = None
    correction: dict | None = None
    tool_calls: list[dict] | None = None
    closed_book: str | None = None
    hop_steps: list[int] | None = None
    hop_added: int | None = None
    hop_steps_first_look: list[int] | None = None
    hop_added_first_look: int | None = None
    hop_query_fallbacks: int | None = None
    hop_dropped: int | None = None
    think_hidden: np.ndarray | None = None
    think_query: np.ndarray | None = None
    first_look: "Answer | None" = None
    call_prob: float | None = None
    call_fired: bool | None = None
    bind_rejected: bool | None = None
    bind: dict | None = None
    attr_rejected: bool | None = None
    attr: dict | None = None
    about_self: bool | None = None
    asked: str | None = None
    self_bind: dict | None = None
    paste: dict | None = None
    # Decision 46's record (see above): a class attribute and **not a field**, set on an answer only where a text
    # reader read it, so every field-by-field dump of an answer at reader_form="latents" is the bytes it was
    # (`tests/test_told_archive_offpath.py` pins them against the code before the archive).
    text_read = None

    @property
    def said(self) -> str:
        """What a person is shown: the phrasing when it kept the span, the span otherwise.

        Every scorer reads ``text`` and every transcript reads this, which is the whole of the
        arrangement: a sentence may be said and can never be measured, so decision 20's phrasing
        cannot move a row of the acceptance table by accident.
        """
        return self.phrased if (self.phrase_kept and self.phrased) else self.text


@dataclass
class TellResult:
    """What one input did to the memory: its sentences, one ``WriteResult`` each, and the
    ``Encoded`` they were written from (which an evaluator needs for its gold and shuffled
    controls, and which would otherwise have to be computed a second time)."""

    text: str
    sentences: list[str] = field(default_factory=list)
    writes: list[WriteResult] = field(default_factory=list)
    encoded: list[Encoded] = field(default_factory=list)

    @property
    def entry_ids(self) -> list[int]:
        return [w.entry_id for w in self.writes if w.entry_id is not None]


@dataclass
class PasteResult(TellResult):
    """What one paste did to the memory (`Mind.tell_paste`, row A42 v2): a `TellResult` whose
    ``sentences`` are the units written (`paste_units`) and ``paste`` the id every entry was marked with
    (``source`` is `paste_source` of it)."""

    paste: int = 0


# ----- row A55: the failure hunt's trace (design §5.1) ---------------------------------------------------------------
# `docs/plan/a55-failure-hunt-design.md` §5.1 lists what the failure ladder (`scripts/a55_attribution.py`) reads that no
# record kept: each piece's route and the plan's reading of it, every write with its store, every sleep's detail with
# the turn it fell in (the automatic ones inside `LatentMemory.observe` included), the retirements, and per answer what
# each look put before the model and what each check did with which draft. ``Mind(trace=True)`` writes all of it to
# ``last_turn["trace"]`` (`TurnTrace.record`), JSON values only. Off -- the default, and every shipped line -- nothing in
# this section runs and `turn_detail` is the turn it was, byte for byte (`scripts/a55_guard.py` replays it against the
# committed code). On, it only reads: no recall, no touch, no write, no clock tick, nothing a later turn could see.
TRACE_FIRST, TRACE_SECOND, TRACE_CHAT, TRACE_SELF_SLOT, TRACE_SELF = "first", "second", "chat", "self_slot", "self"
# How an entry before the model was shown (`TurnTrace` looks' ``shown_as``), beyond the chat view's own marks
# (`SHOWN_TEXT` ...): the latent reader's latents; a self entry's words read on the self route; one the self route's
# binding check held back (`self_bind_audit`); one with no words to read.
SHOWN_LATENTS, SHOWN_WORDS, SHOWN_UNBOUND, SHOWN_NO_WORDS = "latents", "words", "unbound", "no-words"
# What a store's instance held under a name `TurnTrace.hook` wraps, when it held nothing (the class's method).
_TRACE_UNSET = object()
# Why a piece took the chat route (`chat_why`): `route`'s rules read in its order, and the turn's own reasons first.
CHAT_TASK, CHAT_PASTE, CHAT_REFUSED, CHAT_REQUEST, CHAT_NO_FIRST_PERSON, CHAT_GREETING, CHAT_OTHER = (
    "whole-turn-task", "paste", "gate-refused", "request", "no-first-person", "greeting", "other")


def chat_why(piece: str, *, plan: str | None, rerouted: bool, refused: bool) -> str:
    """Why ``piece`` went to the chat route, read after the fact: a whole-turn task (the plan took the message whole),
    a recall that hit a paste (row A42 v2), a statement the write gate refused (decision 18's tie-break), then `route`'s
    own rules in their order -- a request (`is_request`), a question with no first-person word (`about_the_user`), a
    greeting -- and "other" (row A40's clarify rule, an empty piece). A reading only: nothing routes by it."""
    if plan == "whole":
        return CHAT_TASK
    if rerouted:
        return CHAT_PASTE
    if refused:
        return CHAT_REFUSED
    if is_request(piece):
        return CHAT_REQUEST
    if is_question(piece) and not about_the_user(piece):
        return CHAT_NO_FIRST_PERSON
    said = words(piece)
    if said and said[0] in GREETINGS and not any(w in FIRST_PERSON for w in said):
        return CHAT_GREETING
    return CHAT_OTHER


def _jsonable(x):
    """``x`` with numpy scalars as Python numbers and tuples as lists, so a trace is JSON."""
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    if isinstance(x, np.ndarray):
        return [_jsonable(v) for v in x.tolist()]
    return x


def _via_of(answer: Answer, entry_id: int):
    via = (answer.via or {}).get(entry_id)
    return int(via) if isinstance(via, (int, np.integer)) and not isinstance(via, bool) else via


def _look(answer: Answer, kind: str, recalls: list, shown_as: list[str]) -> dict:
    sims = {r.entry_id: round(float(r.sim), 6) for r in answer.recalled}
    ids = [int(r.entry_id) for r in recalls]
    return {"kind": kind, "ids": ids, "sims": [sims.get(i) for i in ids], "via": [_via_of(answer, i) for i in ids],
            "shown_as": list(shown_as)}


def _ask_look(answer: Answer, kind: str) -> dict:
    """One look of the ask route on the told store: every recalled entry, in the order the reader was handed them --
    the latents, or (decision 46) the text reader's words or reconstructions, entry for entry."""
    read = answer.text_read
    kinds = list((read or {}).get("as") or ())
    if len(kinds) != len(answer.recalled):
        kinds = [SHOWN_RECONSTRUCTED if answer.answerer == BRIDGE else SHOWN_LATENTS] * len(answer.recalled)
    return _look(answer, kind, list(answer.recalled), kinds)


def _self_look(answer: Answer) -> dict:
    """The self route's look: every entry it recalled, each read as words, held back by the binding check, or with no
    words to read -- or, off ``self_verbatim``, as latents (the told slot among them)."""
    audit = answer.self_bind or {}
    unbound = {i for i, ok in zip(audit.get("ids") or (), audit.get("bound") or ()) if not ok}
    verbatim = answer.answerer == BRIDGE
    kinds = []
    for r in answer.recalled:
        if not verbatim:
            kinds.append(SHOWN_LATENTS)
        elif not r.debug_text:
            kinds.append(SHOWN_NO_WORDS)
        else:
            kinds.append(SHOWN_UNBOUND if r.entry_id in unbound else SHOWN_WORDS)
    return _look(answer, TRACE_SELF, list(answer.recalled), kinds)


def _chat_looks(answer: Answer) -> list[dict]:
    """The chat route's looks: the told entries the chat model was shown, each as it was shown (row A42 v2's view,
    ``Answer.paste["shown"]``; with no paste mode, the recall less what the recency collapse dropped), and apart from
    them the self slot (row A33)."""
    by_id = {r.entry_id: r for r in answer.recalled}
    if answer.paste is not None:
        shown = [(int(v["id"]), str(v["as"])) for v in answer.paste.get("shown") or () if int(v["id"]) in by_id]
    else:
        gone = set(answer.bridge_collapsed or ())
        shown = [(int(r.entry_id), SHOWN_SELF if _via_of(answer, r.entry_id) == VIA_SELF else SHOWN_RECONSTRUCTED)
                 for r in answer.recalled if r.entry_id not in gone]
    told = [(i, how) for i, how in shown if how != SHOWN_SELF]
    mine = [(i, how) for i, how in shown if how == SHOWN_SELF]
    looks = [_look(answer, TRACE_CHAT, [by_id[i] for i, _ in told], [how for _, how in told])]
    if mine:
        looks.append(_look(answer, TRACE_SELF_SLOT, [by_id[i] for i, _ in mine], [how for _, how in mine]))
    looks[0]["dropped"] = [int(i) for i in answer.bridge_collapsed or ()]
    return looks


def _checks(answer: Answer, look: str | None = None) -> list[dict]:
    """Every check that ran on ``answer``, **in the order it ran**, with the draft it was handed, what it did and what
    it passed on (``output``): ``"refused"`` (it turned the answer into the refusal), ``"changed"`` (the snap corrector
    rewrote it; the self route's binding check held back some of the entries it would have read) or None (it let the
    answer stand, and its output is its draft).

    The order is the pipeline's: the self route's binding check, which chooses what the bridge reads
    (`Mind._ask_self_verbatim`); the bridge's grounding check, inside `TextBridge.answer_many`, which replaces an answer
    the shown words do not ground with the refusal (``bridge_raw`` is what the model said, ``bridge_replaced`` whether
    it was replaced; on the ask route it runs only at answerer="bridge", before the corrector); then `Mind._answers`'
    snap corrector, binding check and attribute check, each judging what the one before passed on. A check that
    refused is the last to act: a refusal is never judged again.

    The self route's binding check has no draft of its own -- with nothing bound no model is asked -- so its draft is
    the words of the entries it held back (``withheld``, each with its id, so a reader of the trace can keep the
    holders among them), and its output is what the bridge said over the entries it bound."""
    out = []
    if answer.self_bind is not None:
        audit = answer.self_bind
        bound = [bool(b) for b in audit.get("bound") or ()]
        ids = list(audit.get("ids") or ())
        held = {i for i, ok in zip(ids, bound) if not ok}
        withheld = [(int(r.entry_id), r.debug_text) for r in answer.recalled if r.entry_id in held and r.debug_text]
        acted = None if not withheld else ("refused" if not any(bound) else "changed")
        output = None
        if acted == "refused":
            output = answer.text
        elif acted == "changed":
            output = answer.bridge_raw if answer.bridge_raw is not None else answer.text
        out.append({"name": "self_bind", "acted": acted, "draft": " ".join(w for _, w in withheld) or None,
                    "output": None if output is None else str(output),
                    "withheld": [[i, str(w)] for i, w in withheld]})
    if answer.bridge_raw is not None and (answer.bridge_grounding is not None or answer.bridge_replaced):
        replaced = bool(answer.bridge_replaced)
        out.append({"name": "grounding", "acted": "refused" if replaced else None, "draft": str(answer.bridge_raw),
                    "output": str(answer.text) if replaced else str(answer.bridge_raw),
                    "score": answer.bridge_grounding})
    if answer.correction is not None:
        draft = answer.correction.get("draft")
        changed = answer.corrected is not None and draft is not None and str(answer.corrected) != str(draft)
        out.append({"name": "snap", "acted": "changed" if changed else None,
                    "draft": None if draft is None else str(draft),
                    "output": None if answer.corrected is None else str(answer.corrected)})
    for name, audit, refused in (("bind", answer.bind, answer.bind_rejected), ("attr", answer.attr,
                                                                                 answer.attr_rejected)):
        if audit is not None:
            draft = audit.get("draft")
            out.append({"name": name, "acted": "refused" if refused else None, "draft": draft,
                        "output": str(answer.text) if refused else draft})
    if look is not None:
        for c in out:
            c["look"] = look
    return out


def answer_trace(answer: Answer) -> dict:
    """One answer as the failure ladder reads it (design §5.1): its route and store, every look -- the refused first
    look and the second on the ask route, the chat view and its self slot, the self route's recall -- with each entry's
    id, cosine, ``via`` and how it was shown; the call and the hop (row A31); what the text reader read (decision 46);
    every check with its draft and output, in the order the checks ran (the refused first look's before the second
    look's). Read off the finished ``Answer``; nothing is recomputed."""
    first = answer.first_look
    if answer.route == CHAT:
        looks = _chat_looks(answer)
    elif answer.about_self:
        looks = [_self_look(answer)]
    elif first is not None:
        looks = [_ask_look(first, TRACE_FIRST), _ask_look(answer, TRACE_SECOND)]
    else:
        looks = [_ask_look(answer, TRACE_FIRST)]
    checks = ([] if first is None else _checks(first, look=TRACE_FIRST)) + _checks(answer)
    return _jsonable({
        "route": answer.route, "about_self": answer.about_self, "answerer": answer.answerer,
        "abstained": bool(answer.abstained), "second_look": bool(answer.second_look), "text": answer.text,
        "said": answer.said, "asked": answer.asked, "from_memory": answer.from_memory, "looks": looks,
        "call_fired": answer.call_fired, "call_prob": answer.call_prob, "hop_added": answer.hop_added,
        "hop_added_first_look": answer.hop_added_first_look,
        "first_look_call_fired": None if first is None else first.call_fired,
        "text_read": answer.text_read, "first_look_text_read": None if first is None else first.text_read,
        "bridge_raw": answer.bridge_raw, "bridge_grounding": answer.bridge_grounding,
        "bridge_replaced": answer.bridge_replaced, "checks": checks})


def _entry_words(store: LatentMemory, entry_id) -> str | None:
    """The words a store keeps for one live entry: the told archive (decision 38), a pasted line's, else the debug
    text a self entry is read from (row A33 v2). None for an id that no longer resolves."""
    if entry_id is None:
        return None
    for part in (store.fast, store.slow):
        for m in part.meta:
            if m.entry_id == entry_id:
                return m.told_text or m.kept_text or m.debug_text
    return None


class TurnTrace:
    """One turn's trace (row A55, design §5.1), built while the turn runs and written by `record`.

    ``pieces``: per piece of the message, its words, the route it would take on its own (``where``), the plan's reading
    (``"whole"`` inside a message the plan took whole, ``"tell"`` told inside it, ``"ask"`` sent to ask by it, None
    where the plan left the piece to its own route or there is no plan), the route it ended on, the index of the answer
    it got (None for a told piece), and on the chat route why (`chat_why`). ``continuation`` is the answer of row A43's
    continuation, for a turn every piece of which was told. ``writes``: every write, in order, told (`_record_writes`'
    rows) and self (`Mind.remember_reply`), each with its store, the gate's worth and the words its entry keeps right
    after it. ``sleeps``: every sleep that fell in the turn, in either store, with its detail -- superseded
    ``[old, newer]`` and merged ``[folded, kept]`` pairs (the folded id first, where `SleepReport.detail` puts the
    survivor first), evicted and consolidated ids, and the consolidated ids whose route was recall (retrieval use).
    ``touches``: every recall that counted its entries as used (``touch``, the third consolidation route), with the
    ids it returned. ``retirements``: the rows the turn added to `Mind.retirements`. Each write, sleep and touch
    carries ``seq``, its place among the turn's events, so two arms' stores can be compared event by event (A55's G2
    under shape T, where the text reader's own fetch touches other entries than the latent reader's).

    The sleeps and touches are caught by wrappers on each store's ``_sleep`` and ``recall`` for the length of the turn
    (`hook`, `unhook`): the automatic sleep inside `LatentMemory.observe` and `Mind.sleep`'s both go through ``_sleep``,
    every recall goes through ``recall``, and each wrapper hands back what it was handed. The one touch made past the
    wrapper, `Mind._recall_told`'s under ``attr_rerank``, is handed to `touch` as the wrapper hands its own."""

    def __init__(self, mind: "Mind") -> None:
        self.mind = mind
        self.pieces: list[dict] = []
        self.continuation: int | None = None
        self.writes: list[dict] = []
        self.sleeps: list[dict] = []
        self.touches: list[dict] = []
        self.n_retirements = len(mind.retirements)
        # (store, name, what the instance held under that name before the hook, or `_TRACE_UNSET`)
        self._hooked: list[tuple] = []
        self._events = 0

    def _seq(self) -> int:
        """The next event's place in the turn."""
        self._events += 1
        return self._events

    # the sleeps and the touches
    def hook(self) -> None:
        stores = [("told", self.mind.memory)] + ([("self", self.mind.said)] if self.mind.said is not None else [])
        for name, store in stores:
            inner, recall = store._sleep, store.recall

            def traced(t, _inner=inner, _name=name):
                report = _inner(t)
                self.sleeps.append({**self.sleep_event(report, _name), "seq": self._seq()})
                return report

            def touched(*args, _recall=recall, _name=name, **kw):
                got = _recall(*args, **kw)
                if kw.get("touch", True):
                    self.touch(_name, got)
                return got

            for attr in ("_sleep", "recall"):
                self._hooked.append((store, attr, vars(store).get(attr, _TRACE_UNSET)))
            store._sleep, store.recall = traced, touched

    def touch(self, store: str, recalls: list) -> None:
        """One recall that counted its entries as used, with the ids it returned (none, no touch): the recall wrapper's
        (`hook`), and the one `Mind._recall_told` makes by hand under ``attr_rerank``, whose pool is recalled untouched
        and whose kept entries are counted after."""
        if recalls:
            self.touches.append({"store": store, "ids": [int(r.entry_id) for r in recalls], "seq": self._seq()})

    def unhook(self) -> None:
        for store, attr, before in reversed(self._hooked):
            if before is _TRACE_UNSET:
                if attr in vars(store):
                    delattr(store, attr)
            else:
                setattr(store, attr, before)
        self._hooked = []

    @staticmethod
    def sleep_event(report: SleepReport, store: str) -> dict:
        d = report.detail or {}
        routes = list(d.get("consolidated_routes") or ())
        return {"store": store, "superseded": [[int(a), int(b)] for a, b in d.get("superseded") or ()],
                "merged": [[int(folded), int(kept)] for kept, folded in d.get("merged") or ()],
                "evicted": [int(i) for i in d.get("evicted_ids") or ()],
                "consolidated": [int(i) for i in d.get("consolidated_ids") or ()],
                "recall_consolidated": [int(i) for i, route in zip(d.get("consolidated_ids") or (), routes)
                                        if route == "recall"]}

    # the pieces
    def read(self, pieces: list[str], wheres: list[str] | None, plan: dict | None) -> None:
        """The message as `turn_detail` read it, before anything is routed; once a turn."""
        if self.pieces:
            return
        for i, piece in enumerate(pieces):
            if plan is None:
                reading = None
            elif plan.get("whole"):
                reading = "tell" if i in (plan.get("tell") or ()) else "whole"
            else:
                reading = "ask" if i in (plan.get("ask") or ()) else None
            self.pieces.append({"words": str(piece), "where": None if wheres is None else str(wheres[i]),
                                "plan": reading, "route": None, "answer": None, "why": None, "rerouted": False,
                                "refused": False, "noted": False})

    def route(self, owners: list[int], where: str, *, answer: int | None = None, rerouted: bool = False,
              refused: bool = False, noted: bool = False) -> None:
        for i in owners:
            if 0 <= i < len(self.pieces):
                self.pieces[i].update({"route": str(where), "answer": answer, "rerouted": bool(rerouted),
                                       "refused": bool(refused), "noted": bool(noted)})

    # the writes
    def told_write(self, row: dict, entry_words: str | None, worth: float | None = None) -> None:
        self.writes.append({"unit": row["sentence"], "action": row["action"], "entry_id": row["entry_id"],
                            "old_id": row.get("old_id"), "route": row["route"], "outcome": row.get("outcome"),
                            "store": "told", "worth": None if worth is None else float(worth),
                            "entry_words": entry_words, "seq": self._seq()})

    def self_write(self, said: str, got: WriteResult, entry_words: str | None) -> None:
        self.writes.append({"unit": said, "action": got.action, "entry_id": got.entry_id, "old_id": None,
                            "route": "self", "outcome": None, "store": "self",
                            "worth": None if got.worth is None else float(got.worth), "entry_words": entry_words,
                            "seq": self._seq()})

    def record(self, answers: list[Answer]) -> dict:
        """The trace as JSON values: the pieces with each one's answer's store (``about_self``) and, on chat, why."""
        traced = [answer_trace(a) for a in answers]
        for p in self.pieces:
            got = traced[p["answer"]] if p["answer"] is not None and p["answer"] < len(traced) else None
            p["about_self"] = None if got is None or p["route"] != ASK else got["about_self"]
            if p["route"] == CHAT:
                p["why"] = chat_why(p["words"], plan=p["plan"], rerouted=p["rerouted"], refused=p["refused"])
        rows = self.mind.retirements[self.n_retirements:]
        return _jsonable({"pieces": self.pieces, "continuation": self.continuation, "answers": traced,
                          "writes": self.writes, "sleeps": self.sleeps, "touches": self.touches,
                          "retirements": [{"entry_id": r.get("entry_id"), "retired": r.get("retired"),
                                           "why": r.get("why")} for r in rows]})


class Mind:
    """Tell it things, ask it questions, let it sleep.

    ``k`` is how many entries a question recalls; ``sleep_every`` is how many *sentences told*
    trigger a sleep on the clock (None for the memory's buffer trigger alone).

    ``hops`` is 1, 2 or ``"learned"`` and **defaults to 1**, which is the behaviour every number
    measured before 2026-09-19 was produced with: one round of recall on the question's key. At 2
    each recalled entry recalls again from its own key and the two rounds are merged (``expand``).
    ``expand_k`` is how many *other* entries each first-round entry may pull in and
    ``expand_decay`` discounts what it pulls, because an entry found through a bridge is one step
    further from the question than one the question found itself. At ``"learned"`` the second
    round is keyed by the vector the reader emits after reading the first (``hop``), ``hop_k`` is
    how many entries that vector may bring back and ``hop_min_sim`` is the floor it is brought
    back over. Its default, ``DEFAULT_HOP_MIN_SIM``, is nearly rank-only: the head is trained to
    rank the answer fact's key first, not to reach a cosine, and on this checkpoint the emitted
    query sits at 0.07-0.42 cosine from the answer fact and at 0.14 (median) from the best wrong
    entry (`docs/log/diag-hop.md`), so the first round's 0.5 floor silenced every hop
    (`docs/log/mind-eval-hop.md`) and no floor separates the two cleanly; ``hop_k`` and the
    training-size cap do the limiting. None means the first round's own floor, kept as an
    explicit choice. ``hop_when`` says **which look** that round runs on: ``"second_look"`` (the
    default) only inside ``_look_again``, after the reader has refused, so a first look is exactly
    a ``hops=1`` ask and no reader pass is spent emitting a query for a question that was already
    answered; ``"always"`` on every ask, which is the behaviour `docs/log/mind-eval-hop3.md`
    measured and which cost A1 0.091 for its two-hop gain. It is read only at ``hops="learned"``;
    1 and 2 ignore it. With ``second_look`` off, ``"second_look"`` means the hop never runs --
    ``hop_runs`` says so -- rather than being quietly promoted to every ask. All of them live on
    ``Mind`` and not in
    ``MemoryConfig``: the memory stores and finds vectors, and how many rounds of finding make an
    answer is the assembly's decision, so a memory file is not stamped with it and any setting can
    be tried on a memory already written.

    ``recall_min_sim`` overrides ``MemoryConfig.recall_min_sim`` for every question this ``Mind``
    asks, and is here for the same reason: a floor is a retrieval setting, not a property of what
    was stored, and overriding it here leaves the memory file's own configuration alone.
    ``abstain_threshold`` and ``second_look`` are the two refusal knobs described at the top of
    this module. All three default to None/False, which is the behaviour of every number measured
    before 2026-09-19.

    ``random_query_seed`` is **A12's floor arm and nothing else** (``random_query``): given a
    seed, the reader is not asked for the next recall's key at all and each question hops on a
    seeded random unit vector instead. None -- the default -- is the system. At
    ``hop_when="during"`` the reader still emits its query (the think step is part of the
    decode) and the fetch replaces it by the random one before the memory is asked, so the floor
    arm is the same decode asking for nothing in particular.

    ``record_think`` is R4's dump path and no part of the system: every reader decode also feeds
    a think token at the answer cue, masks it, fires nothing, and leaves the state and the query
    on the ``Answer`` (``think_hidden``, ``think_query``) for `scripts/fit_fire_gate.py`. Refused
    at ``answerer="bridge"`` and at ``hop_when="during"`` unless ``hop_max=0``.

    ``record_call`` is the call route's score-only path, likewise no part of the system: at
    ``hop_when="during"``, ``hop_fire="call:<tau>"`` and ``hop_max=0`` (refused anywhere else)
    every decode scores `reader.CallHead` at the answer cue, masks the column and fires nothing,
    leaving ``call_prob`` on the ``Answer`` and ``call_fired`` False. The looks are the call arm's
    for a question that does not call -- first look at ``k``, second look hop-off's full width --
    and a second-look answer keeps **its own** score, the first look's being on ``first_look``.

    ``hop_when="during"`` is row A31: the pre-answer round never runs, and the reader's decode may
    stop inside the answer, emit its query from a think token and have the memory asked
    (`reader.ReaderModel.generate_scored`). ``hop_fire`` is when (``"step:<t>"``,
    ``"p_abstain:<tau>"``, ``"entropy:<tau>:<t_max>"``, ``"gate:<tau>"``, ``"random:<p>"``,
    ``"call:<tau>"``; required at that setting; `parse_hop_fire`),
    ``hop_place`` where the entries go (``"rebuild"`` or ``"tail"``), ``hop_max`` how many times
    per decode, and ``hop_reads_nothing`` / ``hop_shuffle_query`` the two controls (the think step
    with no fetch; a query the reader emitted over another memory, `_read_during`). What the
    query is recalled against is `hop`'s rule --
    told entries only, ``hop_k``, ``hop_min_sim``, the reader's context -- and not a second copy
    of it. Every one of these is refused at another ``hop_when``, where it would do nothing.

    ``answerer`` is ``"reader"`` (the default, and the system every closing number was measured
    on) or ``"bridge"`` (row A14). At ``"bridge"`` a ``bridge`` -- a `bridge.TextBridge` -- must
    be given, here or through `Mind.load`; a bridge answerer with no bridge is refused rather
    than quietly falling back to the reader, which would report A14's bars met by the arm A14
    exists to compare against. A bridge may also be attached at ``answerer="reader"``, and then
    it answers only what is asked of it explicitly (``ask(..., answerer="bridge")``,
    ``answer_from_texts``): that is how one loaded ``Mind`` runs both of A14's arms and its
    ceiling over one memory, with the reader loaded once.

    ``bridge_gate`` is who decides *whether* to answer at ``answerer="bridge"``: ``"reader"``
    (the default) puts the latent reader's own refusal in front of the bridge, ``"none"`` asks
    the bridge everything that recalled something. It is inert at ``answerer="reader"``, where
    the reader is already the whole answerer, and is recorded at either setting so an artefact
    never has to be read as one from before the gate existed.

    ``bridge_collapse`` (True by default) shows the bridge **one told entry per topic**: among
    what a question recalled, a told entry with a newer told entry inside the memory's
    ``topic_sim`` of its address is not reconstructed (``collapse``). It is the memory's own
    supersession rule read at ask time, and it is on because the bridge cannot do recency for
    itself -- 0.315 of changed-fact questions answered from the stale value against the reader's
    0.183 (`docs/log/mind-eval-bridge-rescored.md`). Inert at ``answerer="reader"`` and on the
    gold-text ceiling, and recorded at every setting for the reason ``bridge_gate`` is.

    ``phrase`` (decision 20, off by default) writes a reader answer out as a sentence: after the
    reader answers a memory question with a span, the bridge -- which at ``bridge_lm="self"`` is
    the reader's own model with its adapters off -- is asked to say that span as one plain
    sentence, and the sentence is kept only if it still contains the span
    (`bridge.TextBridge.phrase_many`). ``Answer.text`` stays the span whatever happens and
    ``Answer.said`` is what a person is shown, so a transcript reads as English and every
    acceptance row is still scored on exactly what the reader said. It needs a bridge and is
    refused at ``answerer="bridge"``, where the answer is a sentence already.

    ``correct`` (row A19, decision 26) is ``"off"`` (the default, and every number measured
    before 2026-09-21), ``"snap"`` or ``"denoise"``: after a question has been answered and
    **only where the answer is not a refusal**, the entries it recalled are reconstructed and
    the answer is corrected against them (`jepa.mind.correct`). ``"denoise"`` is a model pass
    and needs a bridge that can rewrite -- at ``bridge_lm="self"`` that is the reader's own
    weights with the adapters off, which is the arm the bench measured -- and asking for it
    without one is a ``TypeError`` here rather than a silent fall back to ``"snap"``, which
    would report row A19's bar met by the arm it has to beat. Unlike ``phrase`` this replaces
    ``Answer.text`` (see ``Answer``), which is why it is off unless a run asks for it.

    ``bind_check`` (row A14, M3, off by default) keeps an answer only if a reconstruction of a
    recalled entry that carries the span, or that entry's bridge, names the question's subject
    (`jepa.mind.bind`, which defines all three terms); otherwise the answer becomes this
    system's refusal and says so in ``Answer.bind_rejected``. It runs after the corrector, on
    the answer the corrector left, and before the phrasing, so a rejected span is never written
    out as a sentence; it reuses the corrector's reconstructions when both are on. Off, nothing
    it touches is computed and every answer is the one it was before it existed.

    ``tell_unit`` (row A14 T1; ``"sentence"`` by default, ``"cue-merge"``, ``"line"``, and T2's
    ``"retire"``) is what one memory entry is when a line is told; `tell_many` says exactly what
    each writes (``TELL_UNITS``). ``retire_floor`` is read only at ``"retire"``, and so is
    ``retire_attr_theta`` (row A14 T3; None is T2's rule): with it, the nearest same-subject
    candidate above the floor is retired only if the attribute probe (``attr_path``) reads the
    same attribute off both keys, cos(pe_new, pe_old) >= theta (`_retire_for`). ``retire_scorer``
    (row A14 T5; a `jepa.mind.supersede` file or scorer, with ``attr_path``) replaces the cue: every
    written sentence scores its same-subject candidates and retires the best at or above the
    scorer's threshold (`_retire_scored`).

    ``attr_rerank`` (row A14 R7b, off by default; lambda, with ``attr_rerank_m`` and
    ``attr_rerank_path``) rescores the first round's top-M told entries by cos + lambda·(pe·pq)
    and keeps ``k`` (`_recall_told`); None or 0 is recall exactly as before.

    ``attr_check`` (row A14, M4, off by default; ``attr_path`` the probe, ``attr_tau`` its cut)
    runs right after the binding check, on the answers it kept, reusing the same
    reconstructions: the answer is refused when every reconstruction carrying it is about another
    attribute than the question asks (`jepa.mind.attr`). The keys the probe reads are the frozen
    backbone's, **computed from the reconstructed entry texts** and the question -- not the
    stored entry keys, which a sleep may have merged or interpolated (a composite's key sits
    between its parents') and which a `Recall` does not carry; the probe was fitted on keys of
    told sentences, and a reconstruction is the system's own copy of one. Off, nothing is
    computed.

    ``consolidate_weights`` (row A18, off by default) makes a sleep do one more thing after the
    memory's own consolidation and after composition: the entries that were consolidated *in that
    sleep* are reconstructed by the reader, and the reader's third adapter takes
    ``consolidate_steps`` gradient steps of plain next-token prediction on those sentences at
    ``consolidate_lr`` (`consolidate.ConsolidationAdapter`). ``consolidate_rank`` overrides the
    adapter's shape and is None for the module's own default. What it buys is `ask_closed_book`:
    the same questions with the memory switched off entirely, answered out of weights. It needs a
    reader that can carry the adapter and is refused by one that cannot, rather than quietly not
    training. Nothing measured through recall can move with it, because exactly one adapter
    applies at a time and a reading pass is under a different one.

    ``edit_weights`` (row A18 E1, off by default, exclusive with ``consolidate_weights``) makes
    the same step a closed-form edit instead (`jepa.mind.edit`): ``edit_kw`` goes to
    `reader.MindReader.attach_editor`, and ``Mind.edit_split`` (set by the caller) turns the
    consolidated entry ids into facts. `ask_closed_book` then reads base + edits.

    ``compose`` and its four settings are row A11's, and unlike ``hops`` they are **not** this
    object's own: they are written through to ``MemoryConfig``, because composition changes what
    is stored and a memory file has to say whether it holds composites. Each one is None by
    default and then means "leave the memory's own setting alone"; given, it overrides, and the
    override is re-applied whenever this ``Mind`` is handed another memory, so loading a file does
    not silently turn the mechanism off mid-session. ``compose_slots`` is the exception and *is*
    this object's own, for the reason every retrieval setting is: it says how many composites may
    be read beside the told entries, not what is stored, and 0 turns the reserved slot off. It
    costs nothing on a memory that holds no composites, which the memory answers in O(1).

    ``self_memory`` (row A33, off by default) gives this ``Mind`` a second store, ``said``: a
    `LatentMemory` with no write gate (the gate was fitted on what people say), its own clock and
    its own sleep, written only by `remember_reply` -- which only `turn_detail` calls -- with one
    entry per reply through the same encoder. A told line can never update, strengthen or relabel
    a self entry, or the reverse, because they are never in one store; the told clock and A2's
    recency are untouched. Told recall is unchanged. The ask route reads the self store only when
    `about_self` fires, at ``k`` plus one reserved told slot (`_ask_self`), and `converse` gets
    one self slot while there is room. ``self_recall`` is ``"rule"`` for that and ``"never"`` /
    ``"always"`` for the row's mutants M2 and M3. Off, ``said`` is None and not one line of any
    path above runs differently. To take the row out, delete the attribute.

    Row A33 v2 adds three flags on that store, each off by default; with all three off every path
    is v1's. ``self_verbatim`` keeps each self entry's text beside its key and latents (the self
    store's ``keep_debug_text``, saved and loaded with it) and answers the self route from that
    text: the store recalled by the key exactly as before, then the recalled entries' words read by
    the bridge, the answerer of `scripts/eval_self.py`'s ``ceiling_text`` arm
    (`_ask_self_verbatim`). It is the one exception to "the memory stores only vectors", made for
    the assistant's own output: told entries stay latent-only. ``self_bind`` (needs
    ``self_verbatim``) reads only the recalled entries whose request line names the question's
    object (`self_bind_audit`, at ``self_bind_theta``, `SELF_BIND_THETA` by default) and abstains
    when none does. ``self_route="v2"`` decides which questions go to the self store by
    `about_self_v2` instead of `about_self`, in `ask_many` and in `turn_detail`'s reroute alike.
    ``self_route="v3"`` (row A33 routing v3) decides it by a learned head on the question's key,
    ``self_route_head`` (`load_self_route_head`; `scripts/train_self_route.py` writes it): a
    question goes to the self store when the head's score is at least its cut
    (`_self_route_fires`). The head is read only there, and is refused when it was fitted on
    another encoder's keys. ``self_route="v4"`` (row A33 routing v4) is the same kind of head on the
    reader's own language model's state, adapters off (`load_self_route_head_v4`;
    `scripts/self_route_probe.py --mode fit` writes it): one batched forward per routed batch of
    questions, in `ask_many` and in `turn_detail`'s reroute (`_self_route_v4_fires`), its price kept in
    ``self_route_cost``.

    ``self_chat`` (row A33 v5) is what `converse`'s self slot shows. ``"reconstruct"``, the default, is
    the reader's reconstruction of the entry's latents, as every route reads an entry and as A33 v4 was
    measured. ``"verbatim"`` (needs ``self_verbatim``) is the entry's kept text, capped at
    `SELF_CHAT_MAX_TOKENS` of the bridge's tokens and marked as the assistant's own earlier reply
    (`self_chat_text`); it is never reconstructed, and an entry with no text (saved before
    ``self_verbatim``) is recalled and not shown. Told entries and the ask route are what they were.

    ``tell_voice`` (row A34, ``"off"`` by default) is who acknowledges a tell turn. Off, it is the
    fixed strings of `fixed_ack`, byte for byte. ``"on"`` asks the bridge (`TextBridge.ack_many`)
    for one sentence from the told words, what each write did (`ack_outcome`) and, for an update,
    the old value -- read **before** the write, without touching anything, and reconstructed by
    the reader (`_ack_capture`). A cut or failed reply is the fixed string. ``"mutant"`` is the
    row's control: the outcomes permuted by `ACK_MUTANT` before the bridge sees them. Voiced, a
    sentence the write gate refuses stays a tell turn and is acknowledged as refused, instead of
    decision 18's tie-break sending it to conversation. An acknowledgement is never written to the
    self store.

    ``clarify`` (row A40 v1, off by default) lets `turn_detail` answer a question with a question
    when a signal of `jepa.mind.clarify` fires -- two people of the asked relation recalled, a
    cueless conflict (with the attribute probe), nothing known (nothing recalled, or ``p_abstain
    >= clarify_tau``; the reader's own refusal without a tau), or an underspecified request --
    and hold it as ``pending``: the next turn is the reply, told normally (or, when it is a bare
    name or value, bound into the question), and the question is asked again once. One question
    is pending at a time. Off, ``pending`` stays None and no path runs differently.

    ``clarify_chat`` (row A40 v2-requests, ``"rule"`` by default) is who decides on the chat route.
    ``"rule"`` is v1, above. ``"tool"`` does not consult the rule there: the chat model is offered
    one tool, ``ask_user(question)`` (`clarify.AskUserBox`, the bridge's own tool loop), with its
    instruction, and a turn asks exactly when the model calls it; the user is shown the call's
    question and the fold-back above applies. A line routed *tell* that starts with an action verb
    (`clarify.is_imperative`) goes to the chat route for the model to decide, where v1 sent it
    only when the rule fired. The memory questions of the ask route keep v1's signals. It needs
    ``clarify=True`` and a bridge, and it refuses row A17's tools (`attach_tools`), which the ask
    box would displace on the turns it is offered.

    ``whole_turn`` (row A41, off by default) reads a message as one thing before its pieces are
    routed (`whole_turn_plan`): a task -- options, code, a word problem, material handed over, or
    with two pieces or more a request or a question for the chat route -- is answered once, whole,
    on the chat route (`converse` with the full text, so the memory is recalled as its context),
    and only a first-person statement about the user's life inside it is still offered to the write
    gate (`tellable_in_task`). A question pointing back to the user's statement before it ("My sister
    moved. Where does she live now?") goes to ask. Every other message is routed as before. Read only
    with ``assistant=True``, the turn that has a chat route; it needs a bridge. Off, not one line of
    `turn_detail` runs differently. ``whole_turn`` is False, True or ``"v1"`` (the rule above, which
    every run before v2 passed as True), or ``"v2"`` (row A41 v2, `whole_turn_plan_v2`): the same
    reading for casual writing, which also cuts a run-on into its pieces (`casual_pieces`) and routes
    a single piece -- "whats my moms bday again", "can u write me a poem", "remind me where i parked"
    -- where v1 left it to decision 18; or ``"v3"`` (row A41 v3, `whole_turn_plan_v3`): v2's reading
    with the five readings that cost A1-A3 its questions and facts fixed (discourse openers, world
    cues, told plans, pleasantries before news, tails that point back); or ``"v1.1"`` (row A41 v1.1,
    `whole_turn_plan_v11`): v1, and a formal request v1 would tell or ask ("Show me how compound
    interest works ...", "How would I check in Swift whether ...") read whole (`task_request_v11`);
    or ``"v1.2"`` (row A41 v1.2, `whole_turn_plan_v12`): v1.1, and a task continued by a cue ("Day two
    now, please, ...") or set by an imperative v1.1 misses ("Great, list three more.") read whole
    (`task_cue_v12`); or ``"L1"`` (row A41 L1, `whole_turn_plan_l1`): v1.2, and a message v1.2 neither
    reads whole nor sends to the chat route as one piece read whole when a learned head on the reader's
    own language model's state, adapters off, scores it at or above its cut -- ``whole_turn_head``
    (`load_whole_turn_head_l1`; `scripts/whole_turn_probe.py --mode fit` writes it), read only at "L1",
    one forward per message it consults, its price kept in ``whole_turn_cost``. ``self.whole_turn``
    stays a bool and ``self.whole_turn_rule`` says which rule reads.

    ``answer_tells`` (row A43, decision 35, off by default) answers a told turn. A turn every piece of
    which went to tell keeps its acknowledgement -- ``"Noted."``, ``"I know."``, the voiced one with
    ``tell_voice`` -- as the opening, and the chat route then answers the whole message, with the turn's
    history and a chat turn's recall (`_answer_told`): "external drive at /mnt/archive, every night at
    2am", the answer to the assistant's own question, gets the backup script and not "Noted." alone.
    What is written is exactly what the row off writes. Read only with ``assistant=True``; it needs a
    bridge, and it is refused beside ``clarify`` (a turn answering a pending question is answered by
    the question asked again) and beside row A17's tools (a ``remember`` call in the continuation would
    be a write the told turn did not make). ``"mutant"`` is the row's control: the continuation with
    no history. Off (``self.answer_tells == "off"``), not one line of `turn_detail` runs differently.
    The stored memory was shown identical with the reader answering asks (`scripts/eval_answer_tells.py
    --mode guard`); at ``answerer="bridge"`` an ask reads the window, which a caller that keeps the
    continuations in it changes, so `scripts/chat.py` refuses that pairing. ``"v2"`` (row A43 v2) asks
    the continuation with the plain chat prompt when its recall shows nothing, and ``"v2-mutant"`` is
    that with no history; True stays ``"on"``, v1.

    ``paste_mode`` (row A42 v2, decision 36, None by default) is what a pasted block is (`tell_paste`,
    the module's notes above `PASTE_MODES`): its units written with the gate bypassed and marked with
    the paste's id, their words kept away from ``"latent"``; on the chat route a recalled pasted entry is
    shown as its words (``"verbatim"``) or as its paste's lines in order (``"document"``), and an asked
    question whose recall hits a pasted entry is answered on the chat route (`_paste_hit`). It needs a
    bridge. None: `tell_paste` is refused and not one line of any other path runs differently.

    ``paste_ask`` (row A50b, pre-registered 2026-10-05, decision 41; None by default) asks a chat call whose
    shown entries include a paste's document view as a reading task: **no system message**, the view's lines
    and then the message in the user's turn (`paste_ask_text`), and at ``"note"`` one sentence after the message
    (`PASTE_NOTE_TEXT`). A50 found the memory showing a long paste's supporting line and the reply declining
    under the chat system message, which frames a paste as "a personal memory of what one person has told you"
    under the honesty rule and cuts Qwen3-1.7B's thinking (A38 step 7). Every other shown entry -- a told
    memory, a pasted line's words, the self slot -- is left out of that call, and ``Answer.paste`` records the
    setting as ``asked`` and the ids left out as ``left_out``; every call that shows no document is asked
    exactly as with the setting off. It needs ``paste_mode="document"`` (`paste_ask_setting`), and is refused
    beside ``clarify`` and tools, whose prompts need a system message; any other value is refused.

    ``keep_told_text`` (decision 38, "Memory continuity", False by default) keeps, with every write
    `tell_many` makes, the text its latents were encoded from: the sentence, the cue-merged run or the
    line, as ``tell_unit`` makes the unit. It is the told archive (`memory._Meta.told_text`): saved in the
    memory file, gone with its entry, and **read by no route**. Its one use is to re-encode the memory when
    the reader changes (`memory.read_told_archive`, `scripts/memory_export.py`). Every write and read is
    otherwise the flag off's, and off, `tell_many` calls the memory exactly as before.

    ``no_system_on_tasks`` (row A38 step 8, pre-registered 2026-10-04, False by default) asks a task turn
    that recalls nothing to show with **no system message**, the user's turn and its history alone, as
    plain Qwen3 is asked: any system message takes Qwen3-1.7B out of its thinking mode (A38 step 7's
    diagnosis). A task turn is one the chat route answers as one call with the whole message that the
    whole-turn plan reads whole, or one sentence decision 18 sends to the chat route as a request, and
    not about the assistant itself (`task_turn`); ``last_turn["task_turn"]`` records the reading. Every
    other turn is asked as before: conversation, identity questions, a turn that shows an entry, A43
    v2's continuation of a told turn. It needs ``whole_turn``, and it is refused beside ``clarify`` and
    tools. Off, not one line of `turn_detail` runs differently. Row A45 v2's gated toolbox, attached after
    construction (`attach_tools`), is read beside it: a message its gate does not take is asked with no toolbox,
    this setting read as a `Mind` without tools reads it (`turn_detail`).

    ``no_system_on_tasks="impersonal"`` (`NO_SYSTEM_IMPERSONAL`, row A38 step 9, pre-registered 2026-10-04) is
    step 8's setting with one exception: a task turn whose message is about the user (`about_the_user`: a
    first-person word, or "you" before a verb of remembering) keeps step 6's prompt, honesty rule included,
    because that rule is what kept the model from inventing a user's life on personal requests (steps 7 and 8:
    3 and 2 of 20 without it, 0 with it). Only a task turn that recalls nothing and is not about the user is
    asked with no system message; ``last_turn["about_user"]`` records the reading beside ``task_turn``. The
    same refusals as True; any other string is refused.

    ``no_system_on_tasks="impersonal-wide"`` (`NO_SYSTEM_IMPERSONAL_WIDE`, row A38 step 9c, pre-registered
    2026-10-05) is step 9's setting with the personal reading widened: a task turn the whole-turn plan reads no
    handed-over shape in (`WHOLE_SHAPES`) also keeps step 6's prompt when it names the user's own people, pets or
    home without a first-person word (`about_the_users_people`: "Draft an email to the boss", "a toast for
    Grandad"), the shape step 9b found going bare. ``last_turn["about_users_people"]`` records that reading.

    Row A52 (decision 44; slices 1-3 pre-registered 2026-10-06; `docs/plan/a52-architecture.md`), every flag off by
    default and each refused without its prerequisite. Off, no store is built, no mark is made and no
    ``last_turn`` or ``Answer`` key appears; on with an empty store, every hook returns before any encode.

    * ``wall_clock`` dates the memory's ticks: a mark (`LatentMemory.mark_wall`) at the start of `turn_detail` and of
      `tell_paste`, the self store marked beside it. ``clock`` is what is read: a callable returning an aware
      ``datetime`` (the machine's local time, `local_now`, unless injected), so a harness can make days pass and a
      session's own UTC offset is the zone its dates are read in.
    * ``doc_cards`` (needs ``paste_mode="document"`` and ``wall_clock``) keeps a card for every paste in `docs`, a
      `docs.DocStore` saved beside the memory (`docs_path`), loaded, reset and reached by `forget` with it; every
      part in full, whatever the memory evicts (decision 44.3). A document view the chat route shows is headed by its
      card line and today's date. "head" (True) is the rule card; "model" asks the chat model for the gist.
    * ``doc_refs`` (needs ``doc_cards``) reads a reference at the top of `turn_detail` (`docs.doc_reference`),
      resolves it over the cards and keeps a focus (`focus`, `docs.DocFocus`). A piece routed to ask goes to chat when
      A42's rule fires, when the turn's reference resolved or named none, or when its recall hits a note; and **only**
      on a turn that resolves to a document -- its reference, or a turn that asks something with the focused document
      as the recall's top hit, no told entry above it and its score at `docs.FOCUS_READ_TAU` (amendments 1 and 1b,
      2026-10-06/07) -- is a question asked as a reading task: no system message, the
      card line, today's date, the document's lines from the store, its notes, on a focus reading the other documents
      the recall opened, and the told memories in the user's turn, then the message and A50b's "note" sentence. Every
      other call is asked as the shipped line asks it. The focus is refreshed by references, reading tasks and notes
      only. ``last_turn["docs"]`` records the turn.
    * ``doc_notes`` (needs ``doc_refs``): "rule", "sim:<tau>" or "margin:<tau>" (`docs.attach`). A told piece attached
      to a document is written as a note (`_tell_note`): ``source`` "note:<doc_id>", its words kept, the write gate
      bypassed. The acknowledgement names the document, and the view shows the newest note on each topic, dated.

    ``reader_form`` (decision 46, row A54; ``"latents"`` by default, and then not one line of any path runs
    differently) is who reads the ask route's recall. At ``"text"`` it is ``text_reader``, a text-trained reader
    (`reader.load_text_twin`: T17 on the latent reader's own base weights), handed each recalled entry's words
    (`LatentMemory.words`: the told sentence of decision 38's archive, else a pasted line's words of decision 36) at
    every read site the latent reader reads at -- the first look, the second look, the pre-answer hop and the
    call's fetch -- in the same order and number (`_payloads`). An entry with no words is handed the
    ``reconstructor``'s reconstruction (the latent reader's, by default), marked in ``Answer.text_read``. The
    latent reader is still ``reader``: it writes, reconstructs, carries the chat route and /why, and under
    ``text_reads="after-fetch"`` (shape H) it decodes first, with its own call and fetch, and the text reader then
    reads the words of the entries that decode ended with. ``text_reads="own"`` (shape T) is the text reader's own
    call and fetch over words, refused until it has a query head, and under the call rule a call head (row A54a
    trains both); ``record_call`` there scores the text reader's own call. ``text_words`` is the arm: the
    archive, or row A54b's T-recon arm (``"reconstructions"``) and its two mutants (``"rotated"``,
    ``"next-id"``). The binding, attribute and snap checks read the words the text reader read, or with
    ``checks_read="reconstructions"`` the latent reader's reconstructions as before. Refused beside the bridge
    answerer, composition, the weight edits (``consolidate_weights``, ``edit_weights``), clarify, tools and R4's
    think dump (``record_think``): none was measured with a text reader.
    """

    def __init__(
        self,
        encoder: Encoder,
        reader: Reader,
        memory: LatentMemory,
        *,
        k: int = 4,
        hops: int | str = 1,
        expand_k: int = 4,
        expand_decay: float = 0.8,
        hop_k: int = 2,
        hop_min_sim: float | None = DEFAULT_HOP_MIN_SIM,
        hop_when: str = DEFAULT_HOP_WHEN,
        hop_fire=None,
        hop_place: str = "rebuild",
        hop_max: int = 1,
        hop_reads_nothing: bool = False,
        hop_shuffle_query: bool = False,
        recall_min_sim: float | None = None,
        abstain_threshold: float | None = None,
        second_look: bool = False,
        random_query_seed: int | None = None,
        record_think: bool = False,
        record_call: bool = False,
        answerer: str = DEFAULT_ANSWERER,
        bridge=None,
        bridge_gate: str = DEFAULT_BRIDGE_GATE,
        bridge_collapse: bool = DEFAULT_BRIDGE_COLLAPSE,
        phrase: bool = False,
        correct: str = DEFAULT_CORRECT,
        bind_check: bool = False,
        tell_unit: str = DEFAULT_TELL_UNIT,
        retire_floor: float = DEFAULT_RETIRE_FLOOR,
        retire_attr_theta: float | None = None,
        retire_scorer=None,
        attr_check: bool = False,
        attr_path: str | None = None,
        attr_tau: float | None = None,
        attr_rerank: float | None = None,
        attr_rerank_m: int = 16,
        attr_rerank_path=None,
        tools=None,
        compose: bool | None = None,
        compose_slots: int = 1,
        compose_k: int | None = None,
        compose_min_sim: float | None = None,
        compose_strength: float | None = None,
        compose_max: int | None = None,
        consolidate_weights: bool = False,
        consolidate_steps: int = DEFAULT_CONSOLIDATE_STEPS,
        consolidate_lr: float = DEFAULT_CONSOLIDATE_LR,
        consolidate_rank: int | None = None,
        edit_weights: bool = False,
        edit_kw: dict | None = None,
        sleep_every: int | None = 50,
        max_new_tokens: int = 24,
        abstain_text: str = IDK,
        source: str = "told",
        entry_order: str = ENTRY_ORDER_NORMAL,
        self_memory: bool = False,
        self_recall: str = SELF_RECALL_RULE,
        self_verbatim: bool = False,
        self_bind: bool = False,
        self_bind_theta: float | None = None,
        self_route: str = SELF_ROUTE_V1,
        self_route_head=None,
        self_chat: str = SELF_CHAT_RECONSTRUCT,
        tell_voice: str | bool = TELL_VOICE_OFF,
        clarify: bool = False,
        clarify_tau: float | None = None,
        clarify_chat: str = CLARIFY_CHAT_RULE,
        whole_turn: bool | str = False,
        whole_turn_head=None,
        answer_tells: bool | str = False,
        paste_mode: str | None = None,
        keep_told_text: bool = False,
        no_system_on_tasks: bool | str = False,
        paste_ask: str | None = None,
        wall_clock: bool = False,
        clock: Callable[[], datetime] | None = None,
        doc_cards: bool | str = False,
        doc_refs: bool = False,
        doc_notes: str | None = None,
        reader_form: str = READER_LATENTS,
        text_reader=None,
        reconstructor=None,
        text_reads: str = TEXT_AFTER_FETCH,
        text_words: str = TEXT_ARCHIVE,
        checks_read: str = CHECKS_WORDS,
        trace: bool = False,
    ) -> None:
        if k < 1:
            raise ValueError(f"k must be at least 1, got {k}")
        # Decision 46 (row A54), first: the hop's checks below read whose query head the hop uses.
        self._check_reader_form(reader, memory, reader_form=reader_form, text_reader=text_reader,
                                reconstructor=reconstructor, text_reads=text_reads, text_words=text_words,
                                checks_read=checks_read, answerer=answerer, compose=compose,
                                consolidate_weights=consolidate_weights, edit_weights=edit_weights, clarify=clarify,
                                tools=tools, record_think=record_think, record_call=record_call)
        hopper = text_reader if (reader_form == READER_TEXT and text_reads == TEXT_OWN) else reader
        if self_recall not in SELF_RECALLS:
            raise ValueError(f"self_recall is one of {SELF_RECALLS}, got {self_recall!r}")
        if self_recall != SELF_RECALL_RULE and not self_memory:
            raise ValueError(f"self_recall={self_recall!r} is a mutant of row A33's self store and needs "
                             "self_memory=True: without the store it would silently do nothing")
        # Row A33 v2: each flag reads the self store, so without it each would silently do nothing.
        if self_route not in SELF_ROUTES:
            raise ValueError(f"self_route is one of {SELF_ROUTES}, got {self_route!r}")
        if (self_verbatim or self_bind or self_route != SELF_ROUTE_V1) and not self_memory:
            raise ValueError("self_verbatim, self_bind and self_route='v2', 'v3' or 'v4' are row A33 v2's and its "
                             "routings' and read the self store: they need self_memory=True")
        if (self_route in (SELF_ROUTE_V3, SELF_ROUTE_V4)) != (self_route_head is not None):
            # Rows A33 routing v3 and v4: a learned route has no rule to fall back on, and a head given
            # at another route would be loaded, checked and never read.
            raise ValueError("self_route='v3' and 'v4' route by a learned head and need self_route_head (v3's is the "
                             "file scripts/train_self_route.py writes, v4's the one scripts/self_route_probe.py "
                             "--mode fit writes); self_route_head is read only at 'v3' and 'v4'")
        if self_verbatim and bridge is None:
            raise ValueError("self_verbatim answers the self route from the entries' text with the bridge (the "
                             "ceiling_text arm's answerer): it needs a bridge")
        if self_bind and not self_verbatim:
            raise ValueError("self_bind reads the recalled self entries' request lines, which only self_verbatim "
                             "keeps: it needs self_verbatim=True")
        if self_bind_theta is not None and (not self_bind or not 0.0 <= float(self_bind_theta) <= 1.0):
            raise ValueError(f"self_bind_theta is a fraction in [0, 1] read only with self_bind=True, got "
                             f"{self_bind_theta!r}")
        # Row A33 v5: the chat slot shows the words only self_verbatim keeps.
        if self_chat not in SELF_CHATS:
            raise ValueError(f"self_chat is one of {SELF_CHATS}, got {self_chat!r}")
        if self_chat == SELF_CHAT_VERBATIM and not (self_memory and self_verbatim):
            raise ValueError("self_chat='verbatim' shows a recalled self entry's stored words on the chat route, which "
                             "only self_verbatim keeps: it needs self_memory=True and self_verbatim=True")
        if entry_order not in ENTRY_ORDERS:
            raise ValueError(f"entry_order is one of {ENTRY_ORDERS}, got {entry_order!r}")
        # Row A14 R4's order-reversal control, off by default: see `order`.
        self.entry_order = str(entry_order)
        hops = parse_hops(hops)
        if expand_k < 0:
            raise ValueError(f"expand_k must be 0 or more, got {expand_k}")
        if not 0.0 < expand_decay <= 1.0:
            raise ValueError(f"expand_decay must be in (0, 1], got {expand_decay}")
        if hop_k < 0:
            raise ValueError(f"hop_k must be 0 or more, got {hop_k}")
        if compose_slots < 0:
            raise ValueError(f"compose_slots must be 0 or more, got {compose_slots}")
        if hop_min_sim is not None and not -1.0 <= hop_min_sim <= 1.0:
            raise ValueError(f"hop_min_sim is a cosine in [-1, 1] or None, got {hop_min_sim}")
        if hop_when not in HOP_WHEN:
            raise ValueError(f"hop_when is one of {HOP_WHEN}, got {hop_when!r}: which look the emitted query's "
                             "round runs on, and another spelling would be a silent 'always'")
        hop_fire = parse_hop_fire(hop_fire)
        if hop_when == DURING:
            if hop_fire is None:
                raise ValueError("hop_when='during' needs a fire rule (hop_fire='step:0', 'p_abstain:<tau>' or "
                                 "'entropy:<tau>:<t_max>'): which step of the answer the hop fires at is the "
                                 "setting row A31 measures, and a default would be a choice nobody made")
            if hop_place not in HOP_PLACES:
                raise ValueError(f"hop_place is one of {HOP_PLACES}, got {hop_place!r}")
            if int(hop_max) < 0 or int(hop_max) != hop_max:
                raise ValueError(f"hop_max counts firings per decode and cannot be {hop_max}")
            if parse_hops(hops) != LEARNED:
                # The during-hop is the learned hop run inside the decode (`_answers` reads it only
                # at hops='learned'); at 1 or 2 rounds an arm named "during" would build, run and
                # record a plain ask with every hop field empty.
                raise ValueError(f"hop_when='during' is the learned hop fired inside the answer and needs "
                                 f"hops='learned', not {hops!r}: at any other setting it would silently not run")
            if answerer == BRIDGE:
                raise ValueError("hop_when='during' hops inside the reader's decode, and at answerer='bridge' the "
                                 "answer is not the reader's: the hop would silently not run")
            # The hop's own reader: the latent reader's heads, or under decision 46's shape T the text reader's.
            head = getattr(getattr(hopper, "model", None), "query_head", None)
            if hop_fire[0] == "gate" and hasattr(hopper, "model") and getattr(head, "gate", None) is None:
                # Here and not at the first question of a two-hour run.
                raise ValueError("hop_fire='gate:<tau>' reads the reader's FireGate and this checkpoint has none; "
                                 "load the one scripts/fit_fire_gate.py wrote")
            if hop_fire[0] == "call" and hasattr(hopper, "model") and getattr(hopper.model, "call_head", None) is None:
                raise ValueError("hop_fire='call:<tau>' reads the reader's CallHead and this checkpoint has none; "
                                 "load the one scripts/train_call.py wrote")
        elif (hop_fire is not None or hop_place != "rebuild" or int(hop_max) != 1 or hop_reads_nothing
              or hop_shuffle_query):
            raise ValueError("hop_fire, hop_place, hop_max, hop_reads_nothing and hop_shuffle_query say how the hop "
                             f"fires inside the answer and are read only at hop_when='during', not {hop_when!r}")
        if record_think and answerer == BRIDGE:
            raise ValueError("record_think records the reader's state at the answer cue, and at answerer='bridge' the "
                             "reader does not answer: the dump would silently hold nothing")
        if record_think and hop_when == DURING and int(hop_max) > 0:
            raise ValueError("record_think is the dump path and fires nothing; at hop_when='during' it needs "
                             "hop_max=0, or the recorded state would be one from a decode that hopped")
        if record_call:
            # Score-only, and only where the call rule's own looks run: its second look is hop-off's
            # full-width one for a question that did not call, which is every question here.
            if hop_when != DURING or hop_fire is None or hop_fire[0] != "call" or int(hop_max) != 0:
                raise ValueError("record_call scores the call at the answer cue and fires nothing: it needs "
                                 "hop_when='during', hop_fire='call:<tau>' and hop_max=0, so every look recalls "
                                 "at the widths the call arm recalls at and no decode hops")
            if record_think:
                raise ValueError("record_call and record_think each feed a column at the answer cue; one "
                                 "instrument per decode")
            # The hop's own reader (decision 46's shape T scores the text reader's call).
            if hasattr(hopper, "model") and getattr(hopper.model, "call_head", None) is None:
                raise ValueError("record_call reads the reader's CallHead and this checkpoint has none; load the "
                                 "one scripts/train_call.py wrote")
        if recall_min_sim is not None and not -1.0 <= recall_min_sim <= 1.0:
            raise ValueError(f"recall_min_sim is a cosine in [-1, 1] or None, got {recall_min_sim}")
        if abstain_threshold is not None and not 0.0 <= abstain_threshold <= 1.0:
            raise ValueError(f"abstain_threshold is a probability in [0, 1] or None, got {abstain_threshold}")
        if sleep_every is not None and sleep_every < 1:
            raise ValueError(f"sleep_every must be at least 1 or None, got {sleep_every}")
        if answerer not in ANSWERERS:
            raise ValueError(f"answerer is one of {ANSWERERS}, got {answerer!r}")
        if bridge_gate not in BRIDGE_GATES:
            raise ValueError(f"bridge_gate is one of {BRIDGE_GATES}, got {bridge_gate!r}: who decides whether to "
                             "answer at answerer='bridge', and a third spelling would be a silent 'none'")
        if answerer == BRIDGE and bridge is None:
            raise ValueError("answerer='bridge' needs a bridge (Mind.load(answerer='bridge', bridge_lm=...) or "
                             "a TextBridge passed here): a bridge answerer that fell back to the reader would "
                             "report row A14's bars met by the arm A14 measures against")
        if phrase and bridge is None:
            raise ValueError("phrase=True needs a bridge: the sentence is written by a model (Mind.load("
                             "bridge_lm='self') is the one decision 20 ships, the reader's own weights with the "
                             "adapters off)")
        if phrase and answerer == BRIDGE:
            raise ValueError("phrase=True turns the *reader's* span into a sentence; at answerer='bridge' the "
                             "bridge already answers in sentences, so the setting would be silently ignored")
        if correct not in CORRECTORS:
            raise ValueError(f"correct is one of {CORRECTORS}, got {correct!r}: which corrector re-reads the "
                             "answer against the memory (row A19), and a fourth spelling would be a silent 'off'")
        if correct == CORRECT_DENOISE and not callable(getattr(bridge, "rewrite_many", None)):
            # A TypeError and not a ValueError: what is missing is a *model that can rewrite*,
            # not a number out of range. Falling back to `snap` would report row A19's bar met by
            # the arm the model pass has to beat (`docs/log/bench-strings-qwen2.md`: +0.073
            # against +0.120), and falling back to "off" would report it met by no mechanism.
            raise TypeError("correct='denoise' is a model pass and needs a bridge that can rewrite "
                            "(Mind.load(bridge_lm='self') is the one the bench measured: the reader's own weights "
                            "with the adapters off). Got "
                            + ("no bridge" if bridge is None else f"a {type(bridge).__name__} with no rewrite_many")
                            + "; correct='snap' is the deterministic arm and needs no model")
        self.encoder = encoder
        self.reader = reader
        self.memory = memory
        # Decision 46 (row A54): who reads the ask route's recall, and with what. At "latents" the text reader and
        # the reconstructor are None and no path below reads the rest.
        self.reader_form = str(reader_form)
        self.text_reader = text_reader if reader_form == READER_TEXT else None
        self.reconstructor = (reader if reconstructor is None else reconstructor) if reader_form == READER_TEXT else None
        self.text_reads = str(text_reads)
        self.text_words = str(text_words)
        self.checks_read = str(checks_read)
        # The rotated mutant's bank: words read over each memory, by ``_memory_epoch`` (filled only by that mutant).
        self._words_bank: deque = deque(maxlen=WORDS_BANK_SIZE)
        self.k = int(k)
        self.hops = hops
        # 0 turns the second round off while leaving ``hops=2`` set, which is how the tests show
        # that the A8 row moves when the thing it measures is broken. ``hop_k=0`` is the same
        # handle on A12.
        self.expand_k = int(expand_k)
        self.expand_decay = float(expand_decay)
        self.hop_k = int(hop_k)
        self.hop_min_sim = None if hop_min_sim is None else float(hop_min_sim)
        # Which look the hop runs on. ``"second_look"`` is the gate A12's closing run asked for:
        # the cost of an always-on hop was paid on questions the first look had answered, and a
        # look that only happens after a refusal cannot touch one of those (`hop_runs`).
        self.hop_when = str(hop_when)
        # Row A31's hop inside the answer: when it fires, where its entries go, how often, and the
        # two controls. Defaults everywhere but ``hop_when="during"``, which the checks above make
        # the only setting they can differ at.
        self.hop_fire = hop_fire
        self.hop_place = str(hop_place)
        self.hop_max = int(hop_max)
        self.hop_reads_nothing = bool(hop_reads_nothing)
        self.hop_shuffle_query = bool(hop_shuffle_query)
        # The queries the reader emitted during answers, each with the memory it was emitted
        # over (``_memory_epoch``): what ``hop_shuffle_query`` draws another memory's query from.
        # Bounded, because a control needs a pool and not a history.
        self._query_bank: deque = deque(maxlen=QUERY_BANK_SIZE)
        # Slots of the reader's context that composites may have, beside the question's own k and
        # never out of it. 0 turns the reserved slot off while leaving composition on, which is
        # how a test shows the row moves when the thing it measures is taken away.
        self.compose_slots = int(compose_slots)
        self.recall_min_sim = None if recall_min_sim is None else float(recall_min_sim)
        self.abstain_threshold = None if abstain_threshold is None else float(abstain_threshold)
        self.second_look = bool(second_look)
        # A12's floor and no part of the system: see ``random_query``.
        self.random_query_seed = None if random_query_seed is None else int(random_query_seed)
        # R4's dump path (row A31): every reader decode records its think state at the answer
        # cue on the ``Answer``, and fires nothing. An instrument, off in every system.
        self.record_think = bool(record_think)
        # The call route's score-only path (row A31): every during decode scores the call at the
        # answer cue and fires nothing, and the score lands on ``Answer.call_prob``.
        self.record_call = bool(record_call)
        # Who answers (row A14). The bridge may be attached without being the default answerer,
        # so one loaded system can run the latent arm, the bridge arm and the gold-text ceiling.
        self.answerer = str(answerer)
        self.bridge = bridge
        # Who decides whether to answer when the bridge decides what to say. Inert at
        # ``answerer="reader"``; at the bridge it costs one reader pass per question and buys the
        # reader's abstain recall, which is the only refusal signal trained on this world.
        self.bridge_gate = str(bridge_gate)
        # ...and whether it is shown one told entry per topic (``collapse``). False leaves it the
        # whole recall, which is what every bridge number before 2026-09-19 was measured on and
        # is how a test shows the row moves when the rule is taken away.
        self.bridge_collapse = bool(bridge_collapse)
        # Decision 20: whether a reader answer is also written out as a sentence. Off by default,
        # and ``Answer.text`` is the span at either setting, so no measured row can move with it.
        self.phrase = bool(phrase)
        # Row A19: which corrector re-reads the answer against the reconstructions of what it
        # recalled. Off by default; unlike ``phrase`` it *does* replace ``Answer.text``, which is
        # the point of it and is why it is named in ``stats`` and in every artefact's ``ask``.
        self.correct = str(correct)
        # Row A14, M3: whether an answer is kept only when an entry carrying it names the
        # question's subject. Off by default, and off it computes nothing.
        self.bind_check = bool(bind_check)
        if tell_unit not in TELL_UNITS:
            raise ValueError(f"tell_unit must be one of {TELL_UNITS}, got {tell_unit!r}")
        self.tell_unit = str(tell_unit)
        # Row A14 T2: the floor a correction's nearest same-subject entry must clear to be
        # retired, and who each written entry names (`bind.mentions` of its sentence), which is
        # the subject filter. Strings stay out of the memory: the table is this process's and is
        # filled only at "retire"; an entry written before it (or before a load) has no row and
        # is never retired, the safe direction.
        self.retire_floor = float(retire_floor)
        self._subjects: dict[int, dict] = {}
        # One row per correction since the memory was last reset: what it retired, or why not.
        self.retirements: list[dict] = []
        # Row A14, M4: the attribute check, after the binding check. Off by default, and off it
        # loads nothing and computes nothing. On, it needs its probe and its cut, both named: a
        # default tau would be a number nobody chose.
        self.attr_check = bool(attr_check)
        self.attr_probe = None
        self.attr_tau = None
        if self.attr_check:
            if not attr_path or attr_tau is None:
                raise ValueError("attr_check needs attr_path (the probe, checkpoints/mind-attr.npz) and attr_tau")
            from .attr import AttrProbe

            self.attr_probe = attr_path if isinstance(attr_path, AttrProbe) else AttrProbe.load(attr_path)
            self.attr_tau = float(attr_tau)
            bb = getattr(self.encoder, "backbone", None)
            if bb is not None:
                self.attr_probe.check_backbone(bb.name, bb.pooling, getattr(self.encoder, "query_prefix", ""))
        # Row A14 R7b: the recall-time attribute rerank (`_recall_told`). None or 0 is recall as it
        # always was and loads nothing. On, the top ``attr_rerank_m`` told entries are rescored
        # cos + lambda * (pe . pq) and the best ``k`` kept: event-phrased updates ("handed in my
        # notice and am X now") lack the question's words and were out-ranked by their own old
        # version (`docs/research/22-memory-reader-interface.md`, "The new version is not
        # recalled"). Its own probe path, so a refitted entry head (R7's arm b2) can rerank while
        # the attribute check keeps the shipped probe.
        self.attr_rerank = None if not attr_rerank else float(attr_rerank)
        self.attr_rerank_m = int(attr_rerank_m)
        self.rerank_probe = None
        if self.attr_rerank is not None:
            if self.attr_rerank < 0:
                raise ValueError(f"attr_rerank is a non-negative weight, got {attr_rerank}")
            if self.attr_rerank_m < 1:
                raise ValueError(f"attr_rerank_m must be at least 1, got {attr_rerank_m}")
            path = attr_rerank_path or attr_path
            if not path:
                raise ValueError("attr_rerank needs attr_rerank_path (or attr_path): the probe it reads")
            from .attr import AttrProbe

            self.rerank_probe = path if isinstance(path, AttrProbe) else AttrProbe.load(path)
            bb = getattr(self.encoder, "backbone", None)
            if bb is not None:
                self.rerank_probe.check_backbone(bb.name, bb.pooling, getattr(self.encoder, "query_prefix", ""))
        # Row A14 T3: the attribute-agreement veto on a retirement. None is T2's rule and loads
        # nothing. Set, it reads the same probe's entry head off the *stored-at-write* key of each
        # entry (the recall key, `Encoded.key`, which is what the probe was fitted on) and off the
        # correction's; the per-entry distributions are kept beside ``_subjects``, by its rule.
        self.retire_attr_theta = None if retire_attr_theta is None else float(retire_attr_theta)
        self.retire_probe = None
        self._attr_pe: dict[int, np.ndarray] = {}
        if self.retire_attr_theta is not None:
            if not attr_path:
                raise ValueError("retire_attr_theta needs attr_path (the probe, checkpoints/mind-attr.npz)")
            from .attr import AttrProbe

            self.retire_probe = self.attr_probe if self.attr_probe is not None else (
                attr_path if isinstance(attr_path, AttrProbe) else AttrProbe.load(attr_path))
            bb = getattr(self.encoder, "backbone", None)
            if bb is not None:
                self.retire_probe.check_backbone(bb.name, bb.pooling, getattr(self.encoder, "query_prefix", ""))
        # Row A14 T5: the learned correction scorer (`jepa.mind.supersede`, a path or a loaded
        # scorer). None is T2/T3's cue rule and loads nothing. Set, *every* written sentence is a
        # potential correction: its live same-subject candidates above the scorer's floor are
        # scored and the best is retired at or above the scorer's threshold (`_retire_scored`).
        # It reads the same probe as T3 for its ``pe`` features, and each entry's key at write,
        # kept beside ``_attr_pe`` by the same rule.
        self.retire_scorer = None
        self._retire_keys: dict[int, np.ndarray] = {}
        if retire_scorer is not None:
            if self.retire_attr_theta is not None:
                raise ValueError("retire_scorer and retire_attr_theta are two retire rules: give one")
            if not attr_path:
                raise ValueError("retire_scorer needs attr_path (the probe its pe features were fitted with)")
            from .attr import AttrProbe
            from .supersede import CorrectionScorer, probe_fingerprint

            self.retire_scorer = (CorrectionScorer.load(retire_scorer) if isinstance(retire_scorer, (str, Path))
                                  else retire_scorer)
            self.retire_probe = self.attr_probe if self.attr_probe is not None else (
                attr_path if isinstance(attr_path, AttrProbe) else AttrProbe.load(attr_path))
            want = self.retire_scorer.meta.get("probe_fingerprint")
            if want and want != probe_fingerprint(self.retire_probe):
                raise ValueError(f"the correction scorer was fitted with probe {want}, given "
                                 f"{probe_fingerprint(self.retire_probe)}")
            bb = getattr(self.encoder, "backbone", None)
            if bb is not None:
                self.retire_probe.check_backbone(bb.name, bb.pooling, getattr(self.encoder, "query_prefix", ""))
        # Row A17 (decision 25): the tools a *chat* turn may call, or None for the route exactly
        # as decision 18 left it. It is here and not on the bridge because five of the six reach
        # this object -- recall, remember, forget and explain are the memory, and the bridge has
        # no business holding a handle to it -- and because ``converse`` is the one place a turn
        # is allowed to use them. `attach_tools` is the ordinary way to set it: a `ToolBox` needs
        # the `Mind` it runs over, so it cannot be built before the constructor has returned.
        self.tools = tools
        # Row A45: what the tool-necessity head has cost before routing (`_tool_head_route`): messages read,
        # their seconds, and the self route's claim checks it asked (A41 L1's, `_tool_head_claims`).
        self.tool_head_cost = {"messages": 0, "seconds": 0.0, "claim_checks": 0, "claim_seconds": 0.0}
        # Row A18: whether a sleep also trains the reader's consolidation adapter on what it just
        # consolidated. Off by default, so no number measured before 2026-09-21 can move -- and
        # even on, a reading pass never sees that adapter (`reader.LoRALinear`), so the rows this
        # suite measures through recall cannot move by it either.
        self.consolidate_weights = bool(consolidate_weights)
        if self.consolidate_weights and edit_weights:
            raise ValueError("edit_weights and consolidate_weights are alternatives: the edits are solved against "
                             "the base, and a trained slow adapter would change what that is")
        if consolidate_steps < 1:
            raise ValueError(f"consolidate_steps must be at least 1, got {consolidate_steps}: a sleep that trains "
                             "for zero steps is consolidate_weights=False with a flag on")
        self.consolidate_steps = int(consolidate_steps)
        if consolidate_lr <= 0:
            raise ValueError(f"consolidate_lr must be positive, got {consolidate_lr}")
        self.consolidate_lr = float(consolidate_lr)
        # The adapter is attached **here** and not at the first sleep, so that a closed-book
        # question asked before any sleep is asked of an adapter that exists and has learned
        # nothing -- which is exactly row A18's floor, and is the same code path as the row.
        self.slow = None
        if self.consolidate_weights:
            attach = getattr(reader, "attach_slow_adapter", None)
            if not callable(attach) or not callable(getattr(reader, "answer_closed_book", None)):
                raise TypeError("consolidate_weights=True needs a reader that can carry a consolidation adapter "
                                f"(attach_slow_adapter and answer_closed_book); a {type(reader).__name__} does not "
                                "have both. A system that silently did not train would report row A18's bar against "
                                "row A18's floor")
            self.slow = attach(**({} if consolidate_rank is None else {"rank": int(consolidate_rank)}))
        # Row A18, E1 (off by default): a sleep writes what it consolidated into the reader's
        # weights by a closed-form edit instead of a gradient pass (`jepa.mind.edit`). The split
        # of an entry into (subject + relation prompt, value) is the caller's (``edit_split``,
        # template-assisted or reader-derived), and the held set is keyed by fact identity so a
        # newer value replaces an older one and the whole set is re-solved at every sleep.
        self.edit_weights = bool(edit_weights)
        self.editor = None
        self.edit_split = None
        self.edit_held: dict = {}
        if self.edit_weights:
            attach = getattr(reader, "attach_editor", None)
            if not callable(attach) or not callable(getattr(reader, "answer_closed_book", None)):
                raise TypeError(f"edit_weights=True needs a reader with attach_editor and answer_closed_book; a "
                                f"{type(reader).__name__} does not have both")
            self.editor = attach(**dict(edit_kw or {}))
        self.sleep_every = None if sleep_every is None else int(sleep_every)
        self.max_new_tokens = int(max_new_tokens)
        self.abstain_text = str(abstain_text)
        self.source = str(source)
        # Decision 38: whether each told write keeps its text as the entry's archive, which no route reads.
        self.keep_told_text = bool(keep_told_text)
        self.n_told = 0          # sentences observed, whatever the gate did with them
        self.n_asked = 0
        # Turns answered on the third route (``converse``, decision 18): conversation and tasks,
        # counted apart from questions because they are a different thing asked of the same model
        # and a transcript's seconds are read per route.
        self.n_conversed = 0
        self.n_clocked_sleeps = 0
        # The reader has one order vector per slot and drops what it has no vector for
        # (`reader.MindReader`); handing it more would silently lose the oldest entries.
        cfg = getattr(getattr(reader, "model", None), "cfg", None)
        self.max_entries = int(getattr(cfg, "max_entries", 0)) or None
        if self.hops == LEARNED:
            self._require_query_head("hops='learned'")
        self._compose_overrides = {name: value for name, value in
                                   (("compose", None if compose is None else bool(compose)),
                                    ("compose_k", None if compose_k is None else int(compose_k)),
                                    ("compose_min_sim", None if compose_min_sim is None else float(compose_min_sim)),
                                    ("compose_strength", None if compose_strength is None else float(compose_strength)),
                                    ("compose_max", None if compose_max is None else int(compose_max)))
                                   if value is not None}
        self._bind(memory)
        # Row A33: what it said, in a store of its own. None is the row off. Row A33 v2's flags are
        # set first, because the store is built with or without its text by ``self_verbatim``.
        self.self_recall = str(self_recall)
        self.self_verbatim = bool(self_verbatim)
        self.self_bind = bool(self_bind)
        self.self_bind_theta = SELF_BIND_THETA if self_bind_theta is None else float(self_bind_theta)
        self.self_route = str(self_route)
        # Row A33 v5: what the chat route's self slot shows (`converse`).
        self.self_chat = str(self_chat)
        # Row A33 routing v3: the head and the file it came from, checked against this encoder
        # before any question is routed. None at v1 and v2.
        self.self_route_head = None
        self.self_route_head_sha256: str | None = None
        # Row A33 routing v4's price, what its forwards have cost so far; None at every other route.
        self.self_route_cost: dict | None = None
        if self.self_route == SELF_ROUTE_V3:
            self.self_route_head = load_self_route_head(self_route_head, encoder_id=self.encoder_id,
                                                        d_key=getattr(self.encoder, "d_key", None))
            if isinstance(self_route_head, (str, Path)):
                self.self_route_head_sha256 = hashlib.sha256(Path(self_route_head).read_bytes()).hexdigest()
        elif self.self_route == SELF_ROUTE_V4:
            # Row A33 routing v4: the head is checked against the reader's own language model, which is
            # what its feature is read off, before any question is routed.
            lm_model = self_route_v4_model(reader)
            self.self_route_head = load_self_route_head_v4(
                self_route_head, d_lm=getattr(lm_model, "d_lm", None),
                n_layers=getattr(getattr(getattr(lm_model, "lm", None), "config", None), "num_hidden_layers", None))
            if isinstance(self_route_head, (str, Path)):
                self.self_route_head_sha256 = hashlib.sha256(Path(self_route_head).read_bytes()).hexdigest()
            self.self_route_cost = {"questions": 0, "forwards": 0, "seconds": 0.0}
        self.said: LatentMemory | None = self._new_said() if self_memory else None
        # Row A34: who speaks on a tell turn. Off is the fixed strings, byte for byte.
        if isinstance(tell_voice, bool):
            voice = TELL_VOICE_ON if tell_voice else TELL_VOICE_OFF
        else:
            voice = str(tell_voice)
        if voice not in TELL_VOICES:
            raise ValueError(f"tell_voice is one of {TELL_VOICES}, got {tell_voice!r}")
        if voice != TELL_VOICE_OFF and self.bridge is None:
            raise ValueError(f"tell_voice={voice!r} needs a bridge: the acknowledgement is the bridge's to write")
        self.tell_voice = voice
        # Row A40: whether a turn may answer with a question, the unknown signal's cut, and the
        # one question held for the next turn. Off, ``pending`` is never set.
        if clarify_tau is not None and not 0.0 <= float(clarify_tau) <= 1.0:
            raise ValueError(f"clarify_tau must be in [0, 1], got {clarify_tau}")
        if clarify_tau is not None and not clarify:
            raise ValueError("clarify_tau is read only with clarify=True")
        self.clarify = bool(clarify)
        self.clarify_tau = None if clarify_tau is None else float(clarify_tau)
        self.pending: dict | None = None
        # Row A40 v2-requests: who decides on the chat route. The rule by default, which is v1.
        if clarify_chat not in CLARIFY_CHATS:
            raise ValueError(f"clarify_chat is one of {CLARIFY_CHATS}, got {clarify_chat!r}")
        if clarify_chat != CLARIFY_CHAT_RULE and not clarify:
            raise ValueError(f"clarify_chat={clarify_chat!r} is read only with clarify=True")
        if clarify_chat == CLARIFY_CHAT_TOOL and self.bridge is None:
            raise ValueError("clarify_chat='tool' offers the chat model a tool: it needs a bridge")
        if clarify_chat == CLARIFY_CHAT_TOOL and tools is not None:
            raise ValueError("clarify_chat='tool' offers the chat route ask_user alone, as pre-registered; with "
                             "row A17's tools attached it would be another experiment")
        self.clarify_chat = str(clarify_chat)
        self._ask_box = None
        # Row A41: whether a task is routed whole, and by which rule. Its one route is the bridge's.
        rule = whole_turn_rule(whole_turn)
        if rule is not None and self.bridge is None:
            raise ValueError("whole_turn sends a task to the chat route as one message, which is the bridge's: it "
                             "needs a bridge")
        self.whole_turn = rule is not None
        self.whole_turn_rule = rule or WHOLE_TURN_V1
        # Row A41 L1: the learned route's head and the file it came from, checked against the reader's own language
        # model, which its feature is read off, before any message is routed; None at every word rule. Its price,
        # what its forwards have cost so far, is kept as routing v4's is.
        if (rule == WHOLE_TURN_L1) != (whole_turn_head is not None):
            # A learned route has no rule to fall back on, and a head given to another rule would be loaded,
            # checked and never read.
            raise ValueError("whole_turn='L1' routes by a learned head and needs whole_turn_head (the file "
                             "scripts/whole_turn_probe.py --mode fit writes); whole_turn_head is read only at 'L1'")
        self.whole_turn_head = None
        self.whole_turn_head_sha256: str | None = None
        self.whole_turn_cost: dict | None = None
        if rule == WHOLE_TURN_L1:
            lm_model = whole_turn_l1_model(reader)
            dtype, device = whole_turn_l1_compute(lm_model)
            self.whole_turn_head = load_whole_turn_head_l1(
                whole_turn_head, d_lm=getattr(lm_model, "d_lm", None),
                n_layers=getattr(getattr(getattr(lm_model, "lm", None), "config", None), "num_hidden_layers", None),
                dtype=dtype, device=device)
            if isinstance(whole_turn_head, (str, Path)):
                self.whole_turn_head_sha256 = hashlib.sha256(Path(whole_turn_head).read_bytes()).hexdigest()
            self.whole_turn_cost = {"messages": 0, "seconds": 0.0, "claim_checks": 0, "claim_seconds": 0.0}
        # Row A43: whether a told turn is answered after its acknowledgement. Its one route is the
        # bridge's, and the two settings refused beside it would each change what the turn is.
        self.answer_tells = answer_tells_setting(answer_tells)
        if self.answer_tells != ANSWER_TELLS_OFF:
            if self.bridge is None:
                raise ValueError("answer_tells answers a told turn on the chat route, which is the bridge's: it needs "
                                 "a bridge")
            if self.clarify:
                raise ValueError("answer_tells and clarify are not measured together: with clarify on, a turn that "
                                 "answers a pending question is answered by the question asked again (row A40's "
                                 "fold-back), and the chat route may put a question back instead of answering")
            if tools is not None and getattr(tools, "protocol", None) is None:
                # Row A45's box (a `tools.ToolProtocol` on it) may sit beside it: the continuation is asked
                # without tools (`_answer_told`), so the told turn still writes exactly what it wrote.
                raise ValueError("answer_tells continues a told turn on the chat route, and with row A17's tools "
                                 "attached a remember call there would be a write the told turn did not make")
        # Row A42 v2: what a pasted block is and how it is shown. Its route is the bridge's.
        self.paste_mode = paste_mode_setting(paste_mode)
        # Row A50's budgeted view (amended 2026-10-05): None, every path as it was; a number of tokens, a paste's
        # document at "document" is that many tokens of its lines most similar to the question
        # (`paste_document_ranked`), shared between the pastes one call shows. Set by a harness, not a flag.
        self.paste_budget: int | None = None
        if self.paste_mode is not None and self.bridge is None:
            raise ValueError("paste_mode shows a pasted block on the chat route and sends a question that recalls it "
                             "there, which is the bridge's: it needs a bridge")
        # Row A38 step 8: a task turn that recalls nothing is asked with no system message (`task_turn`). A turn is
        # known to be a task by the whole-turn plan, and the two settings refused beside it would each change the turn.
        # Row A38 step 9's "impersonal" and step 9c's "impersonal-wide" are held as those strings, so the turn can read
        # its exception; any other string is refused rather than read as step 8's True.
        if isinstance(no_system_on_tasks, str) and no_system_on_tasks not in NO_SYSTEM_SETTINGS:
            raise ValueError(f"no_system_on_tasks is False, True (row A38 step 8), {NO_SYSTEM_IMPERSONAL!r} (row A38 "
                             f"step 9) or {NO_SYSTEM_IMPERSONAL_WIDE!r} (row A38 step 9c), got {no_system_on_tasks!r}")
        self.no_system_on_tasks = (no_system_on_tasks if no_system_on_tasks in NO_SYSTEM_SETTINGS
                                   else bool(no_system_on_tasks))
        if self.no_system_on_tasks:
            if rule is None:
                raise ValueError("no_system_on_tasks reads the whole-turn plan to know a task turn (row A41): it needs "
                                 "whole_turn")
            if self.clarify:
                raise ValueError("no_system_on_tasks and clarify are not measured together: with clarify on, the chat "
                                 "route may put a question back instead of answering the task")
            if tools is not None:
                raise ValueError("no_system_on_tasks asks a task turn with no system message, and with tools attached "
                                 "the template writes their schemas into one: the two were never measured together")
        # Row A50b: a question over a paste's document view asked as a reading task, with no system message. A toolbox's
        # schemas are written into one, and clarify's chat route may put a question back in place of the answer.
        self.paste_ask = paste_ask_setting(paste_ask, self.paste_mode)
        if self.paste_ask is not None:
            if self.clarify:
                raise ValueError("paste_ask and clarify are not measured together: with clarify on, the chat route may "
                                 "put a question back instead of reading the paste")
            if tools is not None:
                raise ValueError("paste_ask asks a question over a paste with no system message, and with tools "
                                 "attached the template writes their schemas into one: the two were never measured "
                                 "together")
        # Row A52 (decision 44; slices 1-3 pre-registered 2026-10-06): wall-clock dates, a card for every paste, references
        # and a focus, dated notes. Each is refused without its prerequisite; off, no store is built, no mark is made and
        # not one line of any path runs differently.
        self.wall_clock = bool(wall_clock)
        if clock is not None and not callable(clock):
            raise TypeError(f"clock is a callable returning an aware datetime, got {clock!r}")
        self.clock = clock or local_now
        self.doc_cards = doc_cards_setting(doc_cards)
        if self.doc_cards is not None:
            if self.paste_mode != PASTE_DOCUMENT:
                raise ValueError(f"doc_cards keeps a card for every paste and heads its document view with it, which "
                                 f"only paste_mode={PASTE_DOCUMENT!r} shows; paste_mode is {self.paste_mode!r}")
            if not self.wall_clock:
                raise ValueError("doc_cards dates every card with the wall clock the memory's marks are made by: it "
                                 "needs wall_clock=True")
            if self.paste_ask is not None:
                raise ValueError("doc_cards and paste_ask are two readings of a paste (row A52's reading task replaces "
                                 "row A50b's): the two were never measured together")
            if self.doc_cards == DOC_CARDS_MODEL and not callable(getattr(bridge, "write_many", None)):
                raise TypeError("doc_cards='model' asks the chat model for the gist and needs a bridge with write_many")
        self.doc_refs = bool(doc_refs)
        if self.doc_refs:
            if self.doc_cards is None:
                raise ValueError("doc_refs resolves a reference over the documents' cards: it needs doc_cards")
            if self.clarify:
                raise ValueError("doc_refs and clarify are not measured together: with clarify on, the chat route may put "
                                 "a question back instead of reading the document")
            if tools is not None:
                raise ValueError("doc_refs asks a question about a document with no system message, and with tools "
                                 "attached the template writes their schemas into one: the two were never measured "
                                 "together")
        self._note_rule = None
        if doc_notes is not None:
            from .docs import NOTES_MARGIN, doc_notes_setting

            self._note_rule = doc_notes_setting(doc_notes)
            if not self.doc_refs:
                raise ValueError("doc_notes attaches a told turn to the focused or referenced document: it needs "
                                 "doc_refs")
            if self.tell_voice != TELL_VOICE_OFF:
                raise ValueError("doc_notes names the document in the acknowledgement, which the voiced one (row A34) "
                                 "does not: the two were never measured together")
            if self._note_rule[0] == NOTES_MARGIN and not callable(getattr(bridge, "choice_margins", None)):
                raise TypeError("doc_notes='margin:<tau>' reads the chat model's margins on a choice among the "
                                "candidates' cards (amendment 5) and needs a bridge with choice_margins")
        self.doc_notes = None if doc_notes is None else str(doc_notes)
        self.docs = None
        if self.doc_cards is not None:
            from .docs import DocStore

            self.docs = DocStore(self.memory.d_key, key_id(self.memory.encoder_id))
        # The focused document (slice 2, `docs.DocFocus`), never saved; and the turn's record while a turn runs.
        self.focus = None
        self._doc_turn: dict | None = None
        # The file this memory was read from or saved to, None for a memory that is no file's (the read-only audit,
        # 2026-10-06): with the cards off, a deletion reaches a document store saved beside it (`forget`).
        self._memory_path: Path | None = None
        # What the last `turn_detail` wrote, and what its acknowledgement was made of: a transcript
        # records them beside the reply, whatever the voice, so the fixed-string floor and the
        # voiced arm are judged against the same reference.
        self.last_turn: dict = {"writes": [], "ack": None}
        # Row A55 (design §5.1): the failure hunt's trace of every turn (`TurnTrace`), off by default, and the one a
        # turn is writing while it runs.
        self.trace = bool(trace)
        self._turn_trace: TurnTrace | None = None

    # ----- construction ------------------------------------------------------------------------

    def _new_said(self) -> LatentMemory:
        """An empty self store beside the told one (row A33): the told memory's thresholds, tier and
        precision, no write gate, no composition, and ids from `SELF_ID_BASE` up so no self id is
        ever a told id. With ``self_verbatim`` (row A33 v2) it also keeps each entry's text."""
        m = self.memory
        keep = {"keep_debug_text": True} if getattr(self, "self_verbatim", False) else {}
        said = LatentMemory(m.d_key, config=replace(m.config, compose=False, **keep), worth=None,
                            encoder_id=m.encoder_id, latents_on=m.latents_on, latents_dir=m.latents_dir,
                            payload_dtype=m.payload_dtype)
        said._next_id = SELF_ID_BASE
        return said

    @property
    def encoder_id(self) -> str | None:
        """The encoder's name, when it has one. A bare ``types.Encoder`` (a test's stub) has
        none, and then nothing is checked and nothing is stamped."""
        return getattr(self.encoder, "encoder_id", None)

    @staticmethod
    def _check_reader_form(reader, memory, *, reader_form, text_reader, reconstructor, text_reads, text_words,
                           checks_read, answerer, compose, consolidate_weights, edit_weights, clarify, tools,
                           record_think, record_call) -> None:
        """Decision 46's settings (row A54), checked before anything is built: each knob refused where it would
        be read by nothing, a text reader required where one reads, and the text reader refused beside every
        setting nobody measured it with."""
        if reader_form not in READER_FORMS:
            raise ValueError(f"reader_form is one of {READER_FORMS}, got {reader_form!r}")
        if text_reads not in TEXT_READS:
            raise ValueError(f"text_reads is one of {TEXT_READS}, got {text_reads!r}")
        if text_words not in TEXT_WORDS:
            raise ValueError(f"text_words is one of {TEXT_WORDS}, got {text_words!r}")
        if checks_read not in CHECKS_READ:
            raise ValueError(f"checks_read is one of {CHECKS_READ}, got {checks_read!r}")
        if reader_form == READER_LATENTS:
            if (text_reader is not None or reconstructor is not None or text_reads != TEXT_AFTER_FETCH
                    or text_words != TEXT_ARCHIVE or checks_read != CHECKS_WORDS):
                raise ValueError("text_reader, reconstructor, text_reads, text_words and checks_read are decision 46's "
                                 "and are read only at reader_form='text': at 'latents' each would be given and never "
                                 "read")
            return
        if text_reader is None:
            raise TypeError("reader_form='text' hands a text-trained reader the recalled entries' words and needs one "
                            "(text_reader; reader.load_text_twin builds T17 on the latent reader's base): answering "
                            "with the latent reader instead would report its numbers under the text arm's name")
        cfg = getattr(getattr(text_reader, "model", None), "cfg", None)
        if cfg is not None and cfg.memory_form != "text":
            raise ValueError(f"text_reader reads {cfg.memory_form!r}, not words: it is not a text reader")
        mine = getattr(getattr(reader, "model", None), "cfg", None)
        if cfg is not None and mine is not None and cfg.max_entries != mine.max_entries:
            raise ValueError(f"the text reader reads {cfg.max_entries} entries and the latent reader {mine.max_entries}: "
                             "decision 46 hands it the number the latent reader is handed, and a smaller context would "
                             "drop the oldest without a count")
        rec = reader if reconstructor is None else reconstructor
        if not (callable(getattr(rec, "reconstruct_batch", None)) or callable(getattr(rec, "reconstruct", None))):
            raise TypeError("an entry with no words is handed the reconstructor's reconstruction, and "
                            f"{type(rec).__name__} cannot reconstruct")
        for hit, what in ((answerer == BRIDGE, "the bridge answerer: the ask route's mouth is then the bridge"),
                          (bool(compose) or bool(getattr(getattr(memory, "config", None), "compose", False)),
                           "composition"),
                          (bool(consolidate_weights) or bool(edit_weights),
                           "the weight edits (consolidate_weights, edit_weights)"),
                          (bool(clarify), "clarify"), (tools is not None, "tools"),
                          (bool(record_think), "R4's think dump (record_think)")):
            if hit:
                raise ValueError(f"reader_form='text' is refused beside {what}. Decision 46 puts the text reader on the "
                                 "ask route alone, and nothing else was measured with it")
        if text_reads == TEXT_OWN and not getattr(text_reader, "has_query_head", False):
            # The call rule's own check (`__init__`, on the hop's reader) refuses a text reader with no call head.
            raise ValueError("text_reads='own' is shape T: the text reader's own hop over words, and this text reader "
                             "has no query head (T17 has none until row A54a trains its hop, and no call head until "
                             "A54a trains its call). Load a text checkpoint that carries them, or read after the "
                             "latent reader's fetch (text_reads='after-fetch', shape H)")

    @property
    def _reads_text(self) -> bool:
        """Whether a text reader reads the ask route's recall (decision 46). False on a ``Mind`` built before it."""
        return getattr(self, "reader_form", READER_LATENTS) == READER_TEXT

    @property
    def _own_reads(self) -> bool:
        """Shape T: the text reader's own call and fetch (``text_reads="own"``)."""
        return self._reads_text and getattr(self, "text_reads", TEXT_AFTER_FETCH) == TEXT_OWN

    @property
    def _hop_reader(self):
        """Whose query head the hop asks with: the latent reader's, or under shape T the text reader's own."""
        return self.text_reader if self._own_reads else self.reader

    def reader_record(self) -> dict:
        """Who reads the ask route's recall, as every artefact names it (decision 46): ``{"form": "latents"}``, or
        the text reader's settings and what it was built from."""
        if not self._reads_text:
            return {"form": READER_LATENTS}
        info = dict(getattr(self.text_reader, "info", None) or {})
        return {"form": READER_TEXT, "reads": self.text_reads, "words_from": self.text_words,
                "checks": self.checks_read,
                "text_reader": {k: info.get(k) for k in ("lm", "memory_form", "max_entries", "query_head", "call_head",
                                                         "shared_base")},
                "reconstructor": "reader" if self.reconstructor is self.reader else type(self.reconstructor).__name__}

    def _bind(self, memory: LatentMemory) -> None:
        """Refuse a memory that is not this encoder's, and stamp a fresh one that is unnamed."""
        if memory.d_key != getattr(self.encoder, "d_key", memory.d_key):
            raise ValueError(f"this encoder writes {self.encoder.d_key}-dimensional keys and the memory holds {memory.d_key}")
        mine = self.encoder_id
        if mine is not None:
            if memory.encoder_id in ("unset", None):
                memory.encoder_id = mine
            elif memory.encoder_id != mine:
                raise EncoderMismatch(
                    f"the memory was written by encoder {memory.encoder_id!r} and this one is {mine!r}: "
                    "its keys are addresses in a different space")
        shape = (getattr(self.encoder, "K", None), getattr(self.encoder, "d_lat", None))
        if memory.K is not None and None not in shape and (memory.K, memory.d_lat) != shape:
            raise ValueError(f"the memory holds latents of shape {(memory.K, memory.d_lat)} and this encoder writes {shape}")
        if self._compose_overrides:
            # ``replace`` and not attribute assignment, so the config revalidates itself.
            memory.config = replace(memory.config, **self._compose_overrides)
        self.memory = memory
        # Which memory this is, counted: row A31's shuffled-query control takes a query emitted
        # over *another* memory, and an ``id`` can be reused once the old memory is collected.
        self._memory_epoch = getattr(self, "_memory_epoch", -1) + 1

    @classmethod
    def load(
        cls,
        checkpoint: str,
        *,
        device: str = "cpu",
        memory_path: str | None = None,
        worth_path: str | None = None,
        config: MemoryConfig | None = None,
        merge: bool | None = None,
        batch_size: int = 16,
        cpu_weights: str = "float32",
        answerer: str = DEFAULT_ANSWERER,
        bridge_gate: str = DEFAULT_BRIDGE_GATE,
        bridge_collapse: bool = DEFAULT_BRIDGE_COLLAPSE,
        bridge_lm: str | None = None,
        bridge_device: str | None = None,
        bridge_max_new_tokens: int = 64,
        bridge_history: int = 6,
        bridge_batch: int = 8,
        phrase: bool | None = None,
        correct: str = DEFAULT_CORRECT,
        latents_on: str = "ram",
        latents_dir=None,
        payload_dtype: str | None = None,
        reader_form: str = READER_LATENTS,
        text_checkpoint: str | None = None,
        **kwargs,
    ) -> "Mind":
        """Build a ``Mind`` from a reader checkpoint, and optionally an existing memory and gate.

        ``reader_form="text"`` (decision 46, row A54) also loads ``text_checkpoint``, a text-trained reader,
        on this checkpoint's own base weights (`reader.load_text_twin`; two 1.7B bases do not fit one card),
        and makes it the ask route's reader. The latent reader is then never merged, whatever ``merge``
        would have defaulted to: its base weights are the text reader's too. At ``"latents"`` nothing new is
        loaded or passed, and ``text_checkpoint`` is refused.

        ``latents_on`` and ``latents_dir`` are where the memory keeps its payload (row A32,
        `memory.LatentMemory`): ``"ram"``, ``"pinned"``, ``"mmap"`` or ``"auto"``, passed through
        to the memory built here and carried by every ``reset_memory`` after it. ``payload_dtype``
        (``"f16"``, ``"int8"``, ``"int4"``; `quant`) is what a stored row is, carried the same way:
        None is ``f16`` for a fresh memory and the file's own for one read from disk.

        The reader checkpoint carries the compressor, so the encoder comes out of the same file
        and its ``encoder_id`` is the one a memory file must name. ``config`` always wins; when
        it is absent, the thresholds a fresh memory starts with come from the worth file's own
        report (`scripts/train_worth.py` writes them into its ``meta``), because a cut chosen on
        one calibration means nothing under another. A memory read from disk keeps the config it
        was run with unless ``config`` overrides it.

        ``cpu_weights`` (``"float32"``, ``"float16"``, ``"int8"``) shrinks the reader's frozen base
        weights (`reader.quantize_dynamic_bases`), which is how the 360M gist reader fits in the
        memory A9 allows on the user's VPS. It changes no address: the encoder identity is hashed
        over the memory tokens and the encoder adapter, which stay float32, so the same memory
        file is read at any of the three.

        ``bridge_lm`` loads row A14's instruct model beside the reader and is what makes
        ``answerer="bridge"`` possible; it is loaded whenever it is named, so a reader-answering
        ``Mind`` can still be asked for the bridge arm and the gold-text ceiling over the same
        memory. **``bridge_lm="self"`` loads nothing** (decision 20): the bridge is the reader's
        own language model with its adapters switched off (`bridge.TextBridge.from_reader`),
        which is how a 1.5B reader converses on a 6 GB card, where a second copy of it does not
        fit. ``bridge_device`` defaults to ``device`` -- one GPU, and a bridge on the CPU
        beside a GPU reader is a configuration nobody asked for by accident; at ``"self"`` there
        is one model and it is wherever the reader is. ``bridge_gate`` and
        ``bridge_collapse`` are named here rather than left to ``**kwargs`` for the same reason
        ``answerer`` is: each decides what an arm of row A14 *is* -- which questions the bridge is
        asked, and which entries it is shown -- and a caller reading this signature has to see
        them.

        ``phrase`` defaults to **on at ``bridge_lm="self"`` and off everywhere else**, which is
        decision 20's configuration in one place: the self bridge exists so the assistant can
        speak English, and a span is not English. Given explicitly, it is obeyed.

        ``correct`` is row A19's and is named here for the reason ``answerer`` is: it decides
        what an arm *is* -- whether an answer is the reader's first pass or that pass re-read
        against the memory -- and a caller reading this signature has to see it. It defaults to
        ``"off"``, and at ``"denoise"`` a bridge must have been loaded (``bridge_lm="self"`` is
        the arrangement the bench measured) or the constructor refuses it.
        """
        from .bridge import SELF_LM  # transformers is not imported by naming a constant
        from .reader import load_reader  # torch, and only here
        from .worth import WorthScorer

        if reader_form not in READER_FORMS:
            raise ValueError(f"reader_form is one of {READER_FORMS}, got {reader_form!r}")
        if reader_form == READER_TEXT:
            if not text_checkpoint:
                raise ValueError("reader_form='text' reads with a text-trained reader: name its checkpoint "
                                 "(text_checkpoint)")
            if merge:
                raise ValueError("reader_form='text' builds the text reader on the latent reader's base weights, and a "
                                 "merge would fold the latent reader's adapter into them: merge is refused")
            merge = False
        elif text_checkpoint is not None:
            raise ValueError("text_checkpoint is the text reader of reader_form='text'; at reader_form="
                             f"{reader_form!r} it would be loaded and never read")
        reader = load_reader(checkpoint, device, merge=merge, batch_size=batch_size, cpu_weights=cpu_weights)
        encoder = getattr(reader, "encoder", None)
        if encoder is None:
            raise ValueError(f"{checkpoint} has no compressor (memory_form is not 'latents'); it cannot drive a memory")
        text = {}
        if reader_form == READER_TEXT:
            from .reader import load_text_twin  # torch, and only here

            text = {"reader_form": READER_TEXT, "text_reader": load_text_twin(text_checkpoint, reader,
                                                                              batch_size=batch_size)}
        worth = WorthScorer.load(worth_path) if worth_path else None
        if memory_path and Path(memory_path).is_file():
            memory = LatentMemory.load(memory_path, encoder_id=encoder.encoder_id, worth=worth,
                                       latents_on=latents_on, latents_dir=latents_dir, payload_dtype=payload_dtype)
            if config is not None:
                memory.config = config
        else:
            memory = LatentMemory(encoder.d_key, config=config or cls.config_for(worth), worth=worth,
                                  encoder_id=encoder.encoder_id, latents_on=latents_on, latents_dir=latents_dir,
                                  payload_dtype=payload_dtype or "f16")
        bridge = None
        if bridge_lm:
            from .bridge import TextBridge  # transformers, and only here

            kw = dict(max_new_tokens=bridge_max_new_tokens, max_history=bridge_history, batch_size=bridge_batch)
            bridge = (TextBridge.from_reader(reader, **kw) if str(bridge_lm) == SELF_LM
                      else TextBridge.load(bridge_lm, bridge_device or device, **kw))
        if phrase is None:
            phrase = str(bridge_lm or "") == SELF_LM
        mind = cls(encoder, reader, memory, answerer=answerer, bridge=bridge, bridge_gate=bridge_gate,
                   bridge_collapse=bridge_collapse, phrase=bool(phrase), correct=correct, **text, **kwargs)
        if mind.said is not None and memory_path and said_path(memory_path).is_file():
            mind._load_said(said_path(memory_path))
        if getattr(mind, "docs", None) is not None and memory_path and Path(memory_path).is_file():
            # Row A52: the document store beside the memory read from disk, or one backfilled from its pastes.
            mind._load_docs(memory_path)
        # Row A52: the file this memory is (and will be saved to), where a deletion with the cards off looks for a store.
        mind._memory_path = Path(memory_path) if memory_path else None
        return mind

    @staticmethod
    def config_for(worth) -> MemoryConfig:
        """The memory thresholds a trained gate was calibrated with, defaults for the rest."""
        meta = getattr(worth, "meta", None) or {}
        kw = {name: float(meta[name]) for name in ("worth_reject", "worth_consolidate") if meta.get(name) is not None}
        return MemoryConfig(**kw)

    # ----- being told --------------------------------------------------------------------------

    def tell(self, text: str, *, source: str | None = None) -> list[WriteResult]:
        """Learn one input. Multi-sentence text is split and observed one sentence at a time,
        because a memory entry is a statement and a paragraph is several."""
        return self.tell_many([text], source=source)[0].writes

    def remember_reply(self, line: str, reply: str, *, prefix: bool = True) -> WriteResult | None:
        """Write what it answered to ``line`` into the self store (row A33); None with the store off.

        One entry, ``self_entry_text(line, reply)``, through the same encoder as a told line and
        observed with no gate, because the gate was fitted on what people say and would refuse
        most of what an assistant does. The self store's clock ticks; the told store is not
        touched, its clock does not move and ``sleep_every`` does not count it. ``prefix=False``
        is the row's mutant M1 (the reply without the request).
        """
        if self.said is None:
            return None
        said = self_entry_text(line, reply, prefix=prefix)
        enc = self.encoder.encode([said])[0]
        got = self.said.observe(enc, source=SELF_SOURCE, debug_text=said)
        if getattr(self, "_turn_trace", None) is not None:
            # Row A55: the self store's write, with the words its entry keeps now.
            self._turn_trace.self_write(said, got, _entry_words(self.said, got.entry_id))
        return got

    def tell_many(self, texts: list[str], *, source: str | None = None) -> list[TellResult]:
        """``tell`` over many inputs, encoding them in one pass.

        Same writes in the same order as calling ``tell`` on each; the difference is that the
        backbone sees one batch instead of one sentence at a time, which is the whole cost of
        writing a few thousand sentences into a memory.

        What one entry is follows ``tell_unit`` (row A14 T1). In every mode a `TellResult`'s
        ``sentences``, ``writes`` and ``encoded`` are aligned and are **the units written**, so an
        evaluator's gold and shuffled arms read exactly what the memory holds:

        * ``"sentence"``: one entry per sentence, key and latents from that sentence.
        * ``"cue-merge"``: a sentence the write gate refuses, or one that names nobody
          (`bind.mentions`: no relation, no name, no first person), is carried into the next
          sentence of the same line (a run of them all into the first one that is kept; the last
          sentence of a line is never carried, having nothing to go to). The written entry's
          **latents** -- what the reader reads -- are the encoding of the merged text ("Wait,
          that's not right. My film is Fargo."), and so is its debug text; its **key** -- what the
          gate scores and recall matches -- is the kept sentence's own key from the same batch
          ``"sentence"`` encodes, so the gate decision and the recall address are unchanged. A
          carried sentence still costs what it costs at ``"sentence"``: one clock tick and one
          count toward ``sleep_every``. One the gate refuses is still observed (a refusal changes
          nothing but the tick and the memory's counters, byte for byte as at ``"sentence"``);
          one the gate would admit but that names nobody is not written (a tick only), which is
          the one place the stored set differs from ``"sentence"``'s. The same-address rule
          (a key within ``dup_key_sim``) compares *latents* to tell a repeat from a change, so on
          such a collision the merged latents may choose differently; old and new versions of a
          fact sit at key cosine 0.55-0.90 in the dev episodes, so it almost never arises.
        * ``"line"``: the whole line is one entry, key and latents, as the reader was trained
          (`scripts/train_reader.py`, ``task["facts"]``); the gate scores the line's key. The line
          counts its sentences toward ``sleep_every``, and a sleep falls after the line that
          crosses a multiple.
        * ``"retire"`` (row A14 T2): every write is ``"sentence"``'s, byte for byte. A sentence
          ``"cue-merge"`` would have carried a cue into (the one after a run of refused or
          nameless sentences in its line) is a **correction**; right after it is written, the
          nearest live entry naming its subject is retired if its key cosine clears
          ``retire_floor`` (`_retire_for`). Each correction adds a row to ``retirements``. With
          ``retire_scorer`` (row A14 T5) every sentence is a correction and the scorer decides.

        With ``keep_told_text`` (decision 38) every write also hands the memory the text its latents were
        encoded from -- the sentence, the merged run, the line -- as the entry's archive (`_archived`).
        """
        src = self.source if source is None else str(source)
        unit = self.tell_unit
        if unit == TELL_LINE:
            groups = [[str(t).strip()] if str(t).strip() else [] for t in texts]
        else:
            groups = [split_sentences(t) for t in texts]
        flat = [s for group in groups for s in group]
        encoded = list(self.encoder.encode(flat)) if flat else []
        plans = None
        if unit == TELL_CUE_MERGE:
            plans, merged, at = [], [], 0
            for sentences in groups:
                encs = encoded[at:at + len(sentences)]
                at += len(sentences)
                plans.append(self._cue_merge_plan(sentences, encs))
                merged.extend(" ".join(sentences[j] for j in run) for run in plans[-1] if len(run) > 1)
            # The merged texts are encoded in a batch of their own and only their latents are used,
            # so the keys above are the very floats "sentence" writes.
            merged_enc = iter(list(self.encoder.encode(merged)) if merged else [])
        out: list[TellResult] = []
        at = 0
        for n_line, (text, sentences) in enumerate(zip(texts, groups)):
            encs = encoded[at:at + len(sentences)]
            at += len(sentences)
            if plans is None:
                writes = []
                if unit == TELL_RETIRE:
                    marked = {run[-1] for run in self._cue_merge_plan(sentences, encs) if len(run) > 1}
                for j, (sentence, enc) in enumerate(zip(sentences, encs)):
                    if unit == TELL_RETIRE:
                        fresh = self.memory._next_id  # every id issued from here on is new
                    writes.append(self.memory.observe(enc, source=src, debug_text=sentence, **self._archived(sentence)))
                    if unit == TELL_RETIRE:
                        # Before the clock's sleep, so that sleep already sees the retired entry.
                        # Row A14 T5: with the scorer, every sentence is a potential correction.
                        self._retire_write(writes[-1], enc, sentence, fresh=fresh,
                                           correction=self.retire_scorer is not None or j in marked)
                    self._count_told(len(split_sentences(sentence)) if unit == TELL_LINE else 1)
                out.append(TellResult(text=text, sentences=sentences, writes=writes, encoded=encs))
                continue
            units, writes, written = [], [], []
            for run in plans[n_line]:
                for j in run[:-1]:
                    if self._gate_refuses(encs[j]):
                        got = self.memory.observe(encs[j], source=src, debug_text=sentences[j],
                                                  **self._archived(sentences[j]))
                        if got.action != "rejected":  # the gate predicate drifted from `observe`'s own
                            raise RuntimeError(f"cue-merge predicted a refusal and the memory {got.action} "
                                               f"{sentences[j]!r}")
                    else:
                        self.memory._tick(None)  # a carried sentence still takes its tick
                    self._count_told(1)
                kept = run[-1]
                if len(run) > 1:
                    enc = Encoded(key=encs[kept].key, latents=next(merged_enc).latents)
                    said = " ".join(sentences[j] for j in run)
                else:
                    enc, said = encs[kept], sentences[kept]
                writes.append(self.memory.observe(enc, source=src, debug_text=said, **self._archived(said)))
                self._count_told(1)
                units.append(said)
                written.append(enc)
            out.append(TellResult(text=text, sentences=units, writes=writes, encoded=written))
        return out

    def _archived(self, text: str) -> dict:
        """What a told write hands the memory for its archive (decision 38): the text its latents were
        encoded from, with ``keep_told_text`` on, and nothing at all off, so the call is the one it was."""
        return {"told_text": text} if getattr(self, "keep_told_text", False) else {}

    def tell_paste(self, text: str = "", *, units: list[str] | None = None) -> PasteResult:
        """Keep a block the user pasted (row A42 v2, decision 36): every unit of it one entry, in order.

        The units are `paste_units` of ``text`` -- its sentences and lines as the tell path splits them,
        each table row with its header attached -- or ``units`` as given (the breakdown-v2 arm's model-
        written lines). They are encoded in one batch, as `tell_many` encodes, and written with the
        write gate's rule switched off for the length of the paste and nothing else (``worth_reject`` at
        minus infinity, the A42 ``lines`` arm's bypass): the user asked for the block to be kept, so no
        line of it is turned away; the worth is still scored and kept with each entry, sleep reads it as
        for any entry, and the memory's same-address rules apply against every entry outside this paste
        (never between two of its own lines, `memory.PASTE_PREFIX`). Every entry is written with
        ``source`` `paste_source` of the paste's id -- the memory's clock at its first unit, unique in
        this memory -- and, away from ``paste_mode="latent"``, with its words kept. Each unit counts one
        sentence toward ``sleep_every``. Nothing is told by the tell path, and no turn is taken.

        Row A52: with ``wall_clock`` the paste's ticks are dated first (`LatentMemory.mark_wall`); with ``doc_cards`` a
        paste of one unit or more gets its card in `docs` after its writes (`_card_paste`), and with ``doc_refs`` it
        becomes the focus. The writes are the setting off's, byte for byte."""
        if self.paste_mode is None:
            raise ValueError("tell_paste keeps a block as a paste, and with paste_mode None nothing would show it "
                             "as one: set paste_mode ('verbatim', 'document' or 'latent')")
        now = None
        if getattr(self, "wall_clock", False):
            now = self._now()
            self.memory.mark_wall(now.timestamp())
        units = paste_units(text) if units is None else [str(u).strip() for u in units if str(u).strip()]
        paste = int(self.memory.now) + 1
        source = paste_source(paste)
        keep = self.paste_mode != PASTE_LATENT
        encoded = list(self.encoder.encode(units)) if units else []
        writes: list[WriteResult] = []
        saved = self.memory.config
        self.memory.config = replace(saved, worth_reject=-math.inf)
        try:
            for unit, enc in zip(units, encoded):
                writes.append(self.memory.observe(enc, source=source, debug_text=unit,
                                                  kept_text=unit if keep else None))
                self._count_told(1)
        finally:
            self.memory.config = saved
        got = PasteResult(text=str(text), sentences=units, writes=writes, encoded=encoded, paste=paste)
        if getattr(self, "docs", None) is not None and units:
            self._card_paste(got, now)
        return got

    # ----- row A52: documents remembered, found again and noted -------------------------------------------------------

    def _now(self) -> datetime:
        """The clock's reading, refused unless it is an aware ``datetime``: a naive time has no zone to date in."""
        now = self.clock()
        if not isinstance(now, datetime) or now.tzinfo is None or now.utcoffset() is None:
            raise TypeError(f"Mind.clock returns an aware datetime (the zone dates are read in), got {now!r}")
        return now

    def _cards(self):
        """Row A52's store when it holds a card, else None: every hook below returns on None before any encode."""
        docs = getattr(self, "docs", None)
        return docs if docs is not None and len(docs) else None

    def _docs_live(self) -> bool:
        """Inside a turn of `turn_detail` with ``doc_refs`` on and a card in the store: where slice 2's hooks read."""
        return (bool(getattr(self, "doc_refs", False)) and getattr(self, "_doc_turn", None) is not None
                and self._cards() is not None)

    def _unit_key(self, key) -> np.ndarray:
        return self.memory._unit(key)

    def _card_paste(self, got: PasteResult, now: datetime) -> None:
        """Slice 1: the card of one paste (`docs.new_doc`), its key encoded from `docs.card_text`, kept in the store;
        with ``doc_refs`` the paste is the focus. ``doc_cards="model"`` asks the chat model for the gist first."""
        from .docs import DocFocus, new_doc

        text = got.text if str(got.text).strip() else "\n".join(got.sentences)
        doc = new_doc(paste=got.paste, text=text, units=got.sentences, entry_ids=[w.entry_id for w in got.writes],
                      keys=np.stack([np.asarray(e.key, np.float32) for e in got.encoded]), when=now,
                      count=self._self_chat_count(), d_key=self.memory.d_key)
        if self.doc_cards == DOC_CARDS_MODEL:
            self._model_gist(doc)
        doc.card_key = self._unit_key(self.encoder.encode([doc.card()])[0].key)
        self.docs.add(doc)
        if self.doc_refs:
            self.focus = DocFocus(doc.doc_id, "paste", at=now.timestamp())

    def _model_gist(self, doc) -> None:
        """``doc_cards="model"``: one call to the chat model (`TextBridge.write_many`, adapters off, thinking off, no
        clock) over the paste's head and tail, for the gist, and for the title where the rule found none. A reply
        that comes back empty, cut or unreadable leaves the rule's card as it was."""
        from .docs import GIST_NEW_TOKENS, gist_prompt, read_gist

        prompt, need_title = gist_prompt(doc, self._self_chat_count())
        got = self.bridge.write_many([[{"role": "user", "content": prompt}]], max_new_tokens=GIST_NEW_TOKENS)[0]
        title, gist = read_gist(got.text, need_title)
        if gist:
            doc.gist, doc.gist_from = gist, DOC_CARDS_MODEL
        if title:
            doc.title, doc.title_from, doc._names = title, DOC_CARDS_MODEL, None

    def _recard(self, docs) -> None:
        """Cards written again by rule after a deletion took units out of them: a gist may quote a forgotten line."""
        from .docs import doc_kind, doc_title, head_gist

        docs = list(docs)
        for doc in docs:
            text = "\n".join(doc.units)
            doc.kind = doc_kind(text)
            doc.title, doc.title_from = doc_title(text, doc.kind)
            doc.gist, doc.gist_from = head_gist(doc.units, doc.title), DOC_CARDS_HEAD
        for doc, enc in zip(docs, self.encoder.encode([d.card() for d in docs]) if docs else []):
            doc.card_key = self._unit_key(enc.key)

    def _load_docs(self, path) -> None:
        """The store saved beside the memory at ``path``; for a memory with pastes and no store, one backfilled from the
        lines it still holds (rule cards, no dates, survivors only); else an empty one. The focus ends."""
        from .docs import DocStore

        side, kid = docs_path(path), key_id(self.memory.encoder_id)
        if side.is_file():
            self.docs = DocStore.load(side, key_id=kid)
        elif self.memory.has_source(PASTE_PREFIX):
            self.docs = DocStore.backfill(self.memory, d_key=self.memory.d_key, key_id=kid,
                                          count=self._self_chat_count())
            for doc, enc in zip(self.docs, self.encoder.encode([d.card() for d in self.docs]) if len(self.docs) else []):
                doc.card_key = self._unit_key(enc.key)
        else:
            self.docs = DocStore(self.memory.d_key, kid)
        self.focus = None

    def forget_doc(self, doc_id: int) -> dict | None:
        """``/forget doc <id>``: a whole document out of the store, and every live entry of it out of the memory -- its
        pasted lines and its notes -- because a deletion must reach every copy (A17's lesson). None when the store
        holds no such document."""
        from .docs import note_source

        if getattr(self, "docs", None) is None:
            raise ValueError("forget_doc reads row A52's document store, which doc_cards keeps: it is off")
        doc = self.docs.get(doc_id)
        if doc is None:
            return None
        sources = {paste_source(p) for p in doc.pastes} | {note_source(doc.doc_id)}
        ids = sorted(m.entry_id for store in (self.memory.fast, self.memory.slow) for m in store.meta
                     if m.source in sources)
        gone = sum(bool(self.memory.forget(i)) for i in ids)
        self.docs.delete(doc.doc_id)
        if self.focus is not None and self.focus.doc_id == doc.doc_id:
            self.focus = None
        return {"doc_id": doc.doc_id, "title": doc.title, "entries": gone}

    def _docs_of(self, ids) -> dict[int, int]:
        """``{entry_id: doc_id}`` for each of ``ids`` that is a pasted line or a note of a document in the store."""
        out = {}
        for i, (source, _) in self.memory.provenance([int(i) for i in ids if int(i) < SELF_ID_BASE]).items():
            doc = self.docs.of_source(source)
            if doc is not None:
                out[i] = doc.doc_id
        return out

    def _doc_turn_start(self, text: str) -> None:
        """Slice 2's hook at the top of `turn_detail`: the turn's record (``last_turn["docs"]``), then -- with a card in
        the store, and only then -- the focus's lapses (a deleted document, a gap of more than two hours, a closing
        remark, before the turn is answered) and the turn's reference, resolved over the cards at the recall floor
        (`docs.DocStore.resolve`; one encode, only when a reference is read). A closing remark's lapse holds for its
        whole turn (the read-only audit, 2026-10-06): its reference takes no focus, nor does anything its calls open
        (`_doc_turn_end`)."""
        from .docs import FOCUS_GAP_S, DocFocus, closing_remark, doc_reference

        turn = {"store": 0 if self.docs is None else len(self.docs), "focus_before": None, "lapsed": None,
                "closing": False, "ref": None, "resolved": None, "named_none": False, "resolution": None, "hits": [],
                "opened": [], "rerouted": [], "reading": [], "attach": [], "focus_checks": [], "focus_after": None}
        self.last_turn["docs"] = turn
        self._doc_turn = turn
        if not turn["store"]:
            return
        now = self._now()
        turn["at"] = now.isoformat()
        turn["closing"] = closing = closing_remark(text)
        focus = self.focus
        if focus is not None:
            turn["focus_before"] = focus.record()
            lapsed = ("deleted" if self.docs.get(focus.doc_id) is None else
                      "gap" if now.timestamp() - focus.at > FOCUS_GAP_S else
                      "closing" if closing else None)
            if lapsed:
                self.focus, turn["lapsed"] = None, lapsed
        ref = doc_reference(text, now)
        if ref is None:
            return
        turn["ref"] = ref.record()
        got = self.docs.resolve(ref, self.encoder.encode([str(text)], as_query=True)[0].key, now, floor=self.min_sim)
        turn["resolution"] = got
        turn["resolved"], turn["named_none"] = got["doc"], got["named_none"]
        if got["doc"] is not None and not closing:
            self.focus = DocFocus(got["doc"], "reference", at=now.timestamp())

    def _doc_turn_end(self) -> None:
        """Slice 2's focus after the turn: refreshed by a reference, a reading task or a note; moved to a document a
        reading task read or a note went to; otherwise one turn less, and gone after `docs.FOCUS_TURNS` (the cheapest
        version's fixed focus). After a closing remark nothing is in focus, whatever the turn's own calls opened (the
        read-only audit).

        Amendment 1 (2026-10-06, A52's dev): a plain recall hit, and a chat view it opened, neither refresh nor move the
        focus. They did, so the focus never lapsed: dev's focus was right on 132 of 345 turns, and 49 of 120
        gold-unfocused turns were asked as reading tasks against a guard of 5 %. ``hits`` and ``opened`` stay in the
        turn's record."""
        from .docs import FOCUS_TURNS, DocFocus

        turn, self._doc_turn = self._doc_turn, None
        if turn is None or not turn["store"]:
            return
        if turn["closing"]:
            self.focus = turn["focus_after"] = None
            return
        now = self._now().timestamp()
        noted = [a["doc"] for a in turn["attach"] if a["doc"] is not None]
        read = [r["doc"] for r in turn["reading"]]
        touched = set(read) | set(noted) | ({turn["resolved"]} if turn["resolved"] is not None else set())
        focus = self.focus
        if focus is not None and focus.doc_id in touched:
            focus.turns_left, focus.at = FOCUS_TURNS, now
        else:
            moved = next((d for d in [*read, *noted] if focus is None or d != focus.doc_id), None)
            if moved is not None and self.docs.get(moved) is not None:
                self.focus = DocFocus(moved, "reading" if moved in read else "note", at=now)
            elif focus is not None:
                focus.turns_left -= 1
                if focus.turns_left <= 0:
                    self.focus, turn["lapsed"] = None, turn["lapsed"] or "turns"
        turn["focus_after"] = None if self.focus is None else self.focus.record()

    def _seen(self, docs: dict[int, int], key: str) -> None:
        """Add the documents of ``docs`` (an entry-to-document map) to the turn's ``key`` list, once each, in order."""
        turn = self._doc_turn
        for d in docs.values():
            if d not in turn[key]:
                turn[key].append(d)

    def _doc_reroute(self, sentence: str) -> str | None:
        """Slice 2's reroute, where A42's sits: why a piece routed to ask goes to chat -- the turn's reference resolved
        or named none, A42's rule (its recall hits a pasted line), or its recall hits a note -- or None. The recall is
        `_paste_hit`'s, untouched, and it is not made on a memory that holds no paste and no note."""
        from .docs import NOTE_PREFIX

        turn = self._doc_turn
        why = "reference" if turn["resolved"] is not None else "named none" if turn["named_none"] else None
        if why is None and (self.memory.has_source(PASTE_SOURCE) or self.memory.has_source(NOTE_PREFIX)):
            key = self.encoder.encode([sentence], as_query=True)[0].key
            looked, _, _ = self.look_many([sentence], [key], touch=False)
            ids = [r.entry_id for r in looked[0][0]]
            docs = self._docs_of(ids)
            self._seen(docs, "hits")
            why = "paste" if self.pasted(ids) else "note" if docs else None
        if why is not None:
            turn["rerouted"].append({"piece": sentence, "why": why})
        return why

    def _note_for(self, piece: str):
        """Slice 3: the document a told piece is a note on, or None (`docs.attach`), recorded in the turn; and the
        piece's encoding when the variant made one (``sim``, ``margin``), for the write to reuse. Amendment 5
        (2026-10-06): ``margin`` asks one choice among the candidates' card lines (`TextBridge.choice_margins`), and
        ``rule`` with nothing in focus reads every document of the store for the one the piece names."""
        from .docs import NOTES_MARGIN, NOTES_RULE, attach

        variant, tau = self._note_rule
        turn = self._doc_turn
        focus = None if self.focus is None else self.docs.get(self.focus.doc_id)
        life = any(w in FIRST_PERSON for w in words(piece))
        enc, candidates = None, []
        if variant != NOTES_RULE:
            enc = self.encoder.encode([piece])[0]
            q = self._unit_key(enc.key)
            for doc in self.docs:
                best = float((doc.unit_keys @ q).max()) if len(doc.unit_keys) else -1.0
                if doc is focus or doc.doc_id == turn["resolved"] or best >= self.min_sim:
                    candidates.append((doc, best))
        # A closing remark's lapse holds for its whole turn (the read-only audit): the rule's no-focus reading is off in
        # it, so a document named after "gtg" is not noted on as it would be in a turn with nothing in focus.
        doc, why, score = attach(piece, variant=variant, tau=tau, focus=focus, candidates=candidates, life=life,
                                 choose=self.bridge.choice_margins if variant == NOTES_MARGIN else None,
                                 store=[] if turn["closing"] else list(self.docs), tz=self._now().tzinfo)
        turn["attach"].append({"piece": piece, "doc": None if doc is None else doc.doc_id, "why": why,
                               "score": score, "entry_id": None})
        return doc, enc

    def _tell_note(self, piece: str, doc, enc: Encoded | None = None) -> TellResult:
        """Slice 3: ``piece`` written as a note on ``doc``: a told entry with ``source`` "note:<doc_id>" (so A42's paste
        rules leave it alone, and it supersedes and merges as told entries do), its words kept (decision 44.2), the
        write gate bypassed for this one write (44.4), the told archive as decision 38 keeps it. The store logs the
        entry and the date; the note's life is its entry's."""
        from .docs import note_source

        enc = self.encoder.encode([piece])[0] if enc is None else enc
        saved = self.memory.config
        self.memory.config = replace(saved, worth_reject=-math.inf)
        try:
            got = self.memory.observe(enc, source=note_source(doc.doc_id), debug_text=piece, kept_text=piece,
                                      **self._archived(piece))
        finally:
            self.memory.config = saved
        self._count_told(1)
        if got.entry_id is not None:
            self.docs.add_note(doc.doc_id, got.entry_id, self._now())
            turn = getattr(self, "_doc_turn", None)
            if turn is not None and turn["attach"]:
                turn["attach"][-1]["entry_id"] = got.entry_id
        return TellResult(text=piece, sentences=[piece], writes=[got], encoded=[enc])

    def _note_rows(self, doc) -> list[dict]:
        """Slice 3: a document's live notes, the newest on each topic only (`docs.collapse_notes`), oldest first."""
        from .docs import collapse_notes

        return collapse_notes(self.docs.live_notes(doc, self.memory), self.memory.config.topic_sim)

    def _headed(self, view: tuple[str, dict], doc, now: datetime, hide=()) -> tuple[str, dict]:
        """A document view (`paste_document`) with its card line and today's date after the mark and, with notes on,
        its notes after its lines (`docs.with_head`); its record names the document and the notes shown. ``hide`` is
        A43's ``exclude``: a note this turn wrote is the message itself, and is not shown back to its continuation."""
        from .docs import card_line, notes_lines, today_line, with_head

        if doc is None:
            return view
        text, record = view
        rows = [r for r in self._note_rows(doc) if r["entry_id"] not in hide] if self._note_rule is not None else []
        head = [card_line(doc, now.tzinfo), today_line(now)]
        record = {**record, "doc": doc.doc_id, **({"notes": [r["entry_id"] for r in rows]}
                                                  if self._note_rule is not None else {})}
        return with_head(text, head, notes_lines(rows, now.tzinfo)), record

    def _noted(self, shown: list[Recall], mine: dict) -> dict[int, int]:
        """Slice 3: ``{entry_id: paste}`` for each shown note of a document in the store, its paste the document's first:
        a note is shown inside its document's view, as a pasted line is (the architecture's ``apart`` grouping)."""
        from .docs import note_of

        out = {}
        for i, (source, text) in self.memory.provenance([r.entry_id for r in shown if r.entry_id not in mine
                                                         and r.entry_id < SELF_ID_BASE]).items():
            doc = None if note_of(source) is None else self.docs.get(note_of(source))
            if doc is not None and text is not None:
                out[i] = doc.pastes[0]
        return out

    def _apart(self, recalls: list[Recall]) -> dict[int, int]:
        """`collapse`'s groups at a paste mode (row A42 v2): each pasted entry's paste; with row A52's notes on, each note
        of a document in its document's first paste, so notes never collapse its lines nor its lines notes."""
        apart = {i: p["paste"] for i, p in self.pasted([r.entry_id for r in recalls]).items()}
        if self._note_rule is not None and self._cards() is not None:
            apart.update(self._noted(recalls, {}))
        return apart

    def _doc_call(self, text: str, key, recalls: list[Recall], said: list[str], view: dict | None,
                  about_docs: bool, now: datetime | None = None):
        """Slice 2 inside one `converse` call of a turn: the documents its recall hit and its view opened, recorded;
        then, for a call that answers the person's message (``about_docs``), a reading task when the turn resolves to a
        document -- its reference resolved, or a question about the focused document on top of this recall
        (`_focus_reads`) -- as ``("read", (user turn, shown))``; the listing of what was pasted when the turn named a
        document and none matched, as ``("listing", line)``; else None, and the call is asked exactly as the shipped
        line asks it.

        Amendments 1 and 1b (2026-10-06/07): any hit on the focused document made a reading task, so a told fact asked
        about while a document was in focus was asked as a question about the text (dev: 14 of 18 TM probes read, TM
        s12 0.611 against L0's 0.944), and so was a filler in a pile (22 of 60 answered)."""
        from .docs import NONE_MATCHED

        turn = getattr(self, "_doc_turn", None)
        if turn is None or not turn["store"] or view is None or self._cards() is None:
            return None
        hits = self._docs_of([r.entry_id for r in recalls])
        self._seen(hits, "hits")
        opened = {i: self.docs.of_paste(v["paste"]).doc_id for i, v in enumerate(view["shown"])
                  if v["as"] == SHOWN_DOCUMENT and v["paste"] is not None and self.docs.of_paste(v["paste"]) is not None}
        self._seen(opened, "opened")
        if not about_docs:
            return None
        now = self._now() if now is None else now
        if turn["named_none"]:
            # The person named a document and none matched: what was pasted is listed, whatever the recall hit.
            view["listing"] = True
            return "listing", NONE_MATCHED.format(listing=self.docs.listing(now.tzinfo))
        doc_id, why = None, None
        if turn["resolved"] is not None:
            doc_id, why = turn["resolved"], "reference"
        elif self.focus is not None and self._focus_reads(text, recalls, hits):
            doc_id, why = self.focus.doc_id, "focus"
        if doc_id is None or self.docs.get(doc_id) is None:
            return None
        return "read", self._doc_reading(text, key, said, view, self.docs.get(doc_id), why, now)

    def _focus_reads(self, text: str, recalls: list[Recall], hits: dict[int, int]) -> bool:
        """Whether this call reads the focused document (amendments 1 and 1b), all three of:

        1. it is the recall's top hit and no told entry outscores it: its best entry (a line or a note of it,
           ``hits``) scores at least every other recalled entry of the told store -- another document's, a told
           memory, an inference. The self slot is another store and is not weighed; a tie goes to the document;
        2. the turn asks something (`docs.asks_something`): a sign-off right after a paste tops the recall when nothing
           else is there, and asks nothing (amendment 1b; 11 of the 12 gold-unfocused turns amendment 1 still read in
           the CPU replay of dev);
        3. that best score reaches `docs.FOCUS_READ_TAU` (None: focus readings off): a pile holds only its document,
           so every filler topped the recall (39 of 60 read under amendment 1).

        Each check is recorded in the turn (``focus_checks``), read or not. The cut is read from the module when the
        call is made, so a replay can set it (`scripts/a52_replay.py`)."""
        from . import docs as doc_rules

        focus = self.focus.doc_id
        mine = [float(r.sim) for r in recalls if hits.get(r.entry_id) == focus]
        rest = [float(r.sim) for r in recalls if r.entry_id < SELF_ID_BASE and hits.get(r.entry_id) != focus]
        best = max(mine) if mine else None
        top = best is not None and best >= max(rest, default=-math.inf)
        asks = doc_rules.asks_something(text)
        tau = doc_rules.FOCUS_READ_TAU
        reads = bool(top and asks and tau is not None and best >= float(tau))
        self._doc_turn["focus_checks"].append(
            {"doc": focus, "best": None if best is None else round(best, 6),
             "rest": None if not rest else round(max(rest), 6), "top": bool(top), "asks": asks, "tau": tau,
             "reads": reads})
        return reads

    def _doc_reading(self, text: str, key, said: list[str], view: dict, doc, why: str, now: datetime):
        """The reading task of a turn resolved to ``doc`` (the registration, with A50b's lesson): its lines from the
        store, A42's view seeded with the store's ``k`` best-matching lines (`paste_document`, or row A50's budgeted
        view with ``paste_budget``), headed by its card line and today's date, its notes after them, and every other
        shown entry that is a told memory or the self slot under `docs.TOLD_HEAD`. The view records it as ``read``.

        Amended 2026-10-06 (A52's dev): a document longer than its view is seeded with `docs.LONG_SEED_LINES` lines
        (amendment 7: 5 of dev's DL and RS misses were long books whose view lacked the line); on a focus reading every
        other document this recall opened is shown too, after the focused one (amendment 4), while a reading by
        reference still leaves them out (``left_out``)."""
        from .docs import LONG_SEED_LINES, WIDENED_LINE, card_line, doc_ask_text, notes_lines, today_line, when_text

        count = self._self_chat_count()
        lines = doc.units
        sims = doc.unit_keys @ self._unit_key(key) if len(lines) else np.zeros(0, np.float32)
        budget = getattr(self, "paste_budget", None)
        # A document longer than its view's budget: its size from the card (`Doc.n_tokens`, plus a newline a line, as
        # the view counts them), or counted here when the card has none.
        size = (doc.n_tokens if doc.n_tokens is not None else sum(int(count(u)) for u in lines)) + len(lines)
        seeds = max(self.k, LONG_SEED_LINES) if size > (PASTE_DOC_TOKENS if budget is None else int(budget)) else self.k
        hits = sorted(int(i) for i in np.argsort(-sims, kind="stable")[:seeds])
        shown_view, record = (paste_document_ranked(lines, [float(s) for s in sims], hits, count, int(budget))
                              if budget is not None else paste_document(lines, hits, count))
        body = shown_view.partition("\n")[2]
        rows = self._note_rows(doc) if self._note_rule is not None else []
        notes = notes_lines(rows, now.tzinfo)
        head = [card_line(doc, now.tzinfo), today_line(now)]
        # Registered: "the window widens once, and the reply says so" -- the view tells the model (the read-only audit).
        resolution = self._doc_turn.get("resolution") or {}
        widened = why == "reference" and bool(resolution.get("widened"))
        if widened:
            head.append(WIDENED_LINE.format(when=when_text(doc.made_at, now.tzinfo)))
        listed = [v for v in view["shown"] if v["as"] != SHOWN_IN_DOCUMENT]
        if len(listed) != len(said):
            raise RuntimeError(f"the paste view lists {len(listed)} shown entries and {len(said)} strings were made")
        told = [(s, v) for s, v in zip(said, listed) if v["as"] in (SHOWN_RECONSTRUCTED, SHOWN_SELF, SHOWN_TEXT)]
        others = [(s, v) for s, v in zip(said, listed) if v["as"] == SHOWN_DOCUMENT
                  and getattr(self.docs.of_paste(v["paste"]), "doc_id", None) != doc.doc_id]
        shown_others = others if why == "focus" else []
        view["read"] = {"doc": doc.doc_id, "why": why, "document": record, "seeds": len(hits),
                        "notes": [r["entry_id"] for r in rows], "told": [v["id"] for _, v in told],
                        "others": [v["id"] for _, v in shown_others],
                        "left_out": [] if why == "focus" else [v["id"] for _, v in others],
                        "index_lost": self.docs.index_lost(doc, self.memory), "widened": widened}
        self._doc_turn["reading"].append({"piece": text, "doc": doc.doc_id, "why": why})
        asked = doc_ask_text(head, body, notes, [s for s, _ in told], text, others=[s for s, _ in shown_others])
        return asked, ["\n".join([*head, body, *notes]), *(s for s, _ in shown_others), *(s for s, _ in told)]

    def _count_told(self, n: int) -> None:
        """Count ``n`` sentences told and sleep on the clock when the count crosses a multiple of
        ``sleep_every``: at ``n=1`` exactly "sleep when the count is a multiple"."""
        before = self.n_told
        self.n_told += int(n)
        if self.sleep_every and self.n_told // self.sleep_every > before // self.sleep_every:
            self.sleep()
            self.n_clocked_sleeps += 1

    def _gate_refuses(self, enc: Encoded) -> bool:
        """The write gate's decision on ``enc``, without writing: `LatentMemory.observe`'s rule 1
        (worth of the unit key below ``worth_reject``), and False with no gate."""
        worth = self.memory.worth
        if worth is None:
            return False
        key = self.memory._unit(enc.key)
        return float(np.asarray(worth.predict(key[None, :])).reshape(-1)[0]) < self.memory.config.worth_reject

    def _retire_write(self, got: WriteResult, enc: Encoded, sentence: str, *, correction: bool, fresh: int) -> None:
        """Row A14 T2, after one sentence is written at ``"retire"``: note who the entry names,
        and if the sentence is a correction, retire what it corrects (`_retire_for`).

        ``fresh`` is the memory's next id before the write, so an ``updated`` write whose id is
        below it changed an entry *in place* (the write rule's same address, key cosine at or
        above ``dup_key_sim``): the old content is already gone, and retiring the next-nearest
        entry as well would take a second one.
        """
        from .bind import mentions  # strings only

        if got.entry_id is None:  # refused: nothing was written, and nothing is corrected
            if correction:
                self.retirements.append({"entry_id": None, "retired": None, "sim": None, "why": "refused"})
            return
        if got.action == "strengthened":
            self._subjects.setdefault(got.entry_id, mentions(sentence))
        else:
            self._subjects[got.entry_id] = mentions(sentence)
        if self.retire_probe is not None and (got.action != "strengthened" or got.entry_id not in self._attr_pe):
            self._attr_pe[got.entry_id] = self.retire_probe.entry_probs(np.asarray(enc.key, np.float32))[0]
        if self.retire_scorer is not None and (got.action != "strengthened" or got.entry_id not in self._retire_keys):
            self._retire_keys[got.entry_id] = np.array(enc.key, np.float32)
        if not correction:
            return
        if got.action == "updated" and got.entry_id < fresh:
            self.retirements.append({"entry_id": got.entry_id, "retired": None, "sim": None, "why": "in_place"})
            return
        if self.retire_scorer is not None and got.action == "strengthened":
            # Row A14 T5: told again at its own address, a restatement; it corrects nothing.
            self.retirements.append({"entry_id": got.entry_id, "retired": None, "sim": None, "why": "restated"})
            return
        self.retirements.append({"entry_id": got.entry_id, **self._retire_for(enc.key, sentence, exclude=got.entry_id)})

    def _retire_for(self, key, sentence: str, *, exclude: int) -> dict:
        """Retire the entry a correction corrects: among live told entries that name the
        sentence's subject (`bind.names_subject`'s rule, on the names this process noted at their
        write), the one with the highest key cosine to ``key``, if that cosine is at least
        ``retire_floor``. Returns ``{"retired", "sim", "why"}``; ``sim`` is the nearest
        same-subject cosine whether or not it cleared the floor.

        The subject rule is `bind.names_subject` with one difference: an entry's names are its
        capitalised tokens (`bind.mentions`), where the check on a reconstruction reads all its
        words. The table keeps who an entry names and not its sentence.

        Row A14 T3 (``retire_attr_theta`` set): that candidate is retired only if the probe's
        entry-head distributions of the two keys agree, cos(pe_new, pe_old) >= theta; otherwise
        nothing is retired (``why`` ``"disagree"``) -- a veto, with no fallback to the next
        candidate, which on dev retired more name introductions at every theta. The rows then carry
        ``agree``. Both distributions are non-negative, so theta -1 is T2 and +inf retires nothing.
        """
        from .bind import has_subject, subject_of

        if self.retire_scorer is not None:
            return self._retire_scored(key, sentence, exclude=exclude)
        subject = subject_of(sentence)
        if not has_subject(subject):
            return {"retired": None, "sim": None, "why": "no_subject"}
        for entry_id, sim in self.memory.retire_candidates(key, exclude=(exclude,)):
            named = self._subjects.get(entry_id)
            if named is None or not _names_subject(named, subject):
                continue
            if sim < self.retire_floor:
                return {"retired": None, "sim": sim, "why": "below_floor"}
            if self.retire_attr_theta is not None:
                agree = self._attr_agreement(key, entry_id)
                if agree is None or agree < self.retire_attr_theta:
                    return {"retired": None, "sim": sim, "why": "disagree", "agree": agree}
                self.memory.retire(entry_id)
                return {"retired": entry_id, "sim": sim, "why": "retired", "agree": agree}
            self.memory.retire(entry_id)
            return {"retired": entry_id, "sim": sim, "why": "retired"}
        return {"retired": None, "sim": None, "why": "no_candidate"}

    def scorer_candidates(self, key, sentence: str, *, exclude: int) -> tuple[list[tuple[int, float]], dict | None]:
        """Row A14 T5: the live entries naming ``sentence``'s subject (the T2 subject rule) at key
        cosine >= the scorer's floor, nearest first, as ``(entry_id, sim)``; entries with no key or
        distribution noted are skipped (never retired: the safe direction). When the list is
        empty, the second item is the row saying why. Shared with the trainer's collector
        (`scripts/train_correct.py`), so the pairs it fits on are exactly the ones scored here."""
        from .bind import has_subject, subject_of

        subject = subject_of(sentence)
        if not has_subject(subject):
            return [], {"retired": None, "sim": None, "why": "no_subject"}
        out, nearest = [], None
        for entry_id, sim in self.memory.retire_candidates(key, exclude=(exclude,)):
            named = self._subjects.get(entry_id)
            if named is None or not _names_subject(named, subject):
                continue
            nearest = sim if nearest is None else nearest
            if sim < self.retire_scorer.floor:
                break
            if entry_id in self._retire_keys and entry_id in self._attr_pe:
                out.append((entry_id, sim))
        if out:
            return out, None
        return [], {"retired": None, "sim": nearest, "why": "below_floor" if nearest is not None and
                    nearest < self.retire_scorer.floor else "no_candidate"}

    def _retire_scored(self, key, sentence: str, *, exclude: int) -> dict:
        """Row A14 T5: score every candidate (`scorer_candidates`) with the correction scorer and
        retire the best if its score reaches the scorer's threshold (``why`` ``"low_score"``
        otherwise). The first maximum wins, which is the nearest on a tie. Rows carry ``score``."""
        cands, why = self.scorer_candidates(key, sentence, exclude=exclude)
        if why is not None:
            return why
        ids = [e for e, _ in cands]
        new_pe = self.retire_probe.entry_probs(np.asarray(key, np.float32))[0]
        scores = np.asarray(self.retire_scorer.score(np.asarray(key, np.float32), new_pe,
                                                     np.stack([self._retire_keys[e] for e in ids]),
                                                     np.stack([self._attr_pe[e] for e in ids])))
        best = int(np.argmax(scores))
        sim, score = cands[best][1], float(scores[best])
        if not score >= self.retire_scorer.threshold:
            return {"retired": None, "sim": sim, "why": "low_score", "score": score}
        self.memory.retire(ids[best])
        return {"retired": ids[best], "sim": sim, "why": "retired", "score": score}

    def _attr_agreement(self, key, entry_id: int) -> float | None:
        """Row A14 T3: cos(pe(key), pe(entry)) under the retire probe's entry head, or None for an
        entry with no distribution noted (never retired: the safe direction)."""
        old = self._attr_pe.get(entry_id)
        if old is None:
            return None
        new = self.retire_probe.entry_probs(np.asarray(key, np.float32))[0]
        return float(new @ old / (np.linalg.norm(new) * np.linalg.norm(old) + 1e-12))

    def _cue_merge_plan(self, sentences: list[str], encs: list[Encoded]) -> list[list[int]]:
        """One line's sentences as runs of indices, each ending in the sentence that is kept and
        whose key the entry is filed under; the ones before it are carried into it."""
        from .bind import mentions  # strings only

        runs, pending = [], []
        for j, sentence in enumerate(sentences):
            last = j == len(sentences) - 1
            got = mentions(sentence)
            nobody = not (got["relations"] or got["names"] or got["user"])
            if not last and (nobody or self._gate_refuses(encs[j])):
                pending.append(j)
                continue
            runs.append([*pending, j])
            pending = []
        return runs

    # ----- being asked -------------------------------------------------------------------------

    @property
    def can_hop(self) -> bool:
        """Can this ``Mind``'s reader emit the next recall's key (row A12)? A checkpoint trained
        before the query head, or with ``--hop-weight 0``, carries none. Under decision 46's
        shape T the reader asked is the text reader (`_hop_reader`)."""
        return bool(getattr(self._hop_reader, "has_query_head", False))

    @property
    def hop_runs(self) -> str:
        """When the emitted query's round actually runs here: ``"every ask"``, ``"second look
        only"`` or ``"never"``.

        Three settings decide it -- ``hops``, ``hop_when`` and ``second_look`` -- and the one
        combination that surprises is ``hop_when="second_look"`` with the second look off, where
        the hop is configured and never fires. One field says it so that nobody reading an
        artefact has to combine the three, and so that a run of that configuration reports a gain
        of zero *with the reason beside it*. It is this ``Mind``'s own settings: a per-call
        ``ask(second_look=True)`` moves it for that call.
        """
        if self.hops != LEARNED:
            return "never"
        if self.hop_when == ALWAYS:
            return "every ask"
        if self.hop_when == DURING:
            # On every look, first and second, but only where the fire rule says so and only
            # after the reader has started answering: a pre-answer round never runs here.
            return "during decoding"
        return "second look only" if self.second_look else "never"

    @property
    def hop_during(self) -> dict | None:
        """Row A31's settings as an artefact records them, or None when ``hop_when`` is not
        ``"during"`` and none of them is read."""
        if self.hop_when != DURING:
            return None
        return {"fire": hop_fire_text(self.hop_fire), "place": self.hop_place, "max": self.hop_max,
                "reads_nothing": self.hop_reads_nothing, "shuffle_query": self.hop_shuffle_query}

    def _require_query_head(self, where: str = "hops='learned'") -> None:
        if not self.can_hop:
            raise TypeError(
                f"{where} asks the reader for the next recall's key and {type(self._hop_reader).__name__} has no query "
                "head: train one with `scripts/train_reader.py --hop-weight 1.0 --hop-only` (row A12), or ask at "
                "hops=1 or hops=2. A hop that fell back to one round here would report A12's bar met by the single "
                "recall the row exists to beat")

    def recall(self, question: str, *, k: int | None = None, hops: int | str | None = None, touch: bool = True,
               slow_only: bool = False, min_sim: float | None = None) -> list[Recall]:
        """What the memory returns for a question, ordered as the reader will be given it."""
        enc = self.encoder.encode([question], as_query=True)[0]
        return self.look(enc.key, k=k, hops=hops, touch=touch, slow_only=slow_only, min_sim=min_sim,
                         question=question)[0]

    def look(self, key: np.ndarray, *, k: int | None = None, hops: int | str | None = None, touch: bool = True,
             slow_only: bool = False, min_sim: float | None = None,
             question: str | None = None, again: bool = False) -> tuple[list[Recall], dict[int, int | str | None]]:
        """One question's key to the entries the reader will read, and where each came from.

        This is the whole retrieval path and the only place ``hops`` is read, so ``ask``,
        ``recall`` and ``explain`` cannot drift apart. At ``hops=1`` it is what it always was --
        one ``LatentMemory.recall``, ordered -- down to the call.

        Every round here recalls **told entries only** and the composites are added after them,
        in their own reserved slots (``reserved``, row A11), so a conclusion the system drew can
        never take a slot from something it was told. At ``compose_slots=0``, or on a memory with
        no composites in it, that is exactly one ``LatentMemory.recall`` again.

        ``min_sim`` is the recall floor for this call: this ``Mind``'s ``recall_min_sim`` when it
        is None, and the memory's own configured floor when that is None too. Both rounds use it,
        because a floor that applied to one of them would make ``hops=2`` a different question.

        ``question`` is only read at ``hops="learned"``, where the second round's key comes out of
        the reader having read the first round *and the question*; a bare key cannot produce one,
        and the refusal is explicit rather than a silent fallback to one round.

        ``again`` says this call **is** the second look (`_look_again`), which at
        ``hop_when="second_look"`` is the only look the emitted query's round runs on. It is read
        only at ``hops="learned"``; a plain ``look`` is a first look and at that setting does one
        round, exactly as a ``hops=1`` ask would.
        """
        rounds = self.hops if hops is None else parse_hops(hops)
        if rounds == LEARNED:
            if question is None:
                raise ValueError("hops='learned' reads the reader's own state after the first recall, so it needs "
                                 "the question in words; `look` on a bare key can do one round or two")
            return self.look_many([question], [key], k=k, hops=LEARNED, touch=touch,
                                  slow_only=slow_only, min_sim=min_sim, again=again)[0][0]
        width = self.k if k is None else int(k)
        floor = self.recall_min_sim if min_sim is None else float(min_sim)
        told = self._recall_told(key, width, touch=touch, slow_only=slow_only, min_sim=floor)
        got, was = self.reserved(key, told, touch=touch, slow_only=slow_only, min_sim=floor)
        if rounds < 2:
            return self.order(got), was
        kept, via = self.expand(key, got, touch=touch, slow_only=slow_only, min_sim=floor)
        return self.order(kept), self._mark_composites(via, was)

    def _recall_told(self, key: np.ndarray, width: int, *, touch: bool, slow_only: bool,
                     min_sim: float | None) -> list[Recall]:
        """The first round's told entries: one ``LatentMemory.recall`` at ``width``, or, with
        ``attr_rerank`` on, the best ``width`` of the top ``attr_rerank_m`` by cos + lambda·(pe·pq).

        Off, this is the call it replaced, argument for argument. On, the pool is recalled without
        a touch and only the entries kept are touched, so a rescored-away candidate is not counted
        as used; each kept ``Recall.sim`` stays the cosine, because the floor, the abstain rule and
        every recorded ``recalled_sims`` read it as one. The entry side is read off the **stored
        key** (the address the probe's entry head was fitted on, a told sentence's key); the
        question side off the question's key. Ties in the score keep the recall's own order."""
        if self.attr_rerank is None:
            return self.memory.recall(key, k=width, touch=touch, slow_only=slow_only, min_sim=min_sim,
                                      inferred=False)
        pool = self.memory.recall(key, k=max(width, self.attr_rerank_m), touch=False, slow_only=slow_only,
                                  min_sim=min_sim, inferred=False)
        if not pool:
            return pool
        keys = np.stack([self.memory.key(r.entry_id) for r in pool]).astype(np.float32)
        agree = self.rerank_probe.agreement(np.asarray(key, np.float32), keys)
        score = np.array([r.sim for r in pool], np.float64) + self.attr_rerank * agree.astype(np.float64)
        keep = sorted(range(len(pool)), key=lambda i: (-score[i], i))[:width]
        kept = [pool[i] for i in keep]
        if touch:
            for r in kept:
                self.memory._find(r.entry_id)[3].recalled += 1
            if getattr(self, "_turn_trace", None) is not None:
                # Row A55: this touch passes the recall wrapper by, so the trace is handed it as the wrapper hands one.
                self._turn_trace.touch("told", kept)
        return kept

    def look_many(self, questions: list[str], keys: list[np.ndarray], *, k: int | None = None,
                  hops: int | str | None = None, touch: bool = True, slow_only: bool = False,
                  min_sim: float | None = None, again: bool = False
                  ) -> tuple[list[tuple[list[Recall], dict]], list | None, list | None]:
        """``look`` over many questions, and the only affordable shape for the learned hop.

        One reader call emits every question's query (`reader.MindReader.query_batch`); asking
        ``look`` one at a time would be one forward pass each, which is the whole cost of the
        hop. Returns the pairs ``look`` returns and, beside them, each question's emitted query
        and the similarities its own round brought back -- diagnostics that belong on the
        ``Answer`` and have nowhere else to travel. Both are None at ``hops`` 1 and 2, where no
        query is emitted at all -- **and on a look the hop does not run on**, which is every first
        look at ``hop_when="second_look"``: not an empty list, because "no query was emitted" and
        "the query found nothing" are the two things row A12 must never confuse
        (`docs/log/2026-09-19.md`).

        ``again`` says this call is the second look. The reader's query head is still required
        whenever ``hops="learned"`` is asked for, hop or no hop: a setting that quietly did one
        round on a checkpoint that cannot hop is exactly the fallback the row exists to rule out,
        and it is refused here before ``hop_when`` is read.
        """
        rounds = self.hops if hops is None else parse_hops(hops)
        if rounds == LEARNED:
            self._require_query_head()
            if self.hop_when == DURING or not (self.hop_when == ALWAYS or again):
                # ``hop_when="second_look"`` on a first look: one recall, no query emitted, and
                # no reader pass spent on one. Byte for byte a ``hops=1`` ask, which is what makes
                # A1 unchanged by construction rather than by measurement (row A12, 2026-09-19).
                # At ``"during"`` on every look: the round runs inside the decode (`_answers`).
                rounds = 1
        if rounds != LEARNED:
            return ([self.look(key, k=k, hops=rounds, touch=touch, slow_only=slow_only, min_sim=min_sim)
                     for key in keys], None, None)
        width = self.k if k is None else int(k)
        floor = self.recall_min_sim if min_sim is None else float(min_sim)
        # Ordered here and not later: this is the list the reader is shown to emit its query
        # from, and it has to be the same list, in the same order and under the same cap, as the
        # one a ``hops=1`` ask would have handed it -- the reserved slot's composite included,
        # since that is what a one-round ask reads and what the query has to be emitted from.
        firsts, reserved = [], []
        for key in keys:
            told = self._recall_told(key, width, touch=touch, slow_only=slow_only, min_sim=floor)
            got, was = self.reserved(key, told, touch=touch, slow_only=slow_only, min_sim=floor)
            firsts.append(self.order(got))
            reserved.append(was)
        # A question that recalled nothing does not reach the reader -- the rule at the top of
        # this module -- so it emits no query either: the memory holds nothing about it, and a
        # forward pass over an empty context would cost one per unanswerable question and change
        # what ``floor_empty_memory`` measures.
        live = [i for i, got in enumerate(firsts) if got]
        queries: list[np.ndarray | None] = [None] * len(keys)
        if live:
            emitted = self.hop_queries([questions[i] for i in live], [firsts[i] for i in live])
            for i, q in zip(live, emitted):
                queries[i] = q
        looked, sims = [], []
        for got, query, was in zip(firsts, queries, reserved):
            kept, via, seen = self.hop(got, query, touch=touch, slow_only=slow_only, min_sim=min_sim)
            looked.append((self.order(kept), self._mark_composites(via, was)))
            sims.append(seen)
        return looked, queries, sims

    def hop_queries(self, questions: list[str], firsts: list[list[Recall]]) -> np.ndarray:
        """``[N, d_key]``: what each question asks the memory for **next** (row A12).

        The reader reads the first round's latents and the question and writes a unit vector in
        the frozen backbone's key space -- the space the memory is filed by, so nothing is
        projected and nothing is decoded. Latents only, like every other call into the reader.

        With ``random_query_seed`` set the reader is not asked at all and every question gets a
        seeded random unit vector (``random_query``), which is A12's floor arm and is why the
        query head is still required here: the floor is the same system asking for nothing in
        particular, not a system that cannot ask.

        Under decision 46's shape T (``text_reads="own"``) the reader asked is the text reader, and
        it reads the first round's words (`_payloads`) as it reads them to answer; under shape H the
        latent reader asks, from the latents, exactly as at ``reader_form="latents"``.
        """
        self._require_query_head()
        if not questions:
            return np.zeros((0, self.memory.d_key), dtype=np.float32)
        if self.random_query_seed is not None:
            return np.asarray([self.random_query(q) for q in questions], dtype=np.float32)
        reader = self._hop_reader
        memories = (self._payloads(firsts)[0] if self._own_reads
                    else [[r.latents for r in got] for got in firsts])
        batch = getattr(reader, "query_batch", None)
        got = (batch(questions, memories) if callable(batch)
               else [reader.query(q, m) for q, m in zip(questions, memories)])
        return np.asarray(got, dtype=np.float32).reshape(len(questions), -1)

    def random_query(self, question: str, *, firing: int = 0) -> np.ndarray:
        """A seeded random unit vector in the memory's key space: **A12's floor and nothing else**.

        The row's floor column names "a random query" (`docs/plan/endgame.md`), and this is it:
        the same hop, the same ``hop_k``, the same floor and the same context cap, with the one
        thing the row is about -- what the reader asked the memory for -- replaced by nothing in
        particular. It lives here rather than in the evaluator so that the floor and the value
        are one implementation, which is the same reason `_slow_look` binds A5's control to a
        ``Mind`` (`scripts/eval_mind.py`).

        The seed is ``random_query_seed`` and the question's **own text**, not a generator drawn
        from in call order: an arm's query has to be the same vector however many other arms a run
        asks and in whatever order, or the floor is not reproducible from the artefact's seed.
        ``firing`` is the index of the firing within one decode (row A31, ``hop_max`` > 1): the
        first (0) is the vector every earlier artefact asked, and each later one is its own.
        """
        if self.random_query_seed is None:
            raise ValueError("random_query is A12's floor arm and is only defined with random_query_seed set")
        tag = f"{self.random_query_seed}|{question}" + ("" if int(firing) == 0 else f"|{int(firing)}")
        seed = int(hashlib.sha256(tag.encode()).hexdigest()[:8], 16)
        v = np.random.default_rng(seed).normal(size=self.memory.d_key).astype(np.float32)
        norm = float(np.linalg.norm(v))
        return v / norm if norm > 1e-12 else v

    def reserved(self, key: np.ndarray, told: list[Recall], *, slots: int | None = None, touch: bool = True,
                 slow_only: bool = False, min_sim: float | None = None
                 ) -> tuple[list[Recall], dict[int, int | str | None]]:
        """The told entries, then the composites in slots of their own (row A11).

        Why a reserved slot rather than one wider recall. Measured on 2026-09-19 with composites
        filed like any other entry, composition wrote about 43 of them into an episode of 20 told
        lines and 91% consolidated; they then *won* the question's ``k``, and support recall of
        the told entry fell 0.943 to 0.689 with the facts answerable from the slow store 0.894 to
        0.654 (`docs/log/mind-eval-compose.md`). The gain was real and so was the damage, and the
        damage is structural: a composite's key sits between two facts, which is nearer to a
        question about either of them than either fact alone.

        So the told entries are recalled at ``k`` first, exactly as they were before composition
        existed, and this adds the best ``slots`` composites over the same floor -- only while
        the union is under the reader's context, because ``order`` drops the *oldest* over that
        cap and a composite is dated by its newer parent. With no room, or no composites in the
        memory, or ``slots`` at 0, not even a recall is spent.
        """
        via: dict[int, int | str | None] = {r.entry_id: None for r in told}
        width = self.compose_slots if slots is None else int(slots)
        room = None if not self.max_entries else self.max_entries - len(told)
        if width < 1 or not self.memory.n_inferred or (room is not None and room <= 0):
            return list(told), via
        floor = self.recall_min_sim if min_sim is None else float(min_sim)
        out = list(told)
        for cand in self.memory.recall(key, k=width, touch=touch, slow_only=slow_only, min_sim=floor,
                                       inferred=True):
            if cand.entry_id in via or (room is not None and room <= 0):
                continue
            out.append(cand)
            via[cand.entry_id] = VIA_COMPOSITE
            if room is not None:
                room -= 1
        return out, via

    def collapse(self, recalls: list[Recall], apart: dict[int, int] | None = None
                 ) -> tuple[list[Recall], dict[int, tuple[int, float]]]:
        """One told entry per topic, and what took each of the others out (row A14).

        ``apart`` (row A42 v2, None by default) maps entry ids to the paste each belongs to, and two
        entries of one paste never collapse each other: a paste's lines are one document, two rows of
        one table are not an old value and its update, and a recalled pasted line is shown. An entry
        told or pasted later still collapses one of a paste, as recency says it should.

        Measured on the containment re-score of the first bridge run, the bridge named the stale
        value and not the latest on **0.315** of changed-fact questions against the latent
        reader's 0.183 (`docs/log/mind-eval-bridge-rescored.md`,
        ``A2_stale_answer_rate_contains``): given the old entry and the new one oldest-first and
        told in as many words that the later one is current, a 1.5B instruct model still answers
        from the older sentence a third of the time. Recency is not the bridge's job and it is
        already the memory's -- at sleep a consolidating entry supersedes the nearest slow entry
        within ``topic_sim`` (`memory.LatentMemory._consolidate`) -- and the stale answers come
        from the window in which the old value is consolidated and the new one is still in the
        fast buffer, so a question about it recalls both. This is that rule at read time, over
        the same stored keys (``memory.key``) and the same threshold: an entry with a **newer**
        recalled told entry inside ``topic_sim`` of its own address is dropped from what the
        bridge is shown. It drops nothing from the memory and nothing from ``Answer.recalled``.

        The comparison is against every newer told entry, kept or dropped, and not only against
        the survivors: "the older of two entries on one topic is stale" is the rule the memory
        supersedes by, and an entry that is stale beside a dropped entry is stale.

        **Told entries only, on both sides.** A composite is read in a slot no told entry
        competes for (``reserved``, row A11) and its own key sits between its two parents', so it
        is inside ``topic_sim`` of one of them more often than not; letting it collapse a parent
        would have a conclusion delete the evidence it names, which is the case
        `_consolidate` already refuses for the same reason.

        Returns the survivors -- in the order they came in, which ``order`` has already made
        oldest-first -- and a map from each dropped id to the newest entry inside ``topic_sim``
        of it and their cosine, which is what ``explain`` says out loud.

        Cost: one ``memory.key`` lookup per told entry (a scan of the metadata, like ``entry``)
        and at most ``k**2 / 2`` dot products, against a recall the reader's context already
        caps at single figures.
        """
        told = [r for r in recalls if not r.inferred]
        if len(told) < 2:
            return list(recalls), {}
        floor = self.memory.config.topic_sim
        keys = {r.entry_id: self.memory.key(r.entry_id) for r in told}
        # Newest first, with ``order``'s own tie-break, so "the older of the two" is decided the
        # same way the reader's own clock is.
        newest = sorted(told, key=lambda r: (r.t_last, r.entry_id), reverse=True)
        dropped: dict[int, tuple[int, float]] = {}
        for i, older in enumerate(newest):
            mine = keys[older.entry_id]
            if mine is None:      # forgotten between the recall and here: there is no address
                continue
            for newer in newest[:i]:
                theirs = keys[newer.entry_id]
                if theirs is None:
                    continue
                if apart and apart.get(older.entry_id) is not None and \
                        apart.get(older.entry_id) == apart.get(newer.entry_id):
                    continue
                sim = float(mine @ theirs)
                if sim >= floor:
                    dropped[older.entry_id] = (newer.entry_id, sim)
                    break
        return [r for r in recalls if r.entry_id not in dropped], dropped

    def _mark_composites(self, via: dict[int, int | str | None],
                         was: dict[int, int | str | None]) -> dict[int, int | str | None]:
        """Carry the reserved slot's mark through a second round, which rebuilds ``via`` from its
        own first list and would otherwise report a composite as a plain first-round hit. An
        entry a bridge or the emitted query pulled in keeps *that* provenance: it says which
        round found the entry, and ``Recall.inferred`` already says what the entry is."""
        for entry_id, came in was.items():
            if came == VIA_COMPOSITE and entry_id in via and via[entry_id] is None:
                via[entry_id] = VIA_COMPOSITE
        return via

    def hop(self, first: list[Recall], query: np.ndarray | None, *, hop_k: int | None = None, touch: bool = True,
            slow_only: bool = False, min_sim: float | None = None
            ) -> tuple[list[Recall], dict[int, int | str | None], dict[int, float]]:
        """The second round on the reader's own emitted query, and the cap that makes it A12.

        A8's negative result is the whole design here: widening recall found the answering fact
        more often (0.447 -> 0.600) and cost every row, because the reader was handed 7.3 entries
        where it was trained on 3.8 (`docs/log/2026-09-19.md`). So **nothing from the first round
        is dropped** -- it is what a ``hops=1`` ask would have read, and the row is a difference
        against exactly that -- and the query's own entries are added, most similar to the query
        first, only while there is room under the reader's training size. The context is never
        bigger than it was; what changes is what is in it.

        Returns the union, ``via`` (``"query"`` for what the hop added), and the similarity of
        **every** entry the query found, the ones with no room included: that is the difference
        between a query that asked for the wrong thing and a query that asked for the right thing
        too late.

        Like every other round it recalls **told entries only** (row A11): the reserved slot
        (``reserved``) is the single door composites come in by, and it appends rather than
        competing. A composite's key sits between its two parents', which is nearer an emitted
        query aimed at either of them than either parent is, so a hop that read the whole memory
        would be a second door -- and this round's room is what the reserved slot's composite has
        already been counted against.
        """
        width = self.hop_k if hop_k is None else int(hop_k)
        floor = ((self.hop_min_sim if self.hop_min_sim is not None else self.recall_min_sim)
                 if min_sim is None else float(min_sim))
        keep = list(first)
        via: dict[int, int | str | None] = {r.entry_id: None for r in first}
        sims: dict[int, float] = {}
        if query is None or width < 1:
            return keep, via, sims
        here = {r.entry_id for r in first}
        room = None if not self.max_entries else self.max_entries - len(keep)
        for cand in self.memory.recall(np.asarray(query, dtype=np.float32), k=width, touch=touch,
                                       slow_only=slow_only, min_sim=floor, inferred=False):
            sims[cand.entry_id] = float(cand.sim)
            if cand.entry_id in here or (room is not None and room <= 0):
                continue
            keep.append(cand)
            via[cand.entry_id] = VIA_QUERY
            here.add(cand.entry_id)
            if room is not None:
                room -= 1
        return keep, via, sims

    def expand(self, key: np.ndarray, first: list[Recall], *, expand_k: int | None = None,
               expand_decay: float | None = None, touch: bool = True,
               slow_only: bool = False, min_sim: float | None = None) -> tuple[list[Recall], dict[int, int | None]]:
        """The second round: spreading activation in key space, and nothing else.

        Each entry the question found recalls again **from its own stored key**, which is the
        frozen backbone's pooled vector for the sentence it was written from -- so the entry for
        "My sister is called Anna." is near "Anna lives in Lisbon." through the shared name, and
        that is the edge the question's own key does not have. The two rounds are unioned by
        entry id, so an entry found twice is one entry.

        Every candidate is scored, and the score decides what survives the reader's limit:

        * an entry the question found is worth its cosine to the question;
        * an entry pulled in by another is worth the better of its own cosine to the question and
          its cosine to the entry that pulled it, times ``expand_decay`` -- one step of distance
          costs a fixed discount, and an entry that the question nearly found itself is not
          punished for also being reachable through a bridge.

        The cap is by *score* and not by age, which is the one place this departs from ``order``:
        dropping the oldest would drop the bridge fact, which is the entry the round exists to
        reach. What the reader is then handed is still ordered oldest-first by ``order``.

        ``expand_k`` is how many entries **other than the puller itself** may come back, so the
        underlying recall is made one wider and the puller's own row dropped; a first-round entry
        is never re-scored by the second round. Cost: one ``LatentMemory.key`` lookup per
        first-round entry and per new candidate, each a scan of the stored metadata.

        It spreads to **told entries only**. This is the one round whose cap is by score rather
        than by age, so a composite reached through a bridge could outscore a told entry and take
        its place in the reader's context -- and a composite may never displace something the
        system was told (row A11). The reserved slot (``reserved``) is the single door composites
        come in by, and it appends rather than competing.

        ``touch`` reaches both rounds, so an entry the second round walked past counts as used
        even when the cap then drops it -- which is what the first round already does to
        everything ``order`` truncates -- and the entry that spread counts twice for one
        question. Consolidation reads ``recalled >= 1`` (`memory.LatentMemory._route`), so the
        repeat changes nothing; what it does change, deliberately, is that a fact reached through
        a bridge has now been retrieved and can consolidate on that route.
        """
        width = self.expand_k if expand_k is None else int(expand_k)
        decay = self.expand_decay if expand_decay is None else float(expand_decay)
        floor = self.recall_min_sim if min_sim is None else float(min_sim)
        first_ids = {r.entry_id for r in first}
        keep: dict[int, Recall] = {r.entry_id: r for r in first}
        score: dict[int, float] = {r.entry_id: r.sim for r in first}
        via: dict[int, int | None] = {r.entry_id: None for r in first}
        if width >= 1 and first:
            q = np.asarray(key, dtype=np.float32).reshape(-1)
            norm = float(np.linalg.norm(q))
            q = q / norm if math.isfinite(norm) and norm > 1e-12 else q
            addresses: dict[int, np.ndarray | None] = {}
            for r in first:
                mine = addresses.setdefault(r.entry_id, self.memory.key(r.entry_id))
                if mine is None:   # forgotten between the two rounds; there is no key to spread from
                    continue
                for cand in self.memory.recall(mine, k=width + 1, touch=touch, slow_only=slow_only, min_sim=floor,
                                               inferred=False):
                    if cand.entry_id in first_ids or cand.entry_id == r.entry_id:
                        continue
                    theirs = addresses.setdefault(cand.entry_id, self.memory.key(cand.entry_id))
                    to_question = 0.0 if theirs is None else float(q @ theirs)
                    s = max(to_question, cand.sim * decay)
                    if s > score.get(cand.entry_id, -math.inf):
                        score[cand.entry_id], via[cand.entry_id], keep[cand.entry_id] = s, r.entry_id, cand
        # Highest score first, ties by entry id, so what survives the cap does not depend on the
        # order two stores happened to be walked in.
        out = sorted(keep.values(), key=lambda r: (-score[r.entry_id], r.entry_id))
        if self.max_entries:
            out = out[: self.max_entries]
        return out, {r.entry_id: via[r.entry_id] for r in out}

    def order(self, recalls: list[Recall]) -> list[Recall]:
        """Oldest first, and no more of them than the reader can read.

        The tie-break is the entry id, so two entries last seen in the same tick are ordered by
        when they were first written and the answer does not depend on store layout.
        """
        out = sorted(recalls, key=lambda r: (r.t_last, r.entry_id))
        out = out[-self.max_entries:] if self.max_entries else out
        # Row A14 R4's control (``entry_order="reversed"``): the same entries, newest first, so a
        # reader that learned order and not wording must pick the old version. After the cap, so
        # the set is the one the normal order reads; applying it twice is the identity.
        return reverse_entries(out) if self.entry_order == ENTRY_ORDER_REVERSED else out

    def ask(self, question: str, *, k: int | None = None, hops: int | str | None = None,
            touch: bool = True, max_new_tokens: int | None = None, min_sim: float | None = None,
            abstain_threshold: float | None = None, second_look: bool | None = None,
            answerer: str | None = None, history: list | None = None) -> Answer:
        return self.ask_many([question], k=k, hops=hops, touch=touch, max_new_tokens=max_new_tokens,
                             min_sim=min_sim, abstain_threshold=abstain_threshold, second_look=second_look,
                             answerer=answerer, history=history)[0]

    def ask_many(self, questions: list[str], *, k: int | None = None, hops: int | str | None = None,
                 touch: bool = True, max_new_tokens: int | None = None, min_sim: float | None = None,
                 abstain_threshold: float | None = None, second_look: bool | None = None,
                 answerer: str | None = None, history: list | None = None) -> list[Answer]:
        """Answer several questions, batching the ones that recalled anything through the reader.

        A question that recalled nothing never reaches the reader: there is nothing for it to
        read, and what it would produce is its own weights talking.

        ``touch=False`` asks without counting the recall as retrieval use, which is what a
        baseline arm of an evaluation needs: the recall route is a way into the slow store, so an
        instrument that touches is an instrument that moves what it measures.

        Every knob here is None by default and then means "this ``Mind``'s own setting", which is
        how ``k`` and ``hops`` already behaved. ``abstain_threshold=0.0`` is the way to ask for
        plain greedy decoding from a ``Mind`` that was built with a threshold.

        ``answerer`` follows the same rule and is row A14's: retrieval is identical either way --
        the same keys, ``k``, floors, hops and reserved slots, in the same code above this line --
        and what changes is only who turns the recall into words. Being an argument and not only
        a constructor setting is what lets one loaded system produce A14's two arms over one
        memory, which is the comparison the row asks for. ``history`` is ``(user, assistant)``
        pairs that **only the bridge reads**; the reader was trained on a question and latents and
        has nowhere to put a conversation.

        At ``hops="learned"`` this is also where ``hop_when`` is spent. The first ``look_many``
        below is a first look and hops only at ``hop_when="always"``; at the default the round
        keyed by the reader's own query happens inside ``_look_again``, on the refusals alone, so
        ``second_look=False`` here is also "no hop at all" (``hop_runs``).
        """
        t0 = time.perf_counter()
        questions = [str(q) for q in questions]
        if not questions:
            return []
        simple = getattr(self, "simple", None)
        if simple is not None:
            # Decision 63 (2026-10-25): with chat.py's --memory-mode simple the ask route is A55-simple's R3
            # (`simple.SimpleAnswerer`: every exchange kept word for word, a dense + BM25 hybrid search, the base model
            # with thinking, and the decline line). On A55's sealed set R3 met bar E (E1 0.782, E2 0.80), where the
            # reader and checks below never have. Nothing below runs: no latent recall, no reader, no checks.
            out = [Answer(text=simple.answer(q, now=self._now())[0], question=q, answerer=MEMORY_SIMPLE, route=ASK)
                   for q in questions]
            for answer in out:
                answer.seconds = (time.perf_counter() - t0) / len(questions)
            return out
        who = self._answerer(answerer)
        keys = [e.key for e in self.encoder.encode(questions, as_query=True)]
        rounds = self.hops if hops is None else parse_hops(hops)
        kw = dict(k=k, touch=touch, max_new_tokens=max_new_tokens, min_sim=min_sim,
                  abstain_threshold=abstain_threshold, answerer=who, history=history)
        # Row A33: the questions about what it said go to the self store; every other question
        # is asked exactly as before, keyed by the same vectors. Off, ``mine`` is always empty.
        mine = ([i for i, fires in enumerate(self._self_routes(questions, keys)) if fires]
                if self.said is not None and self.self_recall == SELF_RECALL_RULE else [])
        if not mine:
            out = self._ask_keyed(questions, keys, rounds, second_look=second_look, **kw)
        else:
            out: list = [None] * len(questions)
            rest = [i for i in range(len(questions)) if i not in set(mine)]
            if rest:
                for i, answer in zip(rest, self._ask_keyed([questions[i] for i in rest], [keys[i] for i in rest],
                                                           rounds, second_look=second_look, **kw)):
                    out[i] = answer
            for i, answer in zip(mine, self._ask_self([questions[i] for i in mine], [keys[i] for i in mine], **kw)):
                out[i] = answer
        seconds = (time.perf_counter() - t0) / len(questions)
        for answer in out:
            answer.seconds = seconds
        return out

    def _ask_keyed(self, questions: list[str], keys: list[np.ndarray], rounds: int | str, *, k: int | None,
                   touch: bool, max_new_tokens: int | None, min_sim: float | None,
                   abstain_threshold: float | None, answerer: str, history: list | None,
                   second_look: bool | None) -> list[Answer]:
        """The told route of `ask_many` from the keys on: look, answer, look again. This is the
        body `ask_many` always had, moved here so row A33 can send some questions elsewhere
        without encoding any of them twice."""
        looked, queries, sims = self.look_many(questions, keys, k=k, hops=rounds, touch=touch, min_sim=min_sim)
        if self.said is not None and self.self_recall == SELF_RECALL_ALWAYS:
            looked = self._with_self_slot(looked, keys, touch=touch, min_sim=min_sim)
        self.n_asked += len(questions)
        out = self._answers(questions, looked, rounds, max_new_tokens=max_new_tokens,
                            abstain_threshold=abstain_threshold, queries=queries, sims=sims,
                            answerer=answerer, history=history, touch=touch, min_sim=min_sim)
        twice = self.second_look if second_look is None else bool(second_look)
        if twice:
            self._look_again(questions, keys, out, rounds, k=k, touch=touch, max_new_tokens=max_new_tokens,
                             abstain_threshold=abstain_threshold, answerer=answerer, history=history)
        return out

    def _about_self(self, text: str) -> bool:
        """The rule ``self_route`` names: `about_self` (v1) or `about_self_v2` (row A33 v2); at "v3"
        the learned head on the question's key (`_self_route_fires`), at "v4" the head on the language
        model's own state (`_self_route_v4_fires`)."""
        if self.self_route == SELF_ROUTE_V4:
            return self._self_route_v4_fires([text])[0]
        if self.self_route == SELF_ROUTE_V3:
            return self._self_route_fires([text])[0]
        return about_self_v2(text) if self.self_route == SELF_ROUTE_V2 else about_self(text)

    def _self_routes(self, texts: list[str], keys: list[np.ndarray] | None = None) -> list[bool]:
        """Which of ``texts`` the self route takes, whichever route is set: at "v4" all of them scored
        together (`_self_route_v4_fires`), at every other route `_self_route_fires`, as it always was."""
        if self.self_route == SELF_ROUTE_V4:
            return self._self_route_v4_fires(texts)
        return self._self_route_fires(texts, keys)

    def _self_route_v4_fires(self, texts: list[str]) -> list[bool]:
        """Row A33 routing v4: a question goes to the self store when the head's score on its state is at
        least the head's cut (``meta["cut"]``). The state is one batched forward of the reader's own
        language model, adapters off, per `SELF_ROUTE_V4_BATCH` questions (`self_route_v4_features`); the
        questions, forwards and seconds it took are added to ``self_route_cost``, the price the row
        reports."""
        texts = [str(t) for t in texts]
        if not texts:
            return []
        t0 = time.perf_counter()
        head = self.self_route_head
        scores = head.predict(self_route_v4_features(self.reader.model, texts, head))
        cost = self.self_route_cost
        cost["questions"] += len(texts)
        cost["forwards"] += -(-len(texts) // SELF_ROUTE_V4_BATCH)
        cost["seconds"] += time.perf_counter() - t0
        cut = float(head.meta["cut"])
        return [bool(s >= cut) for s in scores]

    def _self_route_fires(self, texts: list[str], keys: list[np.ndarray] | None = None) -> list[bool]:
        """Which of ``texts`` the self route takes. v1 and v2 are rules on the words, read one text at
        a time as they always were. v3 (row A33 routing v3) scores each question's key with the
        learned head (`self_route_fires`): ``keys`` when the caller has them -- `ask_many` computed
        them for recall -- or else this encoder's query keys, computed as `ask_many` computes them."""
        if self.self_route != SELF_ROUTE_V3:
            return [self._about_self(t) for t in texts]
        if keys is None:
            keys = [e.key for e in self.encoder.encode([str(t) for t in texts], as_query=True)]
        return self_route_fires(self.self_route_head, keys)

    def _ask_self(self, questions: list[str], keys: list[np.ndarray], *, k: int | None, touch: bool,
                  max_new_tokens: int | None, min_sim: float | None, abstain_threshold: float | None,
                  answerer: str, history: list | None) -> list[Answer]:
        """Row A33: questions about what it said, answered from the self store (`_self_look`).

        One round and no second look: the hop and the wider second look are rules about the told
        store, and running either here would put told entries where the question asked about a
        reply. Every other step of the answer -- the reader or the bridge, the gate, the corrector,
        the phrasing -- is `_answers`, unchanged. With ``self_verbatim`` (row A33 v2) the answer is
        read from the entries' text instead (`_ask_self_verbatim`).
        """
        if self.self_verbatim:
            return self._ask_self_verbatim(questions, keys, k=k, touch=touch, min_sim=min_sim, history=history)
        looked = [self._self_look(key, k=k, touch=touch, min_sim=min_sim) for key in keys]
        self.n_asked += len(questions)
        out = self._answers(questions, looked, 1, max_new_tokens=max_new_tokens,
                            abstain_threshold=abstain_threshold, answerer=answerer, history=history,
                            touch=touch, min_sim=min_sim)
        for answer in out:
            answer.about_self = True
        return out

    def _self_look(self, key: np.ndarray, *, k: int | None, touch: bool,
                   min_sim: float | None) -> tuple[list[Recall], dict]:
        """The self store at ``k`` plus one reserved told slot, and where each came from.

        The told slot goes first and the self entries after it, oldest first by the self store's
        own clock: the two stores keep two clocks and a ``t_last`` from one says nothing against
        the other, and the reader takes the last entries as the newest -- which, for a question
        about what it said, the replies are. Over the reader's context the oldest go, so the told
        slot is the first to be dropped.
        """
        width = self.k if k is None else int(k)
        floor = self.recall_min_sim if min_sim is None else float(min_sim)
        told = self._recall_told(key, 1, touch=touch, slow_only=False, min_sim=floor)
        mine = self.said.recall(key, k=width, touch=touch, min_sim=floor)
        order = lambda r: (r.t_last, r.entry_id)  # noqa: E731
        got = sorted(told, key=order) + sorted(mine, key=order)
        if self.max_entries:
            got = got[-self.max_entries:]
        if self.entry_order == ENTRY_ORDER_REVERSED:
            got = reverse_entries(got)
        ids = {r.entry_id for r in mine}
        return got, {r.entry_id: (VIA_SELF if r.entry_id in ids else None) for r in got}

    def _ask_self_verbatim(self, questions: list[str], keys: list[np.ndarray], *, k: int | None, touch: bool,
                           min_sim: float | None, history: list | None) -> list[Answer]:
        """Row A33 v2, part 1 (and part 2 with ``self_bind``): the self route read from words.

        Recall is `_self_look`'s, by the key: the self store at ``k`` above the same floor, oldest
        first by its own clock. What changes is who reads it. The recalled entries' own text --
        ``"You said: {line} I answered: {reply}"``, kept beside the latents -- goes to the bridge's
        `TextBridge.answer_many`, the answerer of `scripts/eval_self.py`'s ``ceiling_text`` arm,
        which read code at 0.95 where the latents gave 0.61: the assistant rereads what it wrote
        rather than recalling it character by character. There is no told slot, because a told
        entry has no text to read and the self entry of an echo holds the words it echoed; nor a
        reader gate or corrector, as the ceiling has none. An entry with no text (written before
        the flag) is recalled and not read.

        With ``self_bind`` only the entries `self_bind_audit` binds are read, and a question none
        binds is the refusal, with no model call. ``recalled`` is always the whole recall, so a
        support recalled and then refused by the check is still counted as recalled.
        """
        width = self.k if k is None else int(k)
        floor = self.recall_min_sim if min_sim is None else float(min_sim)
        rows: list[tuple[list[Recall], list[Recall], dict | None]] = []
        for question, key in zip(questions, keys):
            mine = sorted(self.said.recall(key, k=width, touch=touch, min_sim=floor),
                          key=lambda r: (r.t_last, r.entry_id))
            readable = [r for r in mine if r.debug_text]
            audit = None
            if self.self_bind:
                audit = {**self_bind_audit(question, [r.debug_text for r in readable], self.self_bind_theta),
                         "ids": [r.entry_id for r in readable]}
                readable = [r for r, ok in zip(readable, audit["bound"]) if ok]
            rows.append((mine, readable, audit))
        asked = [i for i, (_, readable, _) in enumerate(rows) if readable]
        got = dict(zip(asked, self.bridge.answer_many(
            [questions[i] for i in asked], [[r.debug_text for r in rows[i][1]] for i in asked],
            [history or () for _ in asked]))) if asked else {}
        self.n_asked += len(questions)
        out = []
        for i, (question, (mine, readable, audit)) in enumerate(zip(questions, rows)):
            via = {r.entry_id: VIA_SELF for r in mine}
            a = got.get(i)
            if a is None:
                out.append(Answer(text=self.abstain_text, recalled=mine, abstained=True, question=question, hops=1,
                                  via=via, reconstructed=[], answerer=BRIDGE, about_self=True, self_bind=audit))
            else:
                out.append(Answer(text=a.text, recalled=mine, abstained=a.abstained, question=question, hops=1,
                                  via=via, reconstructed=[r.debug_text for r in readable], answerer=BRIDGE,
                                  bridge_raw=a.raw_text, bridge_grounding=a.grounding_score,
                                  bridge_replaced=a.replaced, about_self=True, self_bind=audit))
        return out

    def _with_self_slot(self, looked: list[tuple[list[Recall], dict]], keys: list[np.ndarray], *,
                        touch: bool, min_sim: float | None) -> list[tuple[list[Recall], dict]]:
        """One self entry added after each recall, newest, while the reader has room for it.

        `converse`'s self slot, and on the ask route row A33's mutant M3 (``self_recall="always"``,
        first looks only): a self slot on every ask is what lets a stale echo of an old value
        reach a question about the told fact, and A2's stale rate must rise under it."""
        floor = self.recall_min_sim if min_sim is None else float(min_sim)
        out = []
        for (got, via), key in zip(looked, keys):
            if not self.max_entries or len(got) < self.max_entries:
                extra = self.said.recall(key, k=1, touch=touch, min_sim=floor)
                if extra:
                    got, via = list(got) + extra, {**via, extra[0].entry_id: VIA_SELF}
            out.append((got, via))
        return out

    def _chat_words(self, shown: list[Recall], mine: dict) -> tuple[list[Recall], list[str]]:
        """Row A33 v5: what `converse` shows at ``self_chat="verbatim"``, entry by entry in ``shown``'s
        order, and the entries it is shown for. A told entry is the reader's reconstruction, all of them
        in one batch as before; a self entry (an id in ``mine``, the self slot's) is its kept text,
        capped and marked (`self_chat_text`) and never reconstructed. A self entry with no text (saved
        before ``self_verbatim``) has nothing to show and is left out, as `_ask_self_verbatim` leaves it."""
        told = iter(self._reconstruct([r.latents for r in shown if r.entry_id not in mine]))
        count = self._self_chat_count()
        kept, said = [], []
        for r in shown:
            if r.entry_id not in mine:
                kept.append(r)
                said.append(next(told))
            elif r.debug_text:
                kept.append(r)
                said.append(self_chat_text(r.debug_text, count))
        return kept, said

    def _simple_notes(self, text: str, shown: list[Recall], said: list[str], mine: dict,
                      view: dict | None) -> list[str]:
        """P5: a chat call's strings, ``said`` (one for each of ``shown``, then any listing after them), with its told
        reconstructions replaced by the exchange store's own words (`simple.SimpleAnswerer.notes`: R3's hybrid picks
        for ``text``, oldest first), ahead of everything else shown. Only a reconstruction of an entry whose words the
        store holds is replaced: one told with the archive on (decision 38), which `chat.seeded_store` and every
        exchange since put in the store. An entry told before the archive, a self entry, a pasted line or document, and
        a call that shows no such reconstruction (or finds nothing in the store) are as they were, so whether a chat
        turn shows a memory at all is still the latent recall's decision."""
        simple = getattr(self, "simple", None)
        if simple is None or not shown:
            return said
        marks = ([v["as"] for v in view["shown"] if v["as"] != SHOWN_IN_DOCUMENT] if view is not None
                 else [SHOWN_SELF if r.entry_id in mine else SHOWN_RECONSTRUCTED for r in shown])
        told = [r.entry_id for r, m in zip(shown, marks) if m == SHOWN_RECONSTRUCTED and r.entry_id < SELF_ID_BASE]
        words = self.memory.words(told) if told else {}
        gone = {i for i in told if words.get(i) is not None}
        notes = simple.notes(text) if gone else []
        if not notes:
            return said
        return [*notes, *(s for r, s in zip(shown, said) if r.entry_id not in gone), *said[len(shown):]]

    def _self_chat_count(self) -> Callable[[str], int]:
        """What the self slot's cap counts in (row A33 v5): the bridge's tokens, as its history budget
        counts them (`TextBridge.count_history`: the loaded tokenizer, else the ``count_tokens`` it was
        built with), and whitespace words for a bridge with neither, which only a test's stub is."""
        bridge = self.bridge
        if getattr(bridge, "_tokenizer", None) is not None or getattr(bridge, "count_tokens", None) is not None:
            return bridge.count_history
        return lambda text: len(str(text).split())

    # ----- row A42 v2: a paste shown as it was written -------------------------------------------------

    def pasted(self, ids) -> dict[int, dict]:
        """``{entry_id: {"paste": its paste's id, "text": its kept words or None}}`` for each of ``ids``
        that is a live entry of a paste (`tell_paste`); a told, inferred or self entry is left out."""
        told = [int(i) for i in ids if int(i) < SELF_ID_BASE]
        return {i: {"paste": paste_of(source), "text": text}
                for i, (source, text) in self.memory.provenance(told).items() if paste_of(source) is not None}

    def _paste_hit(self, question: str) -> bool:
        """Does ``question``'s recall hit a pasted entry (row A42 v2's chat-route rule)? The recall a
        chat turn would make of it (`look_many` at this ``Mind``'s ``k``, floors and rounds), with no
        touch, so asking whether to reroute is not a use. On a memory that holds no paste it is never
        made: not a recall, not an encode."""
        if not self.memory.has_source(PASTE_SOURCE):
            return False
        key = self.encoder.encode([question], as_query=True)[0].key
        looked, _, _ = self.look_many([question], [key], touch=False)
        return bool(self.pasted([r.entry_id for r in looked[0][0]]))

    def _recall_probe_hit(self, question: str) -> bool:
        """Row A62 (v1.3): does ``question``'s recall find anything the memory holds above the ask route's floor?

        The recall a chat turn would make of it (`look_many` at this ``Mind``'s ``k``, floors and rounds), with no
        touch, so asking whether to promote a chat-routed question to the ask route is not a use. On an empty memory
        it is never made -- not a recall, not an encode -- so an A1-A3 world question asked of a store with nothing
        told never fires, which is why the move cannot regress A1-A3. With ``whole_turn_probe_floor`` set (the dev
        knob) the top recall must also reach that cosine; unset, any recall the ask floor already returned counts.

        Under v1.4 with the simple route attached (decision 63) the memory asked is the one that route answers from,
        the exchange store: the closest exchange's cosine at ``whole_turn_probe_floor``, else `SIMPLE_PROBE_FLOOR`."""
        simple = getattr(self, "simple", None)
        if simple is not None and self.whole_turn_rule == WHOLE_TURN_V14:
            floor = getattr(self, "whole_turn_probe_floor", None)
            return simple.probe(question) >= (SIMPLE_PROBE_FLOOR if floor is None else floor)
        if not (len(self.memory.fast) or len(self.memory.slow)):
            return False
        key = self.encoder.encode([question], as_query=True)[0].key
        looked, _, _ = self.look_many([question], [key], touch=False)
        hits = looked[0][0]
        if not hits:
            return False
        floor = getattr(self, "whole_turn_probe_floor", None)
        return floor is None or max(getattr(r, "sim", 0.0) for r in hits) >= floor

    def _paste_sims(self, source: str, key) -> dict[int, float]:
        """Row A50's budgeted view: ``key``'s cosine to every live entry written with ``source``, by id, as
        `LatentMemory.recall` computes one (unit keys, one matrix-vector product a store)."""
        q = self.memory._unit(key)
        out: dict[int, float] = {}
        for store in (self.memory.fast, self.memory.slow):
            mine = store.of_source(source) if len(store) else None
            if mine is not None and mine.any():
                out.update((m.entry_id, float(s)) for m, s, ok in zip(store.meta, store.sims(q), mine) if ok)
        return out

    def _paste_words(self, shown: list[Recall], mine: dict, key=None, hide=()) -> tuple[list[Recall], list[str], dict]:
        """What `converse` shows with ``paste_mode`` on (row A42 v2), entry by entry in ``shown``'s order,
        the entries it is shown for, and the record that becomes ``Answer.paste``.

        A pasted entry with kept words is shown as them, marked (`paste_text`), at ``"verbatim"``; at
        ``"document"`` the first recalled entry of a paste is shown as that paste's lines in order within
        the budget (`paste_document`, the recalled lines kept first) and the paste's other recalled
        entries are inside it. Every other entry is what it would be with the setting off: a told one the
        reader's reconstruction, all of them in one batch, and a self entry its kept words at
        ``self_chat="verbatim"`` (`_chat_words`' rule) or a reconstruction. So on a recall with no pasted
        entry the strings are the off path's, byte for byte.

        With ``paste_budget`` set (row A50's budgeted view) and the question's ``key`` given, a document is
        `paste_document_ranked` instead: its lines most similar to ``key`` (`_paste_sims`) within
        ``paste_budget`` tokens, shared equally between the pastes this call opens. None is the view above.

        Row A52, with a card in the store: each document is headed by its card line and today's date (`_headed`), a
        shown note of a document opens that document's view or is inside it (slice 3, `_noted`), and the notes in a
        view leave out ``hide`` (the turn's own, A43's ``exclude``). Without a card, every line here is A42's."""
        pasted = self.pasted([r.entry_id for r in shown if r.entry_id not in mine])
        self_words = getattr(self, "self_chat", SELF_CHAT_RECONSTRUCT) == SELF_CHAT_VERBATIM
        as_text = ({i for i, p in pasted.items() if p["text"] is not None}
                   if self.paste_mode != PASTE_LATENT else set())
        count = self._self_chat_count()
        # Row A52: with a card in the store, each document view is headed by its card (slice 1) and a note is shown
        # inside its document's view (slice 3, ``noted``: its document's first paste). None and {} everywhere else.
        cards = self._cards() if self.paste_mode == PASTE_DOCUMENT else None
        noted = self._noted(shown, mine) if cards is not None and self._note_rule is not None else {}
        now = self._now() if cards is not None else None
        docs: dict[int, tuple[str, dict]] = {}
        if self.paste_mode == PASTE_DOCUMENT:
            opened = list(dict.fromkeys(pasted[r.entry_id]["paste"] if r.entry_id in as_text else noted[r.entry_id]
                                        for r in shown if r.entry_id in as_text or r.entry_id in noted))
            budget = getattr(self, "paste_budget", None)
            for paste in opened:
                lines = [(i, t) for i, t in self.memory.entries_from(paste_source(paste)) if t is not None]
                hits = [k for k, (i, _) in enumerate(lines) if i in as_text]
                if budget is not None and key is not None:
                    sims = self._paste_sims(paste_source(paste), key)
                    docs[paste] = paste_document_ranked([t for _, t in lines], [sims[i] for i, _ in lines], hits,
                                                        count, int(budget) // len(opened))
                else:
                    docs[paste] = paste_document([t for _, t in lines], hits, count)
                if cards is not None:
                    docs[paste] = self._headed(docs[paste], cards.of_paste(paste), now, hide)

        def read(r: Recall) -> bool:
            return r.entry_id not in as_text and r.entry_id not in noted and not (r.entry_id in mine and self_words)

        told = iter(self._reconstruct([r.latents for r in shown if read(r)]))
        kept, said, view, opened = [], [], [], set()
        for r in shown:
            i = r.entry_id
            paste = (pasted.get(i) or {}).get("paste")
            if i in mine and self_words:
                if r.debug_text:
                    kept.append(r)
                    said.append(self_chat_text(r.debug_text, count))
                    view.append({"id": i, "paste": None, "as": SHOWN_SELF})
                continue
            if (i in as_text or i in noted) and self.paste_mode == PASTE_DOCUMENT:
                # Row A52 slice 3: a note is shown in its document's view, and marked as a note in the record.
                note = {"note": True} if i in noted else {}
                paste = noted[i] if i in noted else paste
                if paste in opened:
                    view.append({"id": i, "paste": paste, "as": SHOWN_IN_DOCUMENT, **note})
                    continue
                opened.add(paste)
                kept.append(r)
                said.append(docs[paste][0])
                view.append({"id": i, "paste": paste, "as": SHOWN_DOCUMENT, **note})
                continue
            kept.append(r)
            if i in as_text:
                said.append(paste_text(pasted[i]["text"], count))
                view.append({"id": i, "paste": paste, "as": SHOWN_TEXT})
            else:
                said.append(next(told))
                view.append({"id": i, "paste": paste, "as": SHOWN_RECONSTRUCTED})
        record = {"mode": self.paste_mode, "rerouted": False, "shown": view,
                  "pastes": sorted({p["paste"] for p in pasted.values()}),
                  "documents": [{"paste": p, **d[1]} for p, d in docs.items()]}
        return kept, said, record

    def _paste_reading(self, text: str, said: list[str], view: dict | None, box) -> tuple[str, list[str]] | None:
        """Row A50b (``paste_ask``): ``(the user's turn, the documents in it)`` when this chat call is a reading
        task, else None and the call is asked exactly as with the setting off -- off, no paste view, or a view
        that shows no document.

        ``said`` is `_paste_words`' strings, one for each entry of ``view["shown"]`` but those inside a document
        already shown; the documents are the strings shown as `SHOWN_DOCUMENT`, and every other one -- a told
        memory, a pasted line's words, the self slot -- is left out of the call. The view records the setting as
        ``asked`` and the ids left out as ``left_out``. A toolbox offered to the call is refused: its schemas are
        written into a system message, and the reading task is asked with none."""
        ask = getattr(self, "paste_ask", None)
        if ask is None:
            return None
        # A harness sets the attribute after construction; it is held to the constructor's rule here.
        paste_ask_setting(ask, getattr(self, "paste_mode", None))
        if view is None:
            return None
        listed = [v for v in view["shown"] if v["as"] != SHOWN_IN_DOCUMENT]
        if len(listed) != len(said):
            raise RuntimeError(f"the paste view lists {len(listed)} shown entries and {len(said)} strings were made")
        documents = [s for s, v in zip(said, listed) if v["as"] == SHOWN_DOCUMENT]
        if not documents:
            return None
        if box is not None:
            raise ValueError("paste_ask asks a question over a paste with no system message, and a toolbox's schemas "
                             "are written into one: the two were never measured together")
        view["asked"] = ask
        view["left_out"] = [v["id"] for v in listed if v["as"] != SHOWN_DOCUMENT]
        return paste_ask_text(documents, text, ask), documents

    def _answerer(self, answerer: str | None) -> str:
        """This ``Mind``'s answerer, or the one an arm asked for, refusing a bridge it has not got."""
        who = self.answerer if answerer is None else str(answerer)
        if who not in ANSWERERS:
            raise ValueError(f"answerer is one of {ANSWERERS} or None, got {answerer!r}")
        if who == BRIDGE and self.bridge is None:
            raise ValueError("this Mind has no bridge: build it with Mind.load(bridge_lm=...) or pass one to the "
                             "constructor. Answering with the reader instead would silently make row A14's bridge "
                             "arm a copy of its floor")
        if who == BRIDGE and self._reads_text:
            raise ValueError("reader_form='text' makes the text reader the ask route's mouth (decision 46); the bridge "
                             "answerer is another mouth, and the two were never measured together")
        return who

    def _answers(self, questions: list[str], looked: list[tuple[list[Recall], dict]], rounds: int | str, *,
                 max_new_tokens: int | None, abstain_threshold: float | None, second_look: bool = False,
                 queries: list | None = None, sims: list | None = None, answerer: str | None = None,
                 history: list | None = None, touch: bool = True,
                 min_sim: float | None = None, fire=_OWN_RULE) -> list[Answer]:
        """One ``Answer`` per question from what each of them recalled, in one reader call.

        ``touch`` and ``min_sim`` are the look's own and are read only by row A31's hop during
        the answer (``_read_during``), whose round has to be recalled under the rule the look it
        belongs to would have hopped under. So is ``fire``, which only `_look_again` passes: the
        rule this batch's decode fires under instead of this ``Mind``'s own (see there).

        At ``answerer="bridge"`` (row A14) the reader is called to *reconstruct*: every question
        the bridge is to be asked has its entries put into one batched reconstruction, the words
        come back in the order the reader would have read them -- oldest first, with their age
        ranks -- and the bridge answers from those.

        **Which questions the bridge is asked is the reader's to decide** at
        ``bridge_gate="reader"`` (the default): the reader's own answer is generated first for
        every live question, exactly as the reader path generates it, and a question it refused
        is the turn's refusal -- its words, its ``p_abstain``, ``bridge_gated`` True -- with no
        reconstruction and no bridge call spent on it. The rest go to the bridge as before. At
        ``bridge_gate="none"`` no reader answer is generated, because then nothing would read it.

        **What the bridge is shown is collapsed to one told entry per topic** first
        (``bridge_collapse``, the default; ``collapse``), between the recall and the
        reconstruction, so a superseded value is not reconstructed and not paid for. The recall
        on the ``Answer`` is the whole of it either way.

        **The corrector runs last and on neither of those decisions** (``correct``, row A19):
        the refusals are fixed before it (``refused`` below, read off the draft), so a question
        that refused refuses at every setting of it and ``_look_again`` re-asks exactly the same
        questions; and where it runs at ``answerer="bridge"`` it is given the reconstructions
        the bridge was already shown, which are computed once and not a second time. Decision
        20's phrasing then writes out the **corrected** span, so the sentence a person is shown
        and the string the row is scored on are the same answer.
        """
        if fire is not _OWN_RULE and not (rounds == LEARNED and self.hop_when == DURING):
            raise ValueError("a fire rule for one batch is read only by the hop during the answer; here it would "
                             "be silently ignored")
        recalls = [got for got, _ in looked]
        vias = [via for _, via in looked]
        who = self._answerer(answerer)
        texts = [self.abstain_text] * len(questions)
        p_abstain: list[float | None] = [None] * len(questions)
        # Row A31's hop inside the answer, per question: None at every other setting, [] and 0
        # on a during-ask that did not fire or never reached the reader.
        during = rounds == LEARNED and self.hop_when == DURING
        if during and who == BRIDGE:
            raise ValueError("hop_when='during' hops inside the reader's decode, and this ask is answered by the "
                             "bridge: the hop would silently not run")
        hop_steps: list[list[int] | None] = [[] if during else None for _ in questions]
        hop_added: list[int | None] = [0 if during else None for _ in questions]
        hop_dropped: list[int | None] = [0 if during else None for _ in questions]
        fell: list[int | None] = [0 if during and self.hop_shuffle_query else None for _ in questions]
        if during:
            queries = [None] * len(questions)
            sims = [{} for _ in questions]
        said: list[list[str] | None] = [None] * len(questions)
        # The bridge's grounding check, per question: None everywhere it did not run, which is
        # every reader answer and every question that recalled nothing.
        raw: list[str | None] = [None] * len(questions)
        grounded: list[float | None] = [None] * len(questions)
        replaced: list[bool | None] = [None] * len(questions)
        # The reader's gate, per question: None everywhere it did not run, which is the reader
        # path, ``bridge_gate="none"``, and a question that recalled nothing -- no gate refused
        # those, and a False there would be counted as a question the gate let through.
        gated: list[bool | None] = [None] * len(questions)
        # The recency collapse, per question: the ids it kept out of what the bridge was shown.
        # None by the same rule -- every question the collapse did not run on, an empty list only
        # where it ran and found nothing to drop.
        dropped: list[list[int] | None] = [None] * len(questions)
        # Decision 20's phrasing: the sentence a reader span was written as, and whether it kept
        # the span. None wherever no phrasing ran, which is the setting off, a refusal and the
        # whole bridge path.
        phrased: list[str | None] = [None] * len(questions)
        kept: list[bool | None] = [None] * len(questions)
        # Row A19's corrector: what it produced and the audit it produced it with. None wherever
        # it did not run -- ``correct="off"``, a refusal, and a question that recalled nothing.
        fixed: list[str | None] = [None] * len(questions)
        audits: list[dict | None] = [None] * len(questions)
        # R4's dump path: the think state and query per question, None wherever no decode ran.
        thought: list[tuple | None] = [None] * len(questions)
        # The call route's decision per question: None wherever it was not made.
        call_prob: list[float | None] = [None] * len(questions)
        call_fired: list[bool | None] = [None] * len(questions)
        # Decision 46 (row A54): whether a text reader reads, and what it was handed, per question. False and
        # None at reader_form="latents", where every branch below is the one it always was.
        text_form = self._reads_text
        reads: list[dict | None] = [None] * len(questions)
        live = [i for i, r in enumerate(recalls) if r]
        if live and who == BRIDGE:
            ask_bridge = live
            if self.bridge_gate == READER:
                spoke, p = self.read_scored([questions[i] for i in live],
                                            [[r.latents for r in recalls[i]] for i in live],
                                            max_new_tokens=max_new_tokens, abstain_threshold=abstain_threshold)
                for i, text, prob in zip(live, spoke, p):
                    texts[i], p_abstain[i] = text, prob
                    gated[i] = is_abstention(text)
                # The refusal the user sees on a gated question is the reader's own words, which
                # are already in ``texts``; only the ones it answered are worth reconstructing.
                ask_bridge = [i for i in live if not gated[i]]
            if ask_bridge:
                # Row A14's recency collapse, between the recall and the reconstruction: a
                # superseded entry is neither put into words nor shown (``collapse``). ``shown``
                # is the whole recall when the rule is off, so the batching below is one path.
                shown = {i: recalls[i] for i in ask_bridge}
                if self.bridge_collapse:
                    for i in ask_bridge:
                        shown[i], gone = self.collapse(recalls[i])
                        dropped[i] = sorted(gone)
                # One reconstruction call for the whole batch, not one per question: on the
                # laptop that is the difference between A14's suite finishing and not.
                flat = self._reconstruct([r.latents for i in ask_bridge for r in shown[i]])
                at = 0
                for i in ask_bridge:
                    said[i] = flat[at:at + len(shown[i])]
                    at += len(shown[i])
                got = self.bridge.answer_many([questions[i] for i in ask_bridge],
                                              [list(zip(said[i], range(1, len(said[i]) + 1))) for i in ask_bridge],
                                              [history or () for _ in ask_bridge])
                for i, answer in zip(ask_bridge, got):
                    texts[i] = answer.text
                    raw[i], grounded[i], replaced[i] = answer.raw_text, answer.grounding_score, answer.replaced
        elif live and during:
            got = self._read_during([questions[i] for i in live], [recalls[i] for i in live],
                                    [vias[i] for i in live], max_new_tokens=max_new_tokens,
                                    abstain_threshold=abstain_threshold, touch=touch, min_sim=min_sim, fire=fire)
            for j, i in enumerate(live):
                texts[i], p_abstain[i] = got["texts"][j], got["p_abstain"][j]
                call_prob[i], call_fired[i] = got["call_prob"][j], got["call_fired"][j]
                recalls[i], vias[i] = got["recalled"][j], got["via"][j]
                queries[i], sims[i] = got["query_key"][j], got["query_sims"][j]
                hop_steps[i], hop_added[i] = got["hop_steps"][j], got["hop_added"][j]
                hop_dropped[i] = got["hop_dropped"][j]
                if fell[i] is not None:
                    fell[i] = got["fallbacks"][j]
                if got["think"] is not None:
                    thought[i] = got["think"][j]
                if got["reads"] is not None:
                    # Shape T: the text reader's own decode, over the words it was handed and fetched.
                    reads[i] = got["reads"][j]
        elif live and self.record_think:
            spoke, p, states = self._read_think([questions[i] for i in live],
                                                [[r.latents for r in recalls[i]] for i in live],
                                                max_new_tokens=max_new_tokens, abstain_threshold=abstain_threshold)
            for i, text, prob, state in zip(live, spoke, p, states):
                texts[i], p_abstain[i], thought[i] = text, prob, state
        elif live and not text_form:
            spoke, p = self.read_scored([questions[i] for i in live],
                                        [[r.latents for r in recalls[i]] for i in live],
                                        max_new_tokens=max_new_tokens, abstain_threshold=abstain_threshold)
            for i, text, prob in zip(live, spoke, p):
                texts[i], p_abstain[i] = text, prob
        if live and text_form and not (during and self._own_reads):
            # Decision 46 (row A54): the text reader reads the words of what was finally recalled, in the order and
            # number the latent reader reads it -- under shape H on a look that hopped, the entries the latent
            # reader's own call fetched, whose answer is kept beside this one.
            said_words, kinds, _ = self._payloads([recalls[i] for i in live])
            spoke, p = self._read_text([questions[i] for i in live], said_words, max_new_tokens=max_new_tokens,
                                       abstain_threshold=abstain_threshold)
            for j, i in enumerate(live):
                reads[i] = self._text_record(said_words[j], kinds[j])
                if during:
                    reads[i].update({"latent_text": texts[i], "latent_p_abstain": p_abstain[i]})
                texts[i], p_abstain[i] = spoke[j], p[j]
        # Every refusal of this batch, decided on the **draft** and never looked at again: the
        # corrector below may change what an answer says and must not be able to change whether
        # it was one, because `_look_again` fires on this and A3 is scored on it.
        # The one exception is row A14's binding check below, whose whole job is to turn an
        # answer into a refusal; it records that it did (``bind_rejected``) and `_look_again`
        # does not re-ask what it refused.
        refused = [not recalls[i] or is_abstention(texts[i]) for i in range(len(questions))]
        # What each row's recalled entries say, reconstructed at most once per ask and shared by
        # the corrector and the binding check.
        words: dict[int, list[str]] = {}
        if text_form and self.checks_read == CHECKS_WORDS:
            # Decision 46 (row A54): the checks read what the text reader read, entry for entry; with
            # checks_read="reconstructions" they reconstruct as they always did.
            words = {i: list(reads[i]["words"]) for i in live if reads[i] is not None}
        # Row A19 (decision 26), between the answer and everything written from it. Only where
        # something was recalled and the draft is not a refusal: there is nothing to correct
        # against in the first case and nothing that may be touched in the second.
        if self.correct != CORRECT_OFF:
            mend = [i for i in live if not refused[i]]
            if mend:
                memories = self._recalled_words(mend, said, recalls, words)
                for i, (text, audit) in zip(mend, self._correct([questions[i] for i in mend],
                                                                [texts[i] for i in mend], memories)):
                    fixed[i], audits[i], texts[i] = text, audit, text
        # Row A14, M3: the binding check, on the answer the corrector left. Only where the corrector
        # could run -- something recalled, not a refusal -- and a rejected answer becomes this
        # system's refusal before anything phrases it.
        bound: list[bool | None] = [None] * len(questions)
        binding: list[dict | None] = [None] * len(questions)
        if self.bind_check:
            judge = [i for i in live if not refused[i]]
            if judge:
                from . import bind as binder  # strings only; lazily, as the corrector's module is

                for i, memory in zip(judge, self._recalled_words(judge, said, recalls, words)):
                    audit = binder.check(questions[i], texts[i], memory)
                    binding[i] = {"draft": texts[i], **audit}
                    bound[i] = not audit["kept"]
                    if bound[i]:
                        texts[i], refused[i] = self.abstain_text, True
        # Row A14, M4: the attribute check, on what the binding check kept, over the same
        # reconstructions. A refusal of either kind is not judged.
        attr_out: list[bool | None] = [None] * len(questions)
        attr_audit: list[dict | None] = [None] * len(questions)
        if self.attr_check:
            judge = [i for i in live if not refused[i]]
            if judge:
                for i, audit in zip(judge, self._attr_judge([questions[i] for i in judge], [texts[i] for i in judge],
                                                            self._recalled_words(judge, said, recalls, words))):
                    attr_audit[i] = {"draft": texts[i], **audit}
                    attr_out[i] = not audit["kept"]
                    if attr_out[i]:
                        texts[i], refused[i] = self.abstain_text, True
        # ...and then, if this system phrases, the spans it read (corrected, where the corrector
        # ran) are written out as sentences in one batched call (decision 20). Refusals are not
        # sent: `phrase_many` would refuse them anyway, and a batch is worth only the rows that
        # need it. The reader path only: at ``answerer="bridge"`` the answer is a sentence
        # already, which the constructor refuses the combination for.
        if live and who == READER and self.phrase and self.bridge is not None:
            want = [i for i in live if not refused[i]]
            if want:
                for i, (sentence, ok) in zip(want, self.bridge.phrase_many(
                        [questions[i] for i in want], [texts[i] for i in want])):
                    phrased[i], kept[i] = sentence, ok
        out = [Answer(text=texts[i], recalled=recalls[i], abstained=refused[i],
                       question=questions[i], hops=rounds, via=vias[i], p_abstain=p_abstain[i],
                       second_look=second_look,
                       query_key=None if queries is None else queries[i],
                       query_sims={} if sims is None else dict(sims[i]),
                       reconstructed=said[i], answerer=who, bridge_raw=raw[i],
                       bridge_grounding=grounded[i], bridge_replaced=replaced[i], bridge_gated=gated[i],
                       bridge_collapsed=dropped[i], phrased=phrased[i], phrase_kept=kept[i],
                       corrected=fixed[i], correction=audits[i],
                       hop_steps=hop_steps[i], hop_added=hop_added[i], hop_dropped=hop_dropped[i],
                       hop_query_fallbacks=fell[i],
                       think_hidden=None if thought[i] is None else thought[i][0],
                       think_query=None if thought[i] is None else thought[i][1],
                       call_prob=call_prob[i], call_fired=call_fired[i],
                       bind_rejected=bound[i], bind=binding[i],
                       attr_rejected=attr_out[i], attr=attr_audit[i])
               for i in range(len(questions))]
        for answer, read in zip(out, reads):
            if read is not None:
                # Decision 46: an attribute, never a field (`Answer.text_read`).
                answer.text_read = read
        return out

    def _attr_keys(self, texts: list[str], as_query: bool) -> np.ndarray:
        """The frozen backbone's pooled keys for ``texts`` -- the key `encode` computes, without
        the content pass (which at the ``lm`` form is a language-model forward per text and is
        not what the probe reads). An encoder with no backbone falls back to ``encode``."""
        if not texts:
            return np.zeros((0, self.encoder.d_key), np.float32)
        bb = getattr(self.encoder, "backbone", None)
        if bb is None:
            return np.stack([e.key for e in self.encoder.encode(texts, as_query=as_query)]).astype(np.float32)
        prefix = getattr(self.encoder, "query_prefix", "") if as_query else ""
        out = np.zeros((len(texts), bb.dim), np.float32)
        size = int(getattr(self.encoder, "batch_size", 64) or 64)
        for s in range(0, len(texts), size):
            chunk = [prefix + t for t in texts[s:s + size]]
            out[s:s + size] = bb(chunk)[2].float().cpu().numpy()
        return out

    def _attr_judge(self, questions: list[str], answers: list[str], memories: list[list[str]]) -> list[dict]:
        """Row A14, M4's rule (`jepa.mind.attr.check`) on each answer, keys batched: one backbone
        pass for the questions and one for the carrying reconstructions of all rows."""
        from . import attr as attr_rule

        probe, tau = self.attr_probe, self.attr_tau
        carriers = [attr_rule.carriers(a, m) for a, m in zip(answers, memories)]
        flat = [memories[j][c] for j in range(len(answers)) for c in carriers[j]]
        entry_keys = self._attr_keys(flat, False)
        pq = probe.question_probs(self._attr_keys(list(questions), True))
        pe = probe.entry_probs(entry_keys) if flat else np.zeros((0, len(probe.attributes)))
        out, at = [], 0
        for j in range(len(answers)):
            n = len(carriers[j])
            mine = pe[at:at + n]
            at += n
            got = attr_rule.decide(pq[j], mine, tau)
            out.append({**got, "carriers": carriers[j], "scores": [float(x) for x in mine @ pq[j]],
                        "asked": probe.attributes[int(pq[j].argmax())], "tau": tau})
        return out

    def _recalled_words(self, rows: list[int], said: list, recalls: list[list[Recall]],
                        have: dict[int, list[str]]) -> list[list[str]]:
        """The reconstructions of each row's recalled entries, filling ``have`` as it goes.

        The reconstructions the bridge was already shown (``said``) are reused as they are; only
        the rows without them are reconstructed, and those in one batched call. At
        ``answerer="reader"`` that is all of them; at the bridge it is none. A row already in
        ``have`` is never reconstructed twice, which is how the corrector and the binding check
        share one pass.
        """
        need = [i for i in rows if i not in have and said[i] is None]
        if need:
            flat = self._reconstruct([r.latents for i in need for r in recalls[i]])
            at = 0
            for i in need:
                have[i] = flat[at:at + len(recalls[i])]
                at += len(recalls[i])
        for i in rows:
            if i not in have:
                have[i] = list(said[i])
        return [have[i] for i in rows]

    def _read_think(self, questions: list[str], memories: list[list[np.ndarray]], *,
                    max_new_tokens: int | None, abstain_threshold: float | None
                    ) -> tuple[list[str], list[float | None], list[tuple[np.ndarray, np.ndarray]]]:
        """`read_scored` on R4's dump path: the same decode, and beside each answer the reader's
        state at a think step fed at the answer cue and the query read off it (float32 copies).
        The think column is masked before the first token is committed, so the words are the
        plain decode's (`reader.ReaderModel.generate_scored`, ``record_think``)."""
        self._require_query_head("record_think")
        scored = getattr(self.reader, "answer_scored", None)
        if not callable(scored):
            raise TypeError(f"record_think reads the reader's decode and {type(self.reader).__name__} has no "
                            "answer_scored")
        n = self.max_new_tokens if max_new_tokens is None else int(max_new_tokens)
        cut = self.abstain_threshold if abstain_threshold is None else float(abstain_threshold)
        got = scored(questions, memories, max_new_tokens=n, abstain_threshold=cut, record_think=True)
        states = [(np.asarray(got.think_hidden[j], dtype=np.float32).copy(),
                   np.asarray(got.think_query[j], dtype=np.float32).copy()) for j in range(len(questions))]
        return list(got.texts), [None if p is None else float(p) for p in got.p_abstain], states

    def _read_during(self, questions: list[str], recalls: list[list[Recall]], vias: list[dict], *,
                     max_new_tokens: int | None, abstain_threshold: float | None, touch: bool,
                     min_sim: float | None, fire=_OWN_RULE) -> dict:
        """Row A31: the reader answers, and **while it answers** may ask the memory once more.

        ``fire`` is this ``Mind``'s own rule unless `_look_again` says otherwise: the reader's
        ``("rows", mask)`` for the second look of questions that called, or None for the ones that
        did not -- which is then hop-off's decode exactly, the reads-nothing control included off,
        because a control is about what a *firing* does and those rows do not fire. Under the call
        rule the result carries each row's ``call_prob`` and ``call_fired``.

        The decode is the reader's (`reader.MindReader.answer_scored` with ``fetch`` and
        ``fire``): at a step the fire rule picks it feeds a think token, its query head emits a
        unit vector in key space, and the closure below turns that vector into entries. The
        closure is `hop` and nothing else -- told entries only, ``hop_k``, the hop floor (the
        look's ``min_sim`` when it has one, as `look_many` passes it), room under the reader's
        context counted against what the row already reads, a second firing counted against the
        first's additions -- and under the rebuild the union is laid out as the pre-answer hop
        lays it out, oldest first by ``t_last`` (``order``), passed to the reader as the fetch's
        order. So at the rebuild the during-hop and the pre-answer hop differ in *when* the query
        is emitted and in nothing about how it is answered or where its entries sit. The tail
        (M2) is the exception by design: its entries go behind the answer at recency ranks of
        their own (`reader.ReaderModel._hop_tail`), a layout no order can express, so no order is
        passed there.

        **The random-query floor lives here.** This decode bypasses ``hop_queries``, which is
        where ``random_query_seed`` is read on every other path; a closure that did not read it
        would run A12's floor arm on the true query under the floor's name. So with a seed set
        the reader's query is replaced by ``random_query(question)`` before the memory sees it,
        whatever else is on: a floor is a floor.

        **So does the shuffled-query control** (``hop_shuffle_query``), and not in the reader: the
        reader's own ``shuffle_query`` rolls queries across the rows of one batch, and two rows of
        a batch are usually two questions over the *same* memory -- a sibling question's query
        over the same episode is a real query and no control. Here each firing row's query is
        replaced by one the reader emitted during an earlier answer over **another memory**
        (``_other_memory_query``), and the reader is always passed ``shuffle_query=False``. Until
        another memory has been asked there is none to take, and the row asks a seeded random
        vector instead; how many times that happened is ``hop_query_fallbacks`` on the result.

        What the hop adds is capped by the room the row has left -- `hop` counts it against
        everything the row already reads, the first round and every earlier firing -- so the
        reader never has to truncate an older entry to fit it, and ``hop_added`` is what the
        closure returned. ``recalled`` on the answer is what the reader read, in the order it read
        it: the union by age under the rebuild, the first round then the hop's entries (oldest
        first) under the tail.

        With ``hop_max`` above 1 the random and the shuffled query are seeded by the question
        **and the firing's index** (``random_query``, ``_other_memory_query``); the first firing's
        is the vector a one-firing arm asks, so ``hop_max=1`` is unchanged.

        Under decision 46's shape T (``text_reads="own"``) the decode is the **text reader's**: it is
        handed each entry's words (`_payloads`) and the fetch hands it the fetched entries' words, laid
        out by the same order, so its own call and query decide what is fetched. Under shape H this is
        the latent reader's decode exactly as at ``reader_form="latents"``, and `_answers` has the text
        reader read the entries it ended with.
        """
        by_words = self._own_reads
        reader = self.text_reader if by_words else self.reader
        scored = getattr(reader, "answer_scored", None)
        if not callable(scored):
            raise TypeError(f"hop_when='during' hops inside the reader's decode and {type(reader).__name__} "
                            "has no answer_scored to take a fetch closure")
        self._require_query_head("hop_when='during'")
        n = len(questions)
        rows = [list(r) for r in recalls]
        if by_words:
            # Shape T: the words of each row's entries, and how each was made, kept beside ``rows`` in its order.
            said, kinds, _ = self._payloads(rows)
            memories = [list(w) for w in said]
        else:
            memories = [[r.latents for r in got] for got in rows]
        via = [dict(v) for v in vias]
        asked: list[np.ndarray | None] = [None] * n
        seen: list[dict[int, float]] = [{} for _ in range(n)]
        fallbacks = [0] * n
        # Firings so far per row: a second firing's random or shuffled query is seeded apart
        # from the first's, or hop_max > 1 would ask the same vector twice.
        firings = [0] * n

        def fetch(queries, live) -> list:
            out, emitted = [], []
            for j, i in enumerate(live):
                i = int(i)
                own = np.asarray(queries[j], dtype=np.float32).reshape(-1)
                emitted.append(own.copy())
                if self.random_query_seed is not None:
                    query = self.random_query(questions[i], firing=firings[i])
                elif self.hop_shuffle_query:
                    query, fell = self._other_memory_query(questions[i], firing=firings[i])
                    fallbacks[i] += fell
                else:
                    query = own
                firings[i] += 1
                if asked[i] is None:
                    asked[i] = np.asarray(query, dtype=np.float32).copy()
                kept, came, found = self.hop(rows[i], query, touch=touch, min_sim=min_sim)
                new = self.order([r for r in kept if came.get(r.entry_id) == VIA_QUERY])
                for r in new:
                    via[i][r.entry_id] = VIA_QUERY
                seen[i].update(found)
                if self.hop_place == "rebuild":
                    # The union laid out as the pre-answer hop lays it out (`look_many`:
                    # ``self.order(kept)``, by t_last then id), handed to the reader as the order
                    # of its rebuilt sequence -- so an old value the hop fetched sits at an old
                    # rank, not at the "current" one an append would give it.
                    union = rows[i] + new
                    perm = sorted(range(len(union)), key=lambda p: (union[p].t_last, union[p].entry_id))
                    if self.entry_order == ENTRY_ORDER_REVERSED:
                        # R4's control reaches the hop union too: the rebuilt sequence newest first.
                        perm = reverse_entries(perm)
                    rows[i] = [union[p] for p in perm]
                    if by_words:
                        got_words, got_kinds, _ = self._payloads([new])
                        both, marks = said[i] + got_words[0], kinds[i] + got_kinds[0]
                        said[i], kinds[i] = [both[p] for p in perm], [marks[p] for p in perm]
                        out.append((got_words[0], perm))
                    else:
                        out.append(([r.latents for r in new], perm))
                else:
                    # The tail writes behind the answer at ranks of its own and takes no order.
                    rows[i] = rows[i] + new
                    if by_words:
                        # (A text reader refuses the tail itself: it has no key/value columns to write.)
                        got_words, got_kinds, _ = self._payloads([new])
                        said[i], kinds[i] = said[i] + got_words[0], kinds[i] + got_kinds[0]
                        out.append(got_words[0] or None)
                    else:
                        out.append([r.latents for r in new] or None)
            if self.hop_shuffle_query:
                # Banked after the batch is served, so no row of it can draw a query emitted
                # over this memory -- which the epoch test in `_other_memory_query` refuses anyway.
                self._query_bank.extend((self._memory_epoch, q) for q in emitted)
            return out

        n_tokens = self.max_new_tokens if max_new_tokens is None else int(max_new_tokens)
        cut = self.abstain_threshold if abstain_threshold is None else float(abstain_threshold)
        # R4's dump path rides the during arm at hop_max=0 (the constructor refuses it otherwise),
        # so the looks it records recall at exactly the widths a gated during arm recalls at.
        extra = {"record_think": True} if self.record_think else {}
        if self.record_call:
            extra["record_call"] = True
        rule = self.hop_fire if fire is _OWN_RULE else fire
        got = scored(questions, memories, max_new_tokens=n_tokens, abstain_threshold=cut, fetch=fetch,
                     fire=rule, hop_place=self.hop_place, hop_max=self.hop_max,
                     shuffle_query=False, reads_nothing=self.hop_reads_nothing and rule is not None, **extra)
        think = None
        if self.record_think:
            think = [(np.asarray(got.think_hidden[j], dtype=np.float32).copy(),
                      np.asarray(got.think_query[j], dtype=np.float32).copy()) for j in range(n)]
        steps = list(getattr(got, "hop_steps", None) or [[] for _ in range(n)])
        added = [len(rows[i]) - len(recalls[i]) for i in range(n)]
        # What the reader had to push out or refuse to fit what was fetched (`Generation.hop_dropped`).
        # Zero by construction when its cap is this system's ``max_entries``, since `hop` counts the
        # room; recorded rather than asserted, so a mismatch is a field in the artefact and not the
        # end of a three-hour run.
        dropped = [int(d) for d in (getattr(got, "hop_dropped", None) or [0] * n)]
        # The call route's decision, where this decode made one: the head's number, and whether
        # the row fired at step 0 on it.
        # On the score-only path every row is scored and none fires, so ``call_fired`` is read
        # off the steps like the rule's and comes out False: a record that says so, not a gap.
        calling = (rule is not None and rule[0] == "call" and self.hop_max > 0) or self.record_call
        probs = list(getattr(got, "call_prob", None) or [None] * n)
        if calling and any(p is None for p in probs):
            raise ValueError("the call rule decided and the reader returned no call probability for some row")
        return {"texts": list(got.texts), "p_abstain": [None if p is None else float(p) for p in got.p_abstain],
                "recalled": rows, "via": via, "query_key": asked, "query_sims": seen,
                "hop_steps": [list(s) for s in steps], "hop_added": added, "hop_dropped": dropped,
                "fallbacks": fallbacks, "think": think,
                "call_prob": [float(p) if calling else None for p in probs],
                "call_fired": [(0 in steps[i]) if calling else None for i in range(n)],
                # Shape T's record of what the text reader read; None wherever the latent reader decoded.
                "reads": [self._text_record(said[i], kinds[i]) for i in range(n)] if by_words else None}

    def _other_memory_query(self, question: str, *, firing: int = 0) -> tuple[np.ndarray, int]:
        """Row A31's shuffled query: one the reader emitted during an answer over **another
        memory**, and 0; or, when no other memory has been asked yet, a seeded random unit vector
        and 1, so the fallback is counted and never mistaken for a shuffled query.

        Which banked query a question gets is seeded by its own text and the firing's index
        within the decode (``firing``, as ``random_query`` takes it), so an arm is reproducible
        from the order it asks in and a second firing does not repeat the first's draw.
        """
        tag = f"shuffle|{question}" + ("" if int(firing) == 0 else f"|{int(firing)}")
        seed = int(hashlib.sha256(tag.encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed)
        others = [q for epoch, q in self._query_bank if epoch != self._memory_epoch]
        if others:
            return np.asarray(others[int(rng.integers(len(others)))], dtype=np.float32).copy(), 0
        v = rng.normal(size=self.memory.d_key).astype(np.float32)
        norm = float(np.linalg.norm(v))
        return (v / norm if norm > 1e-12 else v), 1

    def _correct(self, questions: list[str], drafts: list[str], memories: list[list[str]]) -> list[tuple[str, dict]]:
        """``(text, audit)`` per row from the corrector this ``Mind`` is set to (row A19).

        ``memories`` are the reader's reconstructions of what each question recalled -- all of
        them, which is what a real ask has in hand and what `correct.snap` and `correct.denoise`
        are measured against.

        ``snap`` is arithmetic and is applied row by row. ``denoise`` is a model pass and is
        **batched the way `scripts/bench_strings.py` batches it**, for its reason: `denoise` is
        written to take one prompt at a time, which is the right shape for a rule and the wrong
        one for a GPU, so it is run once with a generator that only records (an empty rewrite is
        no rewrite, so every row comes back as its draft and nothing is decided by that pass),
        the recorded prompts are generated in one call, and it is run again reading them back.
        Which drafts are worth a model call is `denoise`'s decision, made once, and is not
        written a second time here where the two copies could drift.

        `jepa.mind.correct` is imported here and not at the top of the file because it imports
        `is_abstention` from this module: one of the two has to be lazy, and the rule belongs to
        the module that spells refusal, not to the one that re-reads an answer.
        """
        from . import correct as corrector

        # The draft goes into the audit here and not in `correct.py`, which takes it as an
        # argument and has no reason to repeat it: it is what `Answer.text` used to be, and an
        # answer whose draft is gone cannot be read against the memory that changed it.
        def audited(got: list[tuple[str, dict]]) -> list[tuple[str, dict]]:
            return [(text, {"draft": draft, **audit}) for (text, audit), draft in zip(got, drafts)]

        if self.correct == CORRECT_SNAP:
            return audited([corrector.snap(draft, memory) for draft, memory in zip(drafts, memories)])
        rows = list(zip(questions, drafts, memories))
        prompts: list[list[dict]] = []

        def record(messages) -> str:
            prompts.append(messages)
            return ""

        for question, draft, memory in rows:
            corrector.denoise(question, draft, memory, record, keep_if=corrector.grounded_in(memory))
        said = list(self.bridge.rewrite_many(prompts)) if prompts else []
        if len(said) != len(prompts):
            raise ValueError(f"the corrector was given {len(said)} rewrites for {len(prompts)} prompts")
        supply = iter(said)
        out = [corrector.denoise(question, draft, memory, lambda _messages: next(supply),
                                 keep_if=corrector.grounded_in(memory))
               for question, draft, memory in rows]
        if next(supply, None) is not None:
            raise ValueError("the corrector's rewrites were not all read back; its two passes disagreed")
        return audited(out)

    def _look_again(self, questions: list[str], keys: list[np.ndarray], out: list[Answer], rounds: int | str, *,
                    k: int | None = None, touch: bool, max_new_tokens: int | None,
                    abstain_threshold: float | None, answerer: str | None = None,
                    history: list | None = None) -> None:
        """The second look: ask the refusals again with the recall floor dropped, in place.

        A refusal is the one case where the memory can be re-read for nothing: the first answer
        is already known to be useless, so a second reader call is the whole cost, and it is paid
        only on the questions that refused. What changes is the retrieval, not the reading -- the
        floor goes to 0.0 and the width to what the reader can hold -- because the refusals
        measured on 2026-09-19 were entries sitting just under a 0.5 cosine ("I work as a marine
        surveyor at a firm called Bramblewick Hull" against "What do I do for a living?").

        It fires only where the memory holds more than came back; re-asking for the same entries
        would return the same answer and cost a forward pass to do it. The second answer replaces
        the first whatever it says, so a refusal that survives a full context is still a refusal.

        **The refusal that triggers it is the answerer's own** (row A14). At
        ``answerer="bridge"`` the questions re-asked are the ones the *bridge* said it did not
        know -- the same `is_abstention` rule over its words -- and the wider recall is
        reconstructed and handed back to the bridge by ``_answers``. One code path, so a second
        look never means two different things in two artefacts. At ``bridge_gate="reader"`` a
        refusal from the **gate** is a refusal like any other and triggers this too, and at the
        second look the gate applies again over the wider recall: the reader that refused an
        entry sitting under the floor is exactly the one the wider recall exists for.

        **At the learned hop it recalls ``hop_k`` narrower**, and that is not a detail: measured
        on 2026-09-19 (`docs/log/diag-hop.md`), a second look at the full width fills the reader's
        context before ``hop`` runs, so the query's round has room for nothing at any floor -- an
        entry from the query reached the context on 0.588 of first looks and on 0.000 of second
        looks -- and the reader pass that emitted the query was spent to throw it away. So the
        first round here recalls at ``max_entries - hop_k`` (never narrower than the first look's
        own ``k``, which is the width that refused) and the hop then runs exactly as it does on a
        first look. At ``hops`` 1 and 2 nothing changes: no query is emitted, there is nothing to
        keep room for, and every closing number was produced at the full width.

        **Under the call rule the second look does not call again; it inherits** (row A31, bar (1)
        amended 2026-09-24). A refused question whose first look called is re-asked at
        ``max_entries - hop_k`` and fires at step 0 on the reader's ``("rows", mask)`` -- the
        step-0 arm's second look -- and one whose first look did not call (a question that
        recalled nothing decided nothing, and did not call) is re-asked at the **full** width with
        no hop at all -- hop-off's second look. So each question's outcome under the call rule is
        one of the two labelled arms', which is what makes the outcome label its target. Not to
        the bit on the first look: a non-caller decoded in a batch where some row called is, under
        the rebuild, re-prefilled with its own decoded tokens, which in bf16 carries numeric noise
        (exact only when no row of the batch calls, or all do); the reads-nothing control under
        the same rule measures it. Both groups keep the first look's ``call_prob`` and
        ``call_fired`` on the answer -- None where the first look recalled nothing and so decided
        nothing. The callers' ``("rows", mask)`` is built over the rows `_answers` actually hands
        the decode, which drops a question whose second look recalled nothing. Under
        ``record_call`` no first look calls, so every refusal takes hop-off's second look, and
        the answer keeps its own look's score (the first look's stays on ``first_look``).

        **This is also the only look the hop runs on at ``hop_when="second_look"``** (the
        default), which is why the room it leaves matters more than it did: there is no other
        round to fall back on. The questions reached here are exactly the ones the first look
        refused, so the A1 cost measured with the hop always on -- 0.703 to 0.611, all of it on
        single-fact questions the first look had answered (`docs/log/mind-eval-hop3.md`) -- cannot
        be paid at all.
        """
        held = len(self.memory.fast) + len(self.memory.slow)
        # A refusal the binding check made (row A14, M3) is not re-asked: the answer was read and
        # refused for whom it was about, and a wider recall hands the reader the same decoy. The
        # attribute check's refusals (M4) are skipped for the same reason.
        refused = [i for i, answer in enumerate(out)
                   if answer.abstained and not answer.bind_rejected and not answer.attr_rejected
                   and held > len(answer.recalled)]
        if not refused:
            return
        full = self.max_entries or held
        width = full
        if rounds == LEARNED and self.can_hop and self.max_entries:
            width = max(self.max_entries - self.hop_k, self.k if k is None else int(k))
        # One group, at this Mind's own rule -- or, under the call rule, two: the callers at the
        # hop's width firing on the inherited decision, the rest at hop-off's width and rule.
        groups = [(refused, width, _OWN_RULE)]
        if rounds == LEARNED and self.hop_when == DURING and self.hop_fire and self.hop_fire[0] == "call":
            called = [i for i in refused if out[i].call_fired]
            quiet = [i for i in refused if not out[i].call_fired]
            groups = [(called, width, ("rows", None)), (quiet, full, None)]
        redone: dict[int, Answer] = {}
        for which, wide, rule in groups:
            if not which:
                continue
            asked = [questions[i] for i in which]
            looked, queries, sims = self.look_many(asked, [keys[i] for i in which], k=wide,
                                                   hops=rounds, touch=touch, min_sim=0.0, again=True)
            if isinstance(rule, tuple) and rule[0] == "rows":
                # Sized to the rows the decode is handed: `_answers` passes `_read_during` only
                # the questions that recalled something, so the mask is over those and no others.
                rule = ("rows", [True] * sum(1 for got, _ in looked if got))
            redone.update(zip(which, self._answers(asked, looked, rounds, max_new_tokens=max_new_tokens,
                                                   abstain_threshold=abstain_threshold, second_look=True,
                                                   queries=queries, sims=sims, answerer=answerer,
                                                   history=history, touch=touch, min_sim=0.0, fire=rule)))
        for i in refused:
            answer = redone[i]
            first = out[i]
            if (self.hop_fire and self.hop_fire[0] == "call" and self.hop_when == DURING and rounds == LEARNED
                    and not self.record_call):
                # The decision this answer was made under is the first look's (see above).
                # None stays None: a first look that recalled nothing decided nothing.
                answer.call_prob = first.call_prob
                answer.call_fired = None if first.call_fired is None else bool(first.call_fired)
            # The refused look itself, kept: its recall, p_abstain and think state are a look
            # of their own to anything that reads looks (R4's dump, the per-look records).
            answer.first_look = first
            if rounds == LEARNED:
                # Row A31's cost is per question, and the refused first look may have hopped
                # too -- inside its decode, or before it at hop_when="always" -- so what it added
                # is kept beside the answer that replaces it, counted the same way at both.
                answer.hop_added_first_look = sum(1 for came in (first.via or {}).values() if came == VIA_QUERY)
            if answer.hop_steps is not None:
                # ...and at "during", the firings, the drops and the fallbacks of both decodes.
                answer.hop_steps_first_look = list(first.hop_steps or [])
                answer.hop_dropped = int(answer.hop_dropped or 0) + int(first.hop_dropped or 0)
                if answer.hop_query_fallbacks is not None:
                    answer.hop_query_fallbacks += int(first.hop_query_fallbacks or 0)
            out[i] = answer

    def read(self, questions: list[str], memories: list[list[np.ndarray]], *, max_new_tokens: int | None = None,
             abstain_threshold: float | None = None) -> list[str]:
        """The reader, over a batch when it offers one. **Latents only**: this is the single
        place the reader is called from, and nothing but ``[K, d_lat]`` arrays is passed."""
        return self.read_scored(questions, memories, max_new_tokens=max_new_tokens,
                                abstain_threshold=abstain_threshold)[0]

    def read_scored(self, questions: list[str], memories: list[list[np.ndarray]], *,
                    max_new_tokens: int | None = None,
                    abstain_threshold: float | None = None) -> tuple[list[str], list[float | None]]:
        """`read`, with each answer's ``p_abstain`` beside it (None from a reader that has none).

        A reader with no ``answer_scored`` is refused a threshold rather than given one that does
        nothing: a knob that is silently ignored is the shape of defect this project keeps
        finding (`docs/plan/failure-points.md`, shape 1).
        """
        return self._scored_by(self.reader, questions, memories, max_new_tokens=max_new_tokens,
                               abstain_threshold=abstain_threshold)

    def _scored_by(self, reader, questions: list[str], memories: list[list], *, max_new_tokens: int | None,
                   abstain_threshold: float | None) -> tuple[list[str], list[float | None]]:
        """`read_scored` on a named reader: the latent one, or decision 46's text reader (`_read_text`)."""
        n = self.max_new_tokens if max_new_tokens is None else int(max_new_tokens)
        cut = self.abstain_threshold if abstain_threshold is None else float(abstain_threshold)
        scored = getattr(reader, "answer_scored", None)
        if callable(scored):
            got = scored(questions, memories, max_new_tokens=n, abstain_threshold=cut)
            return list(got.texts), [None if p is None else float(p) for p in got.p_abstain]
        if cut is not None:
            raise TypeError(f"{type(reader).__name__} has no answer_scored, so an abstain_threshold of "
                            f"{cut} would be silently ignored")
        batch = getattr(reader, "answer_batch", None)
        said = (list(batch(questions, memories, max_new_tokens=n)) if callable(batch)
                else [reader.answer(q, m, max_new_tokens=n) for q, m in zip(questions, memories)])
        return said, [None] * len(said)

    # ----- decision 46 (row A54): the text reader's side of the ask route ---------------------------

    def _payloads(self, rows: list[list[Recall]]) -> tuple[list[list[str]], list[list[str]], int]:
        """What the text reader is handed for each row's entries, in each row's own order; how each string was
        made (``READ_WORDS``, ``READ_RECONSTRUCTED`` or a mutant's mark); and how many times the rotated mutant
        had no other memory's words to draw from.

        This is the one place decision 46 reads words, and every read site -- the first look, the second look,
        the pre-answer hop's query and the call's fetch -- goes through it, so the text reader is handed what the
        latent reader would be handed, entry for entry. The words are read by id **after** the recall
        (`LatentMemory.words`: the told sentence, else a pasted line's words), so nothing about retrieval moves.
        An entry with neither -- told before the archive, a repeat of one, a composite, a self entry -- is the
        ``reconstructor``'s reconstruction (the latent reader's), one batched call for every such entry.

        ``text_words`` picks row A54b's arm. ``"archive"`` is the product. ``"reconstructions"`` reconstructs
        every entry (T-recon). The two mutants replace the words of the entries that had words and nothing else:
        ``"rotated"`` with words read over another memory (another episode), drawn by a seed of the entry's id
        and place from a bank this call then adds its own true words to -- before any other memory was read, a
        fixed sentence, counted; ``"next-id"`` with the words of the next live entry by id in the same memory,
        cyclic."""
        flat = [r for row in rows for r in row]
        mode = self.text_words
        held = ({} if mode == TEXT_RECONSTRUCTIONS or not flat
                else self.memory.words([r.entry_id for r in flat]))
        said = [held.get(r.entry_id) for r in flat]
        kinds = [READ_RECONSTRUCTED if text is None else READ_WORDS for text in said]
        need = [j for j, text in enumerate(said) if text is None]
        if need:
            rec = self.reconstructor
            latents = [flat[j].latents for j in need]
            batch = getattr(rec, "reconstruct_batch", None)
            made = list(batch(latents)) if callable(batch) else [rec.reconstruct(z) for z in latents]
            for j, text in zip(need, made):
                said[j] = text
        fell = 0
        if mode == TEXT_NEXT_ID:
            every = {i: text for i, text in self.memory.words().items() if text is not None}
            order = sorted(every)
            for j, r in enumerate(flat):
                if kinds[j] == READ_WORDS and len(order) > 1:
                    after = next((i for i in order if i > r.entry_id), order[0])
                    said[j], kinds[j] = every[after], READ_NEXT_ID
        elif mode == TEXT_ROTATED:
            others = [text for epoch, text in self._words_bank if epoch != self._memory_epoch]
            place = [j for row in rows for j in range(len(row))]
            truth = []
            for j, r in enumerate(flat):
                if kinds[j] != READ_WORDS:
                    continue
                truth.append(said[j])
                if others:
                    seed = int(hashlib.sha256(f"rotated|{r.entry_id}|{place[j]}".encode()).hexdigest()[:8], 16)
                    said[j], kinds[j] = others[seed % len(others)], READ_ROTATED
                else:
                    said[j], kinds[j] = ROTATED_NONE_TEXT, READ_ROTATED_NONE
                    fell += 1
            self._words_bank.extend((self._memory_epoch, text) for text in truth)
        out_words, out_kinds, at = [], [], 0
        for row in rows:
            out_words.append(said[at:at + len(row)])
            out_kinds.append(kinds[at:at + len(row)])
            at += len(row)
        return out_words, out_kinds, fell

    def _text_record(self, words: list[str], kinds: list[str]) -> dict:
        """``Answer.text_read`` for one look the text reader read."""
        return {"form": READER_TEXT, "reads": self.text_reads, "words_from": self.text_words,
                "checks": self.checks_read, "words": list(words), "as": list(kinds)}

    def _read_text(self, questions: list[str], words: list[list[str]], *, max_new_tokens: int | None = None,
                   abstain_threshold: float | None = None) -> tuple[list[str], list[float | None]]:
        """The text reader over words, with each answer's ``p_abstain`` (decision 46): `read_scored`'s rules."""
        return self._scored_by(self.text_reader, questions, words, max_new_tokens=max_new_tokens,
                               abstain_threshold=abstain_threshold)

    def read_words(self, questions: list[str], texts: list[list[str]], *,
                   max_new_tokens: int | None = None) -> list[str]:
        """The text reader over words a caller hands it, with no recall (decision 46's floors and ceilings:
        nothing, a shuffled recall's words, the gold lines). Refused at ``reader_form="latents"``, where there is
        no text reader."""
        if not self._reads_text:
            raise ValueError("read_words is the text reader's, and this Mind reads latents (reader_form='latents')")
        if len(texts) != len(questions):
            raise ValueError(f"{len(questions)} questions and {len(texts)} word lists")
        return self._read_text(questions, [[str(t) for t in one] for one in texts], max_new_tokens=max_new_tokens)[0]

    def answer_from_texts(self, questions: list[str], texts: list[list[str]], *,
                          history: list | None = None) -> list[Answer]:
        """The bridge answering from words it was handed: **row A14's ceiling** and nothing else.

        No recall, no reconstruction, no memory -- the gold told lines go straight to the same
        model that answers the bridge arm, so the difference between the two numbers is exactly
        what the vector round trip costs (decision 16: "a reconstruction error propagates to the
        answer, which is why the gold-text arm is the ceiling"). The ``Answer`` says so: its
        ``recalled`` is empty and its ``hops`` is 0, which no asked question ever reports.

        It needs a bridge and not this ``Mind``'s ``answerer``, so the ceiling can be read off a
        system whose default arm is the reader. It is **not** gated by ``bridge_gate`` either:
        there is no recall here for the reader to have refused, and a ceiling that answered only
        what the reader would have answered would bound the reader and not the round trip.
        """
        self._answerer(BRIDGE)
        questions = [str(q) for q in questions]
        if not questions:
            return []
        if len(texts) != len(questions):
            raise ValueError(f"{len(questions)} questions and {len(texts)} text lists")
        given = [[str(t) for t in one] for one in texts]
        got = self.bridge.answer_many(questions, given, [history or () for _ in questions])
        return [Answer(text=a.text, recalled=[], abstained=a.abstained, seconds=a.seconds, question=q,
                       hops=0, reconstructed=one, answerer=BRIDGE, bridge_raw=a.raw_text,
                       bridge_grounding=a.grounding_score, bridge_replaced=a.replaced)
                for q, one, a in zip(questions, given, got)]

    def ask_closed_book(self, questions: list[str], *, adapter: bool = True,
                        max_new_tokens: int | None = None) -> list[Answer]:
        """**Row A18: the questions with the memory switched off entirely.**

        A method of its own and not an argument to ``ask_many``, because a closed-book number
        must be impossible to produce by accident. Nothing in this one reaches the memory: the
        encoder is never asked for a key, ``look`` is never called, no entry is read and none
        could be -- the reader runs with the memory inert, so even a question whose entries were
        somehow in hand would be answered without them (`reader.MindReader.answer_closed_book`).
        ``n_asked`` does not move either: these are not asks of the memory and a rate over them
        would be a rate over a different denominator.

        ``adapter=True`` is the row: the published base model under the **consolidation adapter**
        alone, so an answer here was either learned at some sleep or was in the base model
        already. ``adapter=False`` is the row's floor: the same question, the same prompt, the
        same decode, every adapter off. The two are one call apart, which is what makes the floor
        a bound on this number and not on a different one.

        Asked of a system that is not consolidating into weights, it raises: a closed-book number
        from a reader with no adapter would be the base model's, reported under row A18's name.
        """
        if not (self.consolidate_weights or self.edit_weights):
            raise TypeError("ask_closed_book is row A18 and this Mind is not consolidating into weights: build it "
                            "with consolidate_weights=True. Answering anyway would report the base model's own "
                            "knowledge as what sleep taught it")
        questions = [str(q) for q in questions]
        if not questions:
            return []
        t0 = time.perf_counter()
        said = self.reader.answer_closed_book(
            questions, adapter=bool(adapter),
            max_new_tokens=self.max_new_tokens if max_new_tokens is None else int(max_new_tokens))
        seconds = (time.perf_counter() - t0) / len(questions)
        return [Answer(text=text, recalled=[], abstained=is_abstention(text), seconds=seconds, question=q,
                       hops=0, closed_book=CLOSED_BOOK_WEIGHTS if adapter else CLOSED_BOOK_BASE)
                for q, text in zip(questions, said)]

    # ----- conversation, the third route (decision 18) --------------------------------------------

    @staticmethod
    def route(text: str, gate_verdict: str | None = None) -> str:
        """`system.route`: which of ``tell``, ``ask`` and ``chat`` a line is.

        A static method and not an instance one because it reads nothing but the words -- the
        routing is a rule, not a state -- and it is here as well as at module level because a
        caller holding a ``Mind`` looks for it here first.
        """
        return route(text, gate_verdict)

    def attach_tools(self, **kwargs):
        """Give this ``Mind`` the six tools of row A17 and return the `tools.ToolBox`.

        A method and not a constructor argument because a box runs *over* a ``Mind`` and cannot be
        built before there is one; ``kwargs`` are the box's own (``clock``, ``k``). Attaching them
        changes exactly one route: `converse` passes them to the bridge, and every other path --
        `ask`, `tell`, sleep, the acceptance suite -- is the code it was, which is what keeps A17's
        floor arm (the same script with no tools) a floor of this system and not of another one.
        """
        from .tools import ToolBox  # no torch, but the chat route is the only caller

        if self._reads_text:
            raise ValueError("reader_form='text' is refused beside tools (decision 46): the tools' recall answers were "
                             "never measured with a text reader")
        if self.clarify_chat == CLARIFY_CHAT_TOOL:
            raise ValueError("clarify_chat='tool' offers the chat route ask_user alone, as pre-registered (row "
                             "A40 v2-requests); row A17's six tools beside it would be another experiment")
        if getattr(self, "answer_tells", ANSWER_TELLS_OFF) != ANSWER_TELLS_OFF and kwargs.get("protocol") is None:
            # Row A45's box (``protocol``) may: `_answer_told` asks the continuation without tools.
            raise ValueError("answer_tells continues a told turn on the chat route (row A43), and a remember call "
                             "there would be a write the told turn did not make: no tools beside it")
        if getattr(self, "doc_refs", False):
            # Row A52: a reading task is asked with no system message, and a toolbox's schemas are written into one.
            raise ValueError("doc_refs asks a question about a document with no system message, and a toolbox's "
                             "schemas are written into one: the two were never measured together")
        if getattr(kwargs.get("protocol"), "gated", False) and self.clarify:
            # Row A45 v2: a taken message goes to `_whole_turn`, which with clarify on may put a question back in place
            # of the tool call the gate took it for. The two were never measured together.
            raise ValueError("a gated toolbox (row A45 v2) and clarify were never measured together: with clarify on, "
                             "a message the gate takes may be answered with a question instead of a call")
        self.tools = ToolBox(self, **kwargs)
        return self.tools

    def converse(self, text: str, history: list | None = None, *, k: int | None = None,
                 touch: bool = True, min_sim: float | None = None, stream=None, toolbox=None,
                 exclude: frozenset | None = None, plain_when_empty: bool = False,
                 offer_tools: bool = True, no_system_when_empty: bool = False, about_docs: bool = False) -> Answer:
        """Reply to a turn that is neither a fact to keep nor a question about what was kept.

        A greeting, a request, a task: "hello", "can you help me?", "write a short note about my
        cat", "summarise what you know about my brother". Decision 18 of
        `docs/plan/endgame.md` (2026-09-20), from the user's first session, where the first of
        those was routed as a fact and refused by the write gate and the second as a memory
        question and refused by the reader.

        **Retrieval is `ask`'s, exactly**: the same encoder call, the same ``k``, the same floors,
        the same rounds, the same reserved slot for what was inferred (row A11) and the same
        recency collapse in front of the model (row A14). What differs is everything after the
        recall:

        * the bridge is asked as a **plain assistant** (`bridge.build_chat_messages`): do the
          thing, use the memories when they bear on it, and state nothing as a memory that is not
          in the list;
        * **no reader gate.** ``bridge_gate`` decides whether a question about the memory is
          answered at all, and the reader's refusal is the signal it decides on; the reader has
          no opinion about "write me a note", and a gate here would refuse the route's whole
          point (that 0.34 s "I don't know." is what it looks like);
        * **no grounding replacement.** A task answer is not a memory claim: three invented names
          for a grey cat are the answer. ``Answer.from_memory`` labels the reply instead -- True
          when its words came out of the entries, False when it recalled something and used none
          of it, None when it recalled nothing.

        **The memory is never written here.** Nothing is observed, no gate runs, no sentence is
        stored; the recall touches the entries it read, exactly as `ask` does, because being read
        to answer something is a consolidation route and a chat turn reads them for real.

        **The one exception is a ``remember`` call, and it is not an exception to that rule but
        the reason for it** (row A17, decision 25). With a toolbox attached (`attach_tools`) the
        model may call the six tools while it answers; ``remember`` writes through `tell`, so the
        gate applies and its verdict goes back to the model, and nothing else in this method or in
        `bridge.TextBridge._chat_with_tools` touches the store. That is what the row's second bar
        -- "no memory written by a task turn without a ``remember`` call" -- is a property of
        rather than a hope about: there is no other way in.

        A bridge is required. A ``Mind`` with no bridge cannot converse at all -- the reader
        answers with a span or a refusal -- and falling back to it would turn every greeting into
        "I don't know."

        ``stream`` (row A39, None by default) is a sink the reply is handed to in pieces as it is
        decoded (`bridge.TextBridge.chat_many`). It changes when the words are shown and nothing
        about the recall; None calls the bridge exactly as before.

        ``toolbox`` (row A40 v2-requests, None by default) is the box this one turn is offered in
        place of `attach_tools`' -- `clarify.AskUserBox`, from `converse_or_ask`. None offers what
        the turn always was offered.

        ``exclude`` (row A43's amendment, None by default) is told entry ids left out of what is
        recalled and shown: the entries the same turn just wrote, which are the message itself and
        already in front of the model as the user's words. Shown back as a memory, a just-told
        "I've started keeping bees" was answered "I've started keeping bees" (A43 dev, 6 of 12
        misses). It filters the told recall only; the self slot's ids are another store's.

        ``plain_when_empty`` (row A43 v2, False by default) asks this one call with the plain chat
        prompt when nothing is left to show (`bridge.TextBridge.chat_many`'s keyword of that name, which
        reads exactly what "Memories: none." would have been printed for), whatever the bridge's own
        setting. False calls the bridge exactly as before.

        With ``paste_mode`` on (row A42 v2) a recalled pasted entry is shown as its words or its paste's
        document (`_paste_words`), one paste's entries do not collapse each other, and ``Answer.paste``
        records what was shown. Off, this is the method it was.

        ``offer_tools`` (row A45, True by default) False asks this one call with no toolbox at all, whatever
        is attached: row A43's continuation of a told turn beside row A45's box. True offers what the turn
        always was offered.

        ``no_system_when_empty`` (row A38 step 8, False by default) asks this one call with no system message
        when nothing is left to show (`bridge.TextBridge.chat_many`'s keyword of that name); `turn_detail` asks
        it of a task turn with ``no_system_on_tasks`` on. False calls the bridge exactly as before.

        With ``paste_ask`` on (row A50b) and a paste's document view among what is shown (`_paste_reading`), the
        call is a reading task: the documents and the message as the user's turn (`paste_ask_text`), asked through
        the bridge's own no-entries, no-system path (A38 step 8's), whatever ``no_system_when_empty`` and
        ``plain_when_empty`` say. Every other shown entry is left out of it; ``reconstructed`` is the documents,
        all the model was shown, and ``from_memory`` is None, since the bridge was handed no entries to label the
        reply against. A call that shows no document is asked exactly as with the setting off.

        Row A52, inside a turn with a card in the store: every document view is headed by its card line and today's
        date (slice 1), and a note is shown inside its document's view (slice 3); what the recall hit and the view
        opened is recorded for the focus (slice 2). ``about_docs`` (True only from the calls that answer the person's
        message, `_routed_turn` and `_whole_turn`) asks the call as a reading task when the turn resolves to a document
        -- its reference, or a question about the focused document on top of this recall (`_focus_reads`,
        `_doc_reading`) -- and adds the listing of what was pasted when the turn named a document and none matched.
        Every other call is asked as the shipped line asks it. ``Answer.paste`` records it under ``read`` and
        ``listing``.
        """
        if self.bridge is None:
            raise TypeError("converse needs a bridge: the third route is an instruct model answering as a plain "
                            "assistant (Mind.load(bridge_lm=...) or a TextBridge passed to the constructor). The "
                            "latent reader answers with a span or a refusal and cannot hold a conversation, so a "
                            "fall-back to it would answer every greeting with 'I don't know.'")
        t0 = time.perf_counter()
        text = str(text)
        key = self.encoder.encode([text], as_query=True)[0].key
        looked, _, _ = self.look_many([text], [key], k=k, touch=touch, min_sim=min_sim)
        recalls, via = looked[0]
        if exclude:
            recalls = [r for r in recalls if r.entry_id not in exclude]
            via = {i: v for i, v in via.items() if i not in exclude}
        shown, dropped = recalls, None
        pastes = getattr(self, "paste_mode", None) is not None
        if recalls and self.bridge_collapse:
            # Row A42 v2: with a paste mode on, one paste's entries never collapse each other (and row A52's notes
            # are in their document's group, `_apart`).
            shown, gone = (self.collapse(recalls, apart=self._apart(recalls)) if pastes else self.collapse(recalls))
            dropped = sorted(gone)
        extra: dict = {}
        if self.said is not None and self.self_recall != SELF_RECALL_NEVER:
            # Row A33: one self slot while there is room, after the collapse (which is a rule
            # about told entries) and newest, so "and the second one you suggested?" reads it.
            (shown, extra), = self._with_self_slot([(shown, {})], [key], touch=touch, min_sim=min_sim)
            recalls = recalls + [r for r in shown if r.entry_id in extra]
            via = {**via, **extra}
        paste_view = None
        if pastes:
            # Row A42 v2: a pasted entry as its words or its paste's document, everything else as below. The
            # question's key goes only to row A50's budgeted view (``paste_budget``); off, the call is as it was.
            budgeted = {"key": key} if getattr(self, "paste_budget", None) is not None else {}
            # Row A52: a note this turn wrote is left out of its document's view, as A43 leaves out its entries.
            hidden = {"hide": exclude} if exclude and self._cards() is not None else {}
            shown, said, paste_view = self._paste_words(shown, extra, **budgeted, **hidden)
        elif getattr(self, "self_chat", SELF_CHAT_RECONSTRUCT) == SELF_CHAT_VERBATIM:
            # Row A33 v5: the self slot is its stored words, marked; told entries are reconstructed
            # as on the line below, in one batch (`_chat_words`).
            shown, said = self._chat_words(shown, extra)
        else:
            said = self._reconstruct([r.latents for r in shown])
        box = (self.tools if toolbox is None else toolbox) if offer_tools else None
        reading = self._paste_reading(text, said, paste_view, box)
        # Row A52 slice 2: inside a turn with a card in the store, what this call saw, and a reading task or a listing
        # when the turn is about a document (`_doc_call`); None everywhere else, and the call is the one it was.
        doc_call = (self._doc_call(text, key, recalls, said, paste_view, about_docs)
                    if reading is None and self._docs_live() else None)
        if doc_call is not None and doc_call[0] == "listing":
            said = [*said, doc_call[1]]
        if reading is None and doc_call is not None and doc_call[0] == "read":
            reading = doc_call[1]
        if reading is not None:
            # Row A50b: a reading task, through the bridge's no-entries, no-system path; the documents are all the
            # model is shown. Row A52's reading task goes the same way.
            asked, said = reading
            reply = self.bridge.chat_many([asked], [[]], [history or ()],
                                          **({} if stream is None else {"stream": stream}),
                                          no_system_when_empty=True)[0]
        else:
            if getattr(self, "chat_notes", CHAT_NOTES_LATENT) == CHAT_NOTES_SIMPLE:
                said = self._simple_notes(text, shown, said, extra, paste_view)
            reply = self.bridge.chat_many([text], [list(zip(said, range(1, len(said) + 1)))],
                                          [history or ()], toolbox=box,
                                          **({} if stream is None else {"stream": stream}),
                                          **({"plain_when_empty": True} if plain_when_empty else {}),
                                          **({"no_system_when_empty": True} if no_system_when_empty else {}))[0]
        self.n_conversed += 1
        return Answer(text=reply.text, recalled=recalls, abstained=reply.abstained,
                      seconds=time.perf_counter() - t0, question=text, hops=self.hops, via=via,
                      reconstructed=said, answerer=BRIDGE, route=CHAT, from_memory=reply.from_memory,
                      bridge_collapsed=dropped, tool_calls=reply.tool_calls, paste=paste_view)

    def explain(self, question: str, *, k: int | None = None,
                hops: int | str | None = None) -> list[tuple[Recall, str, str]]:
        """Each recalled entry, what the reader makes of its latents, and which round found it.

        The memory stores no text, so this reconstruction is the only view of what it holds: a
        wrong answer with the right entry recalled is a reading failure, and the same answer
        with an entry about something else is a retrieval failure. At ``answerer="bridge"`` it
        is more than a view: these exact strings are what the bridge was shown (row A14), so
        ``/why`` after a wrong bridge answer separates a bad reconstruction from a bad reading
        of a good one -- unless the reader's gate refused the question, in which case the bridge
        was shown nothing and these are a view again. This does not ask, so it cannot know which:
        the answer does (``Answer.bridge_gated``) and `scripts/chat.py` prints it beside these
        rows.

        A row the recency collapse would keep out says so and says by what: ``collapsed by #<id>,
        newer on the same topic (cos ... >= topic_sim ...)`` (``bridge_collapse``, row A14). Every
        recalled entry is still listed and still reconstructed here -- this is the view of the
        memory, and an entry that was dropped is exactly the one a reader of a stale answer needs
        to see -- but the mark says it was not in front of the model. It is shown only where it
        would actually run: at ``answerer="bridge"`` with the rule on.

        The third field is ``hop 1``,
        ``hop 2 via #<id>``, ``hop 2 via query, <which> look`` or ``composite slot``, which is the
        difference between the question having found something, a bridge having found it, the
        reader having asked for it (row A12) and it having been read in a slot no told entry was
        competing for (row A11); and it says ``inferred from #a + #b`` when the entry is one the
        system wrote itself -- so an answer that came out of a conclusion can never be read as an
        answer that came out of something it was told. ``touch=False`` -- looking at a memory is
        not using it, and retrieval use is a consolidation route.

        The emitted query's entries name **which look** brought them, because at
        ``hop_when="second_look"`` they arrive on a look a question only reaches by having been
        refused. This looks where the hop runs: at that setting, with the second look on, that is
        the second look, and the label says so rather than letting a reader take it for the
        context the first look read. Where the hop never runs (``hop_runs``) nothing is marked and
        no query is emitted -- what an ask would do, not a demonstration of a mechanism that is
        switched off.
        """
        rounds = self.hops if hops is None else parse_hops(hops)
        again = rounds == LEARNED and self.hop_when != ALWAYS and self.second_look
        enc = self.encoder.encode([question], as_query=True)[0]
        recalls, via = self.look(enc.key, k=k, hops=hops, touch=False, question=question, again=again)
        if not recalls:
            return []
        texts = self._reconstruct([r.latents for r in recalls])
        gone = self.collapse(recalls)[1] if self.answerer == BRIDGE and self.bridge_collapse else {}
        out = []
        for r, text in zip(recalls, texts):
            came = via.get(r.entry_id)
            where = ("hop 1" if came is None else
                     "composite slot" if came == VIA_COMPOSITE else
                     f"hop 2 via query, {'second' if again else 'first'} look" if came == VIA_QUERY else
                     f"hop 2 via #{came}")
            parents = (self.memory.entry(r.entry_id) or {}).get("parents")
            if parents:
                where += f", inferred from #{parents[0]} + #{parents[1]}"
            if r.entry_id in gone:
                by, sim = gone[r.entry_id]
                where += (f", collapsed by #{by}, newer on the same topic "
                          f"(cos {sim:.3f} >= topic_sim {self.memory.config.topic_sim})")
            out.append((r, text, where))
        return out

    # ----- a chat turn -------------------------------------------------------------------------

    def turn(self, text: str, *, history: list | None = None, assistant: bool = False) -> str:
        """One turn of a conversation: questions are asked, statements told, and a mixed input
        is split and routed sentence by sentence in the order it was written."""
        return self.turn_detail(text, history=history, assistant=assistant)[0]

    def turn_detail(self, text: str, *, history: list | None = None, assistant: bool = False,
                    stream=None) -> tuple[str, list[Answer], list[str]]:
        """`turn`, with the ``Answer`` behind every model call of it and the route each sentence
        took.

        The reply is a string because that is what a conversation is; a transcript that wants to
        report how close an answer came to being a refusal needs the ``Answer``, and asking twice
        to get it would be a second forward pass per turn. ``routes`` is one of ``"tell"``,
        ``"ask"`` and ``"chat"`` per sentence, in order, because a turn's route is what a reader
        of a transcript needs to know first and it cannot be inferred from the reply.

        ``history`` is the conversation so far, ``(user, assistant)`` pairs, and reaches only the
        bridge (row A14). A turn that tells rather than asks still calls no model of any kind:
        being told something is an encode and a write, which is what keeps a statement turn fast
        (`docs/log/a9-metrics-gist3-rerun.json`) and is not changed by who answers.

        ``assistant`` is decision 18's third route (2026-09-20) and is **off by default**, so
        every run before it -- rows A9 and A14, and anything that calls ``turn`` -- routes by
        `is_question` exactly as it did: a question is asked, everything else is told. On, the
        line goes through `route`, and a sentence the rules send to ``chat``, or one they sent to
        ``tell`` that the **write gate then refused**, is answered by the bridge as conversation
        (`converse`) instead of being met with "I did not keep that." It needs a bridge, for the
        reason `converse` gives.

        A mixed turn is still routed sentence by sentence and is still one reply: the replies
        that a model produced, joined, or the memory's acknowledgement when none did.

        With self-memory on (row A33) this is the one caller of `remember_reply`: the reply a
        model produced is written to the self store as one entry, with the whole line, and a
        question `about_self` fires on is asked even where `route` would have chatted.

        With ``tell_voice`` on (row A34) a turn that only told is acknowledged by the bridge
        (`_voice`), and that is the one model call a tell turn makes. Whatever the voice,
        ``last_turn["writes"]`` is every write this turn made -- the unit, the action, the outcome,
        the route it ended on and, voiced, the old value -- and ``last_turn["ack"]`` what the
        acknowledgement was given and whether it was used.

        ``stream`` (row A39, None by default) is a sink for the reply as it is made: a chat
        sentence's words as the bridge decodes them (`converse`), an asked sentence's answer whole
        once it is known, and the one space the join puts between two of them. What the sink
        received on a turn that a model answered is therefore exactly the returned reply; on a
        turn that only told, it received nothing and the reply is printed as it always was. None
        changes nothing: every route is called as before.

        With ``whole_turn`` on (row A41) and ``assistant=True`` the message is read first
        (`whole_turn_plan`, recorded as ``last_turn["whole_turn"]``). A task is `_whole_turn`: its
        tellable statements told, then one chat reply to the whole message, and ``routes`` is one
        ``"tell"`` per statement told and one ``"chat"``. Otherwise the pieces are routed as below,
        a question that points back to the user's statement going to ask. Under ``whole_turn_rule``
        "v2" the pieces are `casual_pieces` and the plan is `whole_turn_plan_v2`, whose ``routes``
        are the pieces' routes when the message is not whole; under "v3" they are `casual_pieces_v3`
        and `whole_turn_plan_v3`, and every other line runs as under "v2". Under "v1.1" the pieces
        are v1's and the plan is `whole_turn_plan_v11` (v1's, unless its detector reads a request
        whole), and every other line runs as under "v1"; under "v1.2" likewise with
        `whole_turn_plan_v12` (v1.1's, unless its shapes read a cue or an imperative whole); under
        "L1" likewise with `whole_turn_plan_l1` (v1.2's, unless the head scores a message v1.2 leaves
        to its pieces at or above its cut, `_whole_turn_plan_l1`).

        With ``answer_tells`` on (row A43) and ``assistant=True``, a turn that only told -- every piece
        to tell and at least one write -- is answered after its acknowledgement (`_answer_told`): the
        reply is the acknowledgement, a space and the chat route's answer to the whole message, the
        sink is sent the acknowledgement first, ``answers`` holds that one chat answer and ``routes``
        gains one ``"chat"``. Every write is made above, before it, exactly as with the setting off.

        With ``paste_mode`` on (row A42 v2) and ``assistant=True``, a piece routed to ask whose recall hits
        a pasted entry (`_paste_hit`) is answered on the chat route instead, its route is ``"chat"`` and
        its answer's ``paste["rerouted"]`` is True. A memory with no paste in it is never even looked at.

        With ``no_system_on_tasks`` on (row A38 step 8) the turn is read once more after the plan
        (`task_turn`, recorded as ``last_turn["task_turn"]``): a task read whole, or a one-sentence
        request, has its one chat call asked with no system message when it shows nothing. Every other
        call of the turn, and every other turn, is asked as before. Under "impersonal" (row A38 step 9)
        the message is read by `about_the_user` too (``last_turn["about_user"]``), and a task about the
        user is asked as with the setting off. Under "impersonal-wide" (row A38 step 9c) a task the plan
        reads no handed-over shape in is read by `about_the_users_people` as well
        (``last_turn["about_users_people"]``), and one naming the user's own people is asked as off too.

        With a gated toolbox attached (row A45 v2, `tools.ToolProtocol.gated`) and ``assistant=True``, the box's gate
        reads the whole message before routing (`_tool_head_route`). A message it takes is answered on the chat route
        whole with the tools offered and the call's opening prefilled, as A45 v1's amendment sends one; every other
        message is routed and asked by `_routed_turn` with no toolbox at all, so it is the tool-less `Mind`'s turn
        byte for byte, step 9's bare task turns included (``no_system_on_tasks`` is read, as a `Mind` without tools
        reads it). ``last_turn["tool_head"]`` records the gate's reading either way.

        With ``trace`` on (row A55, design §5.1; off by default) the turn is also written down for the failure ladder,
        as ``last_turn["trace"]`` (`TurnTrace`): each piece's route and the plan's reading of it, every write with its
        store, every sleep and retirement the turn made, and per answer each look and each check. It only reads, so
        the reply, the routes, the answers, the writes and both stores are what they are with it off.
        """
        if not getattr(self, "trace", False) or getattr(self, "_turn_trace", None) is not None:
            return self._turn_detail(text, history=history, assistant=assistant, stream=stream)
        trace = self._turn_trace = TurnTrace(self)
        trace.hook()
        try:
            got = self._turn_detail(text, history=history, assistant=assistant, stream=stream)
        finally:
            trace.unhook()
            self._turn_trace = None
        self.last_turn["trace"] = trace.record(got[1])
        return got

    def _turn_detail(self, text: str, *, history: list | None = None, assistant: bool = False,
                     stream=None) -> tuple[str, list[Answer], list[str]]:
        """`turn_detail`'s body: the turn itself, traced or not."""
        # Row A34: every write this turn made (`_routed_turn` appends to this list, and keeps the voice's old values).
        writes: list[dict] = []
        self.last_turn = {"writes": writes, "ack": None}
        if getattr(self.tools, "fixes", False):
            # Row A45: ``forget`` leaves out the entries this turn creates and no others
            # (`tools.created_this_turn`); every id the counter issues from here on is this turn's.
            self.last_turn["ids_from"] = self.memory._next_id
        if getattr(self, "wall_clock", False):
            # Row A52: this turn's ticks are dated at its start, in both stores (`LatentMemory.mark_wall`).
            when = self._now().timestamp()
            self.memory.mark_wall(when)
            if self.said is not None:
                self.said.mark_wall(when)
        if getattr(self, "doc_refs", False):
            # Row A52 slice 2: the turn's record, the focus's lapses and the turn's reference (`_doc_turn_start`).
            self._doc_turn_start(text)
        if self.clarify:
            # Row A40: every signal read this turn, fired or not, and what became of a pending
            # question. A turn answering one is the reply to it (`_fold_back`), unless it is a new
            # question, which drops the old one.
            self.last_turn["clarify"] = []
            if self.pending is not None:
                folded = self._fold_back(text, history=history, assistant=assistant, stream=stream)
                if folded is not None:
                    return folded
        pieces = split_sentences(text)
        casual = self.whole_turn and assistant and self.whole_turn_rule in (WHOLE_TURN_V2, WHOLE_TURN_V3)
        v3 = casual and self.whole_turn_rule == WHOLE_TURN_V3
        if casual:
            # Row A41 v2 (and v3, by its own cut): a run-on is cut into its pieces before any is routed.
            pieces = (casual_pieces_v3 if v3 else casual_pieces)(pieces)
        wheres = [self._piece_route(sentence, history, assistant) for sentence in pieces]
        plan = None
        if self.whole_turn and assistant:
            # Row A41 v1.1 reads v1's pieces and returns v1's plan unless its detector fires, so every
            # line below runs for it as for v1; v1.2 returns v1.1's unless its shapes fire, and L1
            # v1.2's unless its head does.
            plan = (whole_turn_plan_v3 if v3 else whole_turn_plan_v2 if casual
                    else whole_turn_plan_v11 if self.whole_turn_rule == WHOLE_TURN_V11
                    else whole_turn_plan_v12 if self.whole_turn_rule == WHOLE_TURN_V12
                    else whole_turn_plan_v13 if self.whole_turn_rule == WHOLE_TURN_V13
                    else whole_turn_plan_v14 if self.whole_turn_rule == WHOLE_TURN_V14
                    else self._whole_turn_plan_l1 if self.whole_turn_rule == WHOLE_TURN_L1
                    else whole_turn_plan)(text, pieces, wheres)
        box = self.tools
        if assistant and box is not None and getattr(box, "gated", False):
            # Row A45 v2 (pre-registered 2026-10-05): the offer is gated. The gate reads the message before it is
            # routed; a message it takes is answered whole with the tools offered and the call's opening prefilled.
            taken = self._tool_head_route(text, pieces, wheres, plan)
            if taken is not None:
                self.last_turn["whole_turn"] = taken
                try:
                    return self._whole_turn(text, pieces, taken, history=history, stream=stream)
                finally:
                    box.prefill = False
            # Not taken: the rest of the turn is the tool-less Mind's, every path that reads ``self.tools`` reading
            # None -- the step 8 and 9 reading below, the chat calls, the told turn's continuation -- and the box back
            # on the Mind however the turn ends.
            self.tools = None
            try:
                return self._routed_turn(text, pieces, wheres, plan, casual=casual, history=history,
                                         assistant=assistant, stream=stream)
            finally:
                self.tools = box
        got = self._routed_turn(text, pieces, wheres, plan, casual=casual, history=history, assistant=assistant,
                                stream=stream)
        if getattr(self, "doc_refs", False):
            # Row A52 slice 2: the focus after the turn (`_doc_turn_end`). doc_refs refuses tools and clarify, so no
            # return above is reached with it on.
            self._doc_turn_end()
        return got

    def _routed_turn(self, text: str, pieces: list[str], wheres: list[str], plan: dict | None, *, casual: bool,
                     history, assistant: bool, stream) -> tuple[str, list[Answer], list[str]]:
        """`turn_detail` once the message is read (its pieces, their routes and the whole-turn plan): the task
        reading, A45's head, the whole turn or the pieces routed one by one, the self store and the reply. A
        method of its own so a gated toolbox (row A45 v2) can run it with no toolbox attached; called with the box
        attached it is the code `turn_detail` always ran, moved and not changed."""
        replies: list[str] = []
        actions: list[str] = []
        answers: list[Answer] = []
        routes: list[str] = []
        # Row A34: every write this turn made, and, voiced, the old contents captured before each.
        voiced = self.tell_voice != TELL_VOICE_OFF
        writes: list[dict] = self.last_turn["writes"]
        olds: list[np.ndarray | None] = []
        # Row A38 step 8: a task turn's one chat call is asked with no system message when it shows nothing
        # (`task_turn`, read once here, before anything is asked). Off, or with tools attached, nothing is read.
        bare: dict = {}
        if getattr(self, "no_system_on_tasks", False) and self.tools is None:
            task = task_turn(text, pieces, wheres, plan)
            self.last_turn["task_turn"] = task
            if self.no_system_on_tasks == NO_SYSTEM_IMPERSONAL:
                # Row A38 step 9: a task about the user keeps step 6's prompt and its honesty rule.
                personal = about_the_user(text)
                self.last_turn["about_user"] = personal
                task = None if personal else task
            elif self.no_system_on_tasks == NO_SYSTEM_IMPERSONAL_WIDE:
                # Row A38 step 9c: so does a task naming the user's own people, pets or home without a first-person
                # word, unless the plan reads a handed-over shape in it (a word problem's "the kids" are its own).
                personal = about_the_user(text)
                shaped = bool(set((plan or {}).get("why") or ()) & set(WHOLE_SHAPES))
                people = not personal and not shaped and about_the_users_people(text)
                self.last_turn["about_user"] = personal
                self.last_turn["about_users_people"] = people
                task = None if personal or people else task
            bare = {"no_system_when_empty": True} if task else {}
        box = self.tools
        if assistant and box is not None and (getattr(box, "head", None) is not None
                                              or getattr(box, "route_next", False)):
            # Row A45 (amended 2026-10-04): the tool-necessity head reads the whole message before it is routed,
            # and a message it takes -- or the oracle's turn -- is answered by A41's whole-turn path, its
            # first-person statements still told. With no head and no oracle turn, nothing here runs.
            taken = self._tool_head_route(text, pieces, wheres, plan)
            if taken is not None:
                self.last_turn["whole_turn"] = taken
                try:
                    return self._whole_turn(text, pieces, taken, history=history, stream=stream)
                finally:
                    box.prefill = False
        # Row A55: the message as read, before the plan routes it (the trace's pieces); nothing with the trace off.
        tr = getattr(self, "_turn_trace", None)
        if tr is not None:
            tr.read(pieces, wheres, plan)
        if plan is not None:
            self.last_turn["whole_turn"] = plan
            if plan["whole"]:
                return self._whole_turn(text, pieces, plan, history=history, stream=stream,
                                        **({"no_system": True} if bare else {}))
            wheres = (list(plan["routes"]) if casual
                      else [ASK if i in plan["ask"] else where for i, where in enumerate(wheres)])
            if assistant and self.whole_turn_rule in (WHOLE_TURN_V13, WHOLE_TURN_V14):
                # Row A62 (v1.3): a chat-routed question v1.3 marked (`probe`) is promoted to the ask route when the
                # memory actually holds something for it (`_recall_probe_hit`, no touch). The text alone cannot tell a
                # memory question from a general-knowledge one, so the memory is the discriminator; a world question
                # asked of a store with nothing told recalls nothing and stays on the chat route. v1.4 also moves a
                # marked piece `route` read as told: a question misread as a fact (`whole_turn_plan_v14`).
                movable = (CHAT, TELL) if self.whole_turn_rule == WHOLE_TURN_V14 else (CHAT,)
                for i in plan.get("probe", ()):
                    if wheres[i] in movable and self._recall_probe_hit(pieces[i]):
                        wheres[i] = ASK
        segments = []
        # Row A55: which pieces each segment holds, for the trace (`TurnTrace.route`); read by nothing else.
        owners: list[list[int]] = []
        for i, (sentence, where) in enumerate(zip(pieces, wheres)):
            # Row A14 T1: away from "sentence", consecutive told sentences are told together, so
            # `tell_many` sees them as one line and can carry a cue into the fact after it. At
            # "sentence" every segment is one sentence, exactly as before.
            if (self.tell_unit != TELL_SENTENCE and where == TELL and segments and segments[-1][0] == TELL):
                segments[-1] = (TELL, f"{segments[-1][1]} {sentence}")
                owners[-1].append(i)
            else:
                segments.append((where, sentence))
                owners.append([i])
        # Row A52 slice 3: the documents this turn's notes went to, which the acknowledgement names.
        noted: list[str] = []
        for k, (where, sentence) in enumerate(segments):
            if where == TELL and getattr(self, "_note_rule", None) is not None and self._cards() is not None:
                # Row A52 slice 3: a told piece about a document is written as a note on it (`_note_for`, `_tell_note`)
                # instead of being offered to the write gate; one about nothing is told below, as it always was.
                doc, enc = self._note_for(sentence)
                if doc is not None:
                    told = self._tell_note(sentence, doc, enc)
                    self._record_writes(told, None, len(self.retirements), TELL, writes, olds)
                    actions.extend(w.action for w in told.writes)
                    routes.append(TELL)
                    noted.append(doc.title)
                    if tr is not None:
                        tr.route(owners[k], TELL, noted=True)
                    continue
            refused_here = False
            if where == TELL:
                # Row A34: what each write may overwrite is read before the write, or an update in
                # the fast buffer would leave nothing of the old value to say.
                before = self._ack_capture(sentence) if voiced else None
                since = len(self.retirements)
                told = self.tell_many([sentence])[0]
                said = [w.action for w in told.writes]
                # Decision 18's tie-break: the gate has already said this is not worth keeping,
                # so it is not a fact, and a turn that is not a fact is conversation. Voiced (row
                # A34) a refusal is acknowledged as one instead, so the tie-break does not run.
                refused = bool(said) and all(a == REJECTED for a in said)
                if casual:
                    # Row A41 v2 sent this piece to tell where `route` may not have ("what a week
                    # lol, my car broke down twice"), so the tie-break is the gate's alone.
                    where = CHAT if assistant and not voiced and refused else TELL
                else:
                    where = self.route(sentence, gate_verdict=REJECTED if refused else None) \
                        if assistant and not voiced else TELL
                self._record_writes(told, before, since, where, writes, olds)
                if where == TELL:
                    actions.extend(said)
                    routes.append(TELL)
                    if tr is not None:
                        tr.route(owners[k], TELL)
                    continue
                refused_here = True
            rerouted = False
            if where == ASK and assistant and getattr(self, "paste_mode", None) is not None \
                    and (self._doc_reroute(sentence) if self._docs_live() else self._paste_hit(sentence)):
                # Row A42 v2: a question whose recall hits a pasted entry is answered on the chat route,
                # where the paste is shown as written, and not by the reader's 24 tokens over latents. Row A52
                # slice 2 adds a turn whose reference resolved or named none, and a recall that hits a note.
                where, rerouted = CHAT, True
            # Row A52 slice 2: a chat call that answers the message may be a reading task (`converse`).
            docs_kw = {"about_docs": True} if getattr(self, "doc_refs", False) else {}
            if self.clarify:
                # Row A40, its own call so that off, the two branches below run as they were.
                answers.append(self._clarified(where, sentence, history, stream, lead_space=bool(replies)))
            elif stream is None:
                # Row A38 step 8's ``bare`` is set only on a one-sentence request, whose one chat call this is.
                answers.append(self.ask(sentence, history=history) if where == ASK
                               else self.converse(sentence, history=history, **bare, **docs_kw))
            else:
                # Row A39: the join's space first, then the reply -- decoded into the sink on the
                # chat route, and sent whole on the ask route, whose answer is 24 tokens and ends
                # in checks that may replace it.
                if replies:
                    stream(" ")
                if where == ASK:
                    answers.append(self.ask(sentence, history=history))
                    stream(answers[-1].said)
                else:
                    answers.append(self.converse(sentence, history=history, stream=stream, **bare, **docs_kw))
            if rerouted and answers[-1].paste is not None:
                answers[-1].paste["rerouted"] = True
            # ``said`` and not ``text``: at ``phrase=True`` the reply is the sentence the span
            # was written as, where the sentence kept the span, and the span everywhere else
            # (`Answer.said`). A scorer still reads ``text``. Row A40: a question put back to the
            # user is what the user is shown (``asked``, None unless it fired).
            replies.append(answers[-1].asked or answers[-1].said)
            routes.append(where)
            if tr is not None:
                tr.route(owners[k], where, answer=len(answers) - 1, rerouted=rerouted, refused=refused_here)
        if replies:
            if self.said is not None:
                # Row A33: one entry for the reply, never one per sentence, and never a refusal or
                # a tell's acknowledgement (neither is something it said about anything). Nor a
                # question put back (row A40): it says nothing about anything either.
                spoke = [a.said for a in answers if not a.abstained and str(a.said).strip() and a.asked is None]
                if spoke:
                    self.remember_reply(text, " ".join(spoke))
            return " ".join(replies), answers, routes
        fixed = fixed_ack(actions)
        if noted:
            # Row A52 slice 3: a turn that wrote notes says on which documents, so a wrong link is visible.
            from .docs import note_ack

            fixed = note_ack(noted)
        if self.answer_tells != ANSWER_TELLS_OFF and assistant and actions:
            # Row A43: every piece was told and something was written or refused. The acknowledgement
            # is the one the turn would have had (voiced or fixed), and it opens the reply.
            ack = self._voice(writes, olds, fixed) if voiced else fixed
            return self._answer_told(text, ack, routes, history=history, stream=stream, written=writes)
        if not voiced or not actions:
            return fixed, answers, routes
        # Row A34. Never to the self store: an acknowledgement is not something it said about
        # anything (row A33's rule, which returned above for every model reply).
        return self._voice(writes, olds, fixed), answers, routes

    def _piece_route(self, sentence: str, history, assistant: bool) -> str:
        """The route one piece of a turn takes on its own. A pure function of the words and the
        settings, so `turn_detail` reads every piece's before routing any (row A41 reads them all)."""
        # Off, the two routes and the rule that chose between them are what they were.
        where = self.route(sentence) if assistant else (ASK if is_question(sentence) else TELL)
        if self.clarify and assistant and where == TELL and self._request_to_chat(sentence, history):
            # Row A40: "Send the email." starts with a verb `is_request` does not list and would
            # be told to the memory; it is a request the chat route asks about instead.
            where = CHAT
        if (where == CHAT and self.said is not None and self.self_recall == SELF_RECALL_RULE
                and is_question(sentence) and not is_request(sentence) and self._about_self(sentence)):
            # Row A33: "what was the function you wrote called?" names nobody in the first
            # person and `route` sends it to conversation; with a self store it is a question
            # about the memory -- the self half of it -- and is asked.
            where = ASK
        return where

    def _whole_turn_plan_l1(self, text: str, pieces: list[str], wheres: list[str]) -> dict:
        """Row A41 L1: `whole_turn_plan_l1` read with this Mind's head (`_whole_turn_l1_score`) at the cut
        written in its file, a message the self route keeps left to it (`_whole_turn_l1_self_claims`)."""
        return whole_turn_plan_l1(text, pieces, wheres, score=self._whole_turn_l1_score,
                                  cut=float(self.whole_turn_head.meta["cut"]), claims=self._whole_turn_l1_self_claims)

    def _whole_turn_l1_self_claims(self, pieces: list[str], wheres: list[str], plan: dict) -> bool:
        """Row A41 L1, amended 2026-10-03: does the self route send a piece of this message to the self store?
        L1 never takes such a message. Asked only where L1 would otherwise read its head, cheapest first: with no
        self store, or a recall other than the rule (`ask_many`'s condition), nothing is claimed; a question
        `_piece_route` moved from chat to ask was claimed there, by `_about_self`, at no further cost; every other
        piece that will be asked goes to the self route's own decision, the call `ask_many` makes (`_self_routes`,
        whichever ``self_route`` is set: a word rule, the key head, or a forward at "v4").

        Amended again after the audit: each piece is put to the self route alone, as `turn_detail` asks it (`ask` is
        ``ask_many([piece])``), so at "v4" the claim is one unpadded forward of that question -- the decision its ask
        will make -- and never a row of a padded batch, which reads other numbers. When the message stays with its
        pieces the ask makes that forward again: sharing it would reach into routing v4's own code, so the claim's
        price is kept apart (``whole_turn_cost``: ``claim_checks`` pieces, ``claim_seconds``)."""
        if self.said is None or self.self_recall != SELF_RECALL_RULE:
            return False
        asked = [i for i, w in enumerate(wheres) if w == ASK or i in plan["ask"]]
        if any(wheres[i] == ASK and route(pieces[i]) == CHAT for i in asked):
            return True
        cost = self.whole_turn_cost
        for i in asked:
            t0 = time.perf_counter()
            claimed = bool(self._self_routes([pieces[i]])[0])
            cost["claim_checks"] += 1
            cost["claim_seconds"] += time.perf_counter() - t0
            if claimed:
                return True
        return False

    def _whole_turn_l1_score(self, text: str) -> float:
        """Row A41 L1: the head's score on one message, read off one adapters-off forward of the reader's
        own language model (`whole_turn_l1_features`). The message and the seconds it took are added to
        ``whole_turn_cost``, the price the row reports."""
        t0 = time.perf_counter()
        head = self.whole_turn_head
        got = float(head.predict(whole_turn_l1_features(self.reader.model, [str(text)], head))[0])
        self.whole_turn_cost["messages"] += 1
        self.whole_turn_cost["seconds"] += time.perf_counter() - t0
        return got

    def _tool_head_route(self, text: str, pieces: list[str], wheres: list[str], plan: dict | None) -> dict | None:
        """Row A45 (amended 2026-10-04): does the tool-necessity head take this message to the chat route whole?

        The head (``self.tools.head``) scores the whole message as typed, before routing (`bridge.ToolHead`: its
        feature is a function of the message alone). At or above its cut it fires, and the message is taken
        unless the self route claims it for the self store -- A41 L1's own rule and per-piece check
        (`_tool_head_claims`). A taken message gets the active rule's own whole-turn plan when that already reads it
        whole (``plan``), and otherwise a plan of its own that tells what A41 tells inside a whole message
        (`tellable_in_task`); either way the turn's first chat call is prefilled with the call's opening
        (``self.tools.prefill``). The oracle's turn (``self.tools.route_next``, taken once) is taken whatever the
        head and the self route say, and is not prefilled: its gold call is injected instead. None leaves the
        message to the rule's plan, as with no head. ``last_turn["tool_head"]`` records the reading.

        Row A45 v2's gate is read here the same way (`turn_detail`'s gated branch): G1, `bridge.CallMarginGate`, whose
        score is the model's own call margin, or G2, A45's head refitted; a message it does not take is then asked
        with no toolbox at all."""
        box = self.tools
        forced = bool(getattr(box, "route_next", False))
        box.route_next = False
        head = getattr(box, "head", None)
        record = {"score": None, "cut": None if head is None else float(head.cut), "fired": False,
                  "forced": forced, "claimed": None, "taken": False, "seconds": 0.0}
        self.last_turn["tool_head"] = record
        if head is not None:
            t0 = time.perf_counter()
            score = head.score(self.bridge, text)
            record["seconds"] = time.perf_counter() - t0
            record["score"] = None if score is None else float(score)
            record["fired"] = score is not None and float(score) >= float(head.cut)
            self.tool_head_cost["messages"] += 1
            self.tool_head_cost["seconds"] += record["seconds"]
        if not (record["fired"] or forced):
            return None
        whole = plan is not None and bool(plan["whole"])
        if not forced and not whole:
            record["claimed"] = self._tool_head_claims(pieces, wheres, plan if plan is not None else {"ask": []})
            if record["claimed"]:
                return None
        record["taken"] = True
        box.prefill = bool(record["fired"]) and not forced
        if whole:
            return plan
        tell = [i for i, (p, w) in enumerate(zip(pieces, wheres)) if tellable_in_task(p, w)]
        return {"whole": True, "why": [WHOLE_TOOL_HEAD], "tell": tell, "ask": [], "rule": TOOL_HEAD_ROUTE,
                "shape": None, "cue": None, "score": record["score"]}

    def _tool_head_claims(self, pieces: list[str], wheres: list[str], plan: dict) -> bool:
        """A41 L1's claim rule, its method unchanged (`_whole_turn_l1_self_claims`: each piece put to the self route
        alone, as `turn_detail` asks it), with its price kept in ``tool_head_cost`` for the length of the call."""
        saved = self.whole_turn_cost
        self.whole_turn_cost = self.tool_head_cost
        try:
            return self._whole_turn_l1_self_claims(pieces, wheres, plan)
        finally:
            self.whole_turn_cost = saved

    def _whole_turn(self, text: str, pieces: list[str], plan: dict, *, history,
                    stream, no_system: bool = False) -> tuple[str, list[Answer], list[str]]:
        """Row A41: one task, answered once on the chat route with the whole message.

        The statements `whole_turn_plan` keeps (``plan["tell"]``) are told first, through the write
        gate, so the reply's recall can read them; away from ``tell_unit="sentence"`` adjacent ones
        are told together, as `turn_detail` tells consecutive statements. A refused one is simply not
        kept: the turn is already conversation, so decision 18's tie-break has nothing to add, and
        no acknowledgement is voiced (row A34) because the reply is the chat route's. Then the whole
        message, as typed, goes to `converse` -- or `converse_or_ask` with ``clarify`` on (row A40)
        -- and the reply is written to the self store as one entry (row A33). ``no_system`` (row A38
        step 8, a task turn's) asks that call with no system message when it shows nothing."""
        units: list[str] = []
        last = None
        for i in plan["tell"]:
            if self.tell_unit != TELL_SENTENCE and units and last == i - 1:
                units[-1] = f"{units[-1]} {pieces[i]}"
            else:
                units.append(pieces[i])
            last = i
        tr = getattr(self, "_turn_trace", None)
        if tr is not None:
            # Row A55: the plan's statements are told, and every other piece is inside the one chat answer.
            tr.read(pieces, None, plan)
            told = set(plan["tell"])
            tr.route([i for i in range(len(pieces)) if i in told], TELL)
            tr.route([i for i in range(len(pieces)) if i not in told], CHAT, answer=0)
        routes: list[str] = []
        olds: list = []
        for unit in units:
            since = len(self.retirements)
            told = self.tell_many([unit])[0]
            self._record_writes(told, None, since, TELL, self.last_turn["writes"], olds)
            routes.append(TELL)
        whole = str(text).strip()
        if self.clarify:
            got = self._clarified(CHAT, whole, history, stream, lead_space=False)
        else:
            got = self.converse(whole, history=history, **({} if stream is None else {"stream": stream}),
                                **({"no_system_when_empty": True} if no_system else {}),
                                # Row A52 slice 2: the task's one call may be a reading task (`converse`).
                                **({"about_docs": True} if getattr(self, "doc_refs", False) else {}))
        routes.append(CHAT)
        if (self.said is not None and not got.abstained and str(got.said).strip() and got.asked is None):
            self.remember_reply(text, got.said)
        return got.asked or got.said, [got], routes

    def _answer_told(self, text: str, ack: str, routes: list[str], *, history,
                     stream, written=()) -> tuple[str, list[Answer], list[str]]:
        """Row A43: a turn every piece of which was told, answered after its acknowledgement.

        ``ack`` is what the turn says with the row off -- `fixed_ack`'s string, or the voiced one (row
        A34) -- and it opens the reply: a sink is sent it first, before any model call, so a stream
        shows it at once. Then the whole message, as typed, goes to `converse`, the chat route, with
        this turn's history, and its reply follows the acknowledgement after one space. The sink is
        sent that space only once the reply has a word, so what it received is exactly the reply
        returned, as on every other turn.

        **Nothing is written here.** The pieces were told by `turn_detail`, exactly as with the row
        off, and the continuation's recall does not touch what it reads (``touch=False``). It reads
        what a chat turn's recall would read; only the bookkeeping is left alone, because a touch is a
        use and a use is a consolidation route (``consolidate_on_recall``), so a touching recall would
        make the stored memory differ from the row off's at the next sleep -- which the row's second
        bar forbids.

        With self-memory on (row A33) the continuation is a model reply and is written to the self
        store by `turn_detail`'s rule -- one entry with the whole line, never a refusal -- and the
        acknowledgement is not, alone or in front of it, because it is not something it said about
        anything. ``last_turn["answer_tells"]`` records the turn: the acknowledgement, the
        continuation, whether there was one, the history it was given, and ``self_store``, which is
        ``"continuation"`` when that entry was written and None when nothing was.

        ``routes`` gains one ``"chat"``, as `_whole_turn`'s does for its one call. ``"mutant"`` (the
        row's control) makes the same call with no history.

        ``"v2"`` (row A43 v2) is the same call with one change: when nothing is left to show once the
        turn's own entries are left out, the continuation is asked with the plain chat prompt (the
        identity line alone, `bridge.plain_chat_system`) instead of the memory framing over "Memories:
        none. You were told nothing that bears on this." -- under which a message that had just told it
        something was answered with the prompt recited (A43 test, 9 of 120). A recall that shows
        something is asked exactly as v1 asks it, and every other chat turn keeps the bridge's own
        prompt. The record adds ``plain``, whether this call was asked plainly. ``"v2-mutant"`` is v2
        with no history.
        """
        mutant = self.answer_tells in (ANSWER_TELLS_MUTANT, ANSWER_TELLS_V2_MUTANT)
        v2 = self.answer_tells in (ANSWER_TELLS_V2, ANSWER_TELLS_V2_MUTANT)
        sink = None
        if stream is not None:
            stream(ack)
            opened: list[bool] = []

            def sink(piece: str) -> None:
                if not piece:
                    return
                if not opened:
                    opened.append(True)
                    stream(" ")
                stream(piece)

        shown = None if mutant else history
        # The amendment of 2026-10-02 (A43 dev): the entries this turn wrote are the message itself,
        # so they are left out of the continuation's recall instead of shown back as memories.
        mine = frozenset(w["entry_id"] for w in written if isinstance(w, dict) and w.get("entry_id") is not None)
        plains = getattr(self.bridge, "n_plain", 0)
        # Row A45: beside its box the continuation is asked without tools, so what the told turn wrote is all
        # it writes. With no box attached the call is the one it always was.
        got = self.converse(str(text).strip(), history=shown, touch=False, exclude=mine or None,
                            **({} if sink is None else {"stream": sink}),
                            **({"plain_when_empty": True} if v2 else {}),
                            **({"offer_tools": False} if self.tools is not None else {}))
        said = str(got.said).strip()
        wrote = None
        if self.said is not None and not got.abstained and said:
            self.remember_reply(text, got.said)
            wrote = "continuation"
        self.last_turn["answer_tells"] = {"setting": self.answer_tells, "ack": ack, "continuation": said,
                                          "continued": bool(said), "history": len(shown or ()),
                                          "self_store": wrote, "left_out": sorted(mine),
                                          # Row A43 v2 only, so a v1 record is the bytes it was.
                                          **({"plain": getattr(self.bridge, "n_plain", 0) > plains} if v2 else {})}
        if getattr(self, "_turn_trace", None) is not None:
            # Row A55: the one answer of a turn every piece of which was told.
            self._turn_trace.continuation = 0
        return (f"{ack} {said}" if said else ack), [got], list(routes) + [CHAT]

    # ----- row A40: asking when it needs to --------------------------------------------------------

    def _underspecified(self, sentence: str, history) -> dict | None:
        """`clarify.underspecified` on a request or a question; None on anything else, since "got
        it" points at nothing and asks for nothing."""
        from . import clarify as C

        if not (is_request(sentence) or C.is_imperative(sentence) or is_question(sentence)):
            return None
        return C.underspecified(sentence, has_history=bool(history))

    def _request_to_chat(self, sentence: str, history) -> bool:
        """Does a line routed *tell* go to the chat route instead? v1: when the rule finds it
        underspecified. v2 (``clarify_chat="tool"``): when it starts with an action verb
        (`clarify.is_imperative`), because there the model decides and the rule is not consulted."""
        from . import clarify as C

        if self.clarify_chat == CLARIFY_CHAT_TOOL:
            return C.is_imperative(sentence)
        return self._underspecified(sentence, history) is not None

    def _clarified(self, where: str, sentence: str, history, stream, *, lead_space: bool) -> Answer:
        """One asked or chatted sentence with ``clarify`` on: the ask route asks as always and then
        reads the signals; the chat route is `converse_or_ask`. Streams what it returns, as
        `turn_detail` does with the setting off."""
        if stream is not None and lead_space:
            stream(" ")
        if where == ASK:
            got = self.ask(sentence, history=history)
            if self.pending is None:
                self._clarify_ask(sentence, got)
            if stream is not None:
                stream(got.asked or got.said)
            return got
        return self.converse_or_ask(sentence, history=history, stream=stream)

    def converse_or_ask(self, text: str, history: list | None = None, *, stream=None) -> Answer:
        """The chat route with ``clarify`` on (row A40): the reply, or a question put back instead
        of it (``Answer.asked``, then held as ``pending``). With ``clarify`` off it is `converse`.

        v1 (``clarify_chat="rule"``) asks about an underspecified request before any model call.
        v2 (``"tool"``) offers the model ``ask_user`` (`_ask_by_tool`). Either way nothing is put
        back while a question is pending. Public because `scripts/eval_clarify.py --mode
        v2-requests` asks every request on this route, whatever `route` would have said."""
        from . import clarify as C

        if not self.clarify:
            return self.converse(text, history=history, **({} if stream is None else {"stream": stream}))
        audit = self.last_turn.setdefault("clarify", [])
        if self.clarify_chat == CLARIFY_CHAT_TOOL:
            return self._ask_by_tool(text, history, stream, audit)
        signal = self._underspecified(text, history) if self.pending is None else None
        if signal is not None:
            question = C.question_for(signal, text)
            self.pending = {"signal": signal, "original": text, "question": question, "entries": []}
            audit.append({"sentence": text, "route": CHAT, "underspecified": signal,
                          "fired": C.UNDERSPECIFIED, "question": question})
            if stream is not None:
                stream(question)
            return Answer(text=question, question=text, route=CHAT, hops=0, asked=question)
        return self.converse(text, history=history, **({} if stream is None else {"stream": stream}))

    def _ask_by_tool(self, text: str, history, stream, audit: list) -> Answer:
        """v2-requests: the chat turn with ``ask_user`` offered. The turn asks exactly when the
        model called it (`clarify.tool_question` over the loop's records); the user is shown the
        call's question and ``text`` keeps whatever prose came with it. Sent whole to ``stream``
        once it is known, as a turn with tools always is, so the sink never shows prose the user
        was not given. With a question already pending the turn is plain conversation."""
        from . import clarify as C

        if self.pending is not None:
            return self.converse(text, history=history, **({} if stream is None else {"stream": stream}))
        if self._ask_box is None:
            self._ask_box = C.AskUserBox()
        # A stream is also what takes the clock off a chat turn (row A39), so a streamed turn hands
        # the bridge a sink that is thrown away: unclocked like any streamed chat turn, and the
        # user's sink is sent the question or the reply below, once.
        got = self.converse(text, history=history, toolbox=self._ask_box,
                            **({} if stream is None else {"stream": [].append}))
        question = C.tool_question(got.tool_calls)
        if question is not None:
            got.asked = question
            self.pending = {"signal": {"kind": C.UNDERSPECIFIED, "rule": C.ASK_USER, "slot": None, "verb": None},
                            "original": text, "question": question, "entries": []}
        audit.append({"sentence": text, "route": CHAT, "by": C.ASK_USER,
                      "fired": None if question is None else C.UNDERSPECIFIED, "question": question,
                      "tool_calls": got.tool_calls})
        if stream is not None:
            stream(got.asked or got.said)
        return got

    def _clarify_ask(self, question: str, got: Answer) -> None:
        """Read every signal on one ask's answer, fire the first that holds (`clarify.SIGNALS`'
        order), and record all of them. Sets ``got.asked`` and ``pending`` when one fires."""
        from . import clarify as C

        entries: list[str] = []
        two = conflict = None
        if got.recalled:
            entries = (list(got.reconstructed) if got.reconstructed is not None
                       and len(got.reconstructed) == len(got.recalled)
                       else self._reconstruct([r.latents for r in got.recalled]))
            two = C.two_people(question, entries)
            conflict = self._clarify_conflict(question, got, entries)
        unknown = C.unknown(len(got.recalled), got.abstained, got.p_abstain, self.clarify_tau)
        signal = two or (conflict if conflict and conflict.get("kind") else None) or (
            {"kind": C.UNKNOWN} if unknown else None)
        if signal is not None:
            got.asked = C.question_for(signal, question)
            self.pending = {"signal": signal, "original": question, "question": got.asked, "entries": entries}
        self.last_turn["clarify"].append({
            "sentence": question, "route": ASK, "n_recalled": len(got.recalled), "abstained": got.abstained,
            "p_abstain": got.p_abstain, "tau": self.clarify_tau, "unknown": unknown, "two_people": two,
            "conflict": conflict, "entries": entries, "fired": None if signal is None else signal["kind"],
            "question": got.asked})

    def _clarify_conflict(self, question: str, got: Answer, entries: list[str]) -> dict | None:
        """The cueless-conflict signal: entries about the question's subject and attribute (the
        probe's agreement at ``attr_tau``, 0.5 without one), with no change cue, each read alone by
        the reader; two different values fire it. ``{"available": False}`` without a probe."""
        from . import clarify as C

        if self.attr_probe is None:
            return {"available": False}
        if len(entries) < 2:
            return None
        pq = self.attr_probe.question_probs(self._attr_keys([question], True))[0]
        agree = [float(x) for x in self.attr_probe.entry_probs(self._attr_keys(entries, False)) @ pq]
        tau = 0.5 if self.attr_tau is None else float(self.attr_tau)
        cands = C.conflict_candidates(question, entries, agree, tau)
        if len(cands) < 2:
            return None
        spans = self.read([question] * len(cands), [[got.recalled[i].latents] for i in cands])
        values = C.conflict_values(spans)
        if values is None:
            return None
        return {"kind": C.CONFLICT, "options": [v for _, v in values[:2]],
                "entries": [cands[i] for i, _ in values[:2]], "spans": list(spans), "agreements": agree}

    def _fold_back(self, text: str, *, history, assistant: bool, stream) -> tuple[str, list[Answer], list[str]] | None:
        """The turn after a question was put back: the reply to it. None -- and the turn runs as
        any other -- when the line is a new question rather than an answer.

        * two people: a reply naming one of them (or any bare name) is bound into the question
          ("Where does my sister Ana live?"), and nothing is told;
        * a conflict: the entry of the value chosen is told again, so it is the newest;
        * otherwise the reply is a turn of its own, told normally (A33/A34 as configured), with a
          bare reply to an ``unknown`` question told beside the question it answers.

        Then the question is asked **once** more -- on the chat route, the request with the
        reply after it -- and nothing is put back again this turn."""
        from . import clarify as C

        p, self.pending = self.pending, None
        line = str(text).strip()
        signal = p["signal"]
        kind = signal["kind"]
        options = list(signal.get("options") or [])
        choice = C.pick(line, options) if options else None
        # A question is a new question -- "Anna's job?" is short, and still not an answer -- except
        # a bare "Ana?" after "Which sister, Ana or Bea?".
        if choice is None and is_question(line) and not (kind in (C.TWO_PEOPLE, C.CONFLICT) and C.is_bare(line)):
            self.last_turn["clarify"].append({"fold_back": "dropped", "pending": p["question"], "signal": kind})
            return None
        again, answers, routes = p["original"], [], []
        if kind == C.TWO_PEOPLE and (choice is not None or C.is_bare(line)):
            name = options[choice] if choice is not None else C.clean_referent(line)
            again, how = C.bind_name(p["original"], signal["relation"], name), "bound"
        elif kind == C.CONFLICT and choice is not None:
            self.tell_many([p["entries"][signal["entries"][choice]]])
            how = "retold"
        else:
            said = C.answer_statement(p["original"], line) if kind == C.UNKNOWN and C.is_bare(line) else line
            # Told as a turn of its own, with nothing put back: one question at a time.
            self.clarify = False
            try:
                _, answers, routes = self.turn_detail(said, history=history, assistant=assistant)
            finally:
                self.clarify = True
            how = "told"
        writes = self.last_turn.get("writes", [])
        if kind == C.UNDERSPECIFIED:
            got = self.converse(f"{p['original']} {line}", history=history,
                                **({} if stream is None else {"stream": stream}))
            routes = list(routes) + [CHAT]
        else:
            got = self.ask(again, history=history)
            if stream is not None:
                stream(got.said)
            routes = list(routes) + [ASK]
        self.last_turn = {"writes": writes, "ack": self.last_turn.get("ack"), "clarify": [
            {"fold_back": how, "pending": p["question"], "signal": kind, "reply": line, "again": again,
             "answer": got.text}]}
        if self.said is not None and not got.abstained and str(got.said).strip():
            self.remember_reply(text, got.said)
        return got.said, list(answers) + [got], routes

    def _ack_capture(self, text: str) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        """``{entry_id: (key, latents)}`` for the entries a tell of ``text`` could overwrite or
        correct, copied **before** the write (row A34).

        Read-only: `LatentMemory.retire_candidates` and ``key``/``latents`` count no recall and
        touch no entry, so a voiced turn consolidates exactly what an unvoiced one does. The two
        nearest live told entries to each unit's key: the write rule's same address is the nearest
        one (`LatentMemory._same_address`), and the second covers a tie between the two stores. It
        costs one more encoder pass over the turn, which is the price of the old value.
        """
        texts = [str(text).strip()] if self.tell_unit == TELL_LINE else split_sentences(text)
        out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for enc in (self.encoder.encode(texts) if texts else []):
            for entry_id, _ in self.memory.retire_candidates(enc.key)[:2]:
                if entry_id in out:
                    continue
                key, z = self.memory.key(entry_id), self.memory.latents(entry_id)
                if key is not None and z is not None:
                    out[entry_id] = (np.array(key, copy=True), np.array(z, copy=True))
        return out

    def _record_writes(self, told: TellResult, before: dict | None, since: int, where: str,
                       writes: list[dict], olds: list) -> None:
        """Append one row per unit ``told`` wrote to ``writes`` (and its old latents to ``olds``).

        ``before`` is `_ack_capture`'s, or None unvoiced, where no old value is looked for.
        ``since`` is the length of ``retirements`` before the write, so a retirement this write
        made (row A14 T2) is found and its entry, only flagged and never overwritten, is the old
        value. An update in place keeps its id, so its old content is the captured entry of that
        id; an update of a consolidated entry is a new id, and its old content is the captured
        entry whose key is nearest the new one's.
        """
        made = {r["entry_id"]: r["retired"] for r in self.retirements[since:] if r.get("retired") is not None}
        for unit, w in zip(told.sentences, told.writes):
            retired = made.get(w.entry_id)
            outcome = ack_outcome(w.action, retired is not None)
            old_id, old_z = None, None
            if before is not None and outcome == ACK_UPDATED:
                if retired is not None:
                    old_id = retired
                    old_z = before[retired][1] if retired in before else self.memory.latents(retired)
                elif w.entry_id in before:
                    old_id, old_z = w.entry_id, before[w.entry_id][1]
                elif before and (new := self.memory.key(w.entry_id)) is not None:
                    old_id = max(before, key=lambda i: (float(np.dot(before[i][0], new)), -i))
                    old_z = before[old_id][1]
            writes.append({"sentence": unit, "action": w.action, "outcome": outcome, "entry_id": w.entry_id,
                           "route": where, "old_id": old_id, "old": None})
            olds.append(old_z)
            if getattr(self, "_turn_trace", None) is not None:
                # Row A55: the write with its store, the gate's worth and the words its entry keeps now (a repeat keeps
                # the old ones).
                self._turn_trace.told_write(writes[-1], _entry_words(self.memory, w.entry_id), w.worth)

    def _voice(self, writes: list[dict], olds: list, fixed: str) -> str:
        """A tell turn's acknowledgement written by the bridge (row A34), or ``fixed`` when the
        bridge's reply was cut, empty, a refusal, claimed an update it was not told of, or the
        call failed. The old values are reconstructed here, in one batch, and recorded on
        ``writes`` whether or not the reply used them, because the judge reads them."""
        t0 = time.perf_counter()
        told = [(i, z) for i, z in enumerate(olds) if z is not None]
        for (i, _), said in zip(told, self._reconstruct([z for _, z in told])):
            writes[i]["old"] = said
        mutant = self.tell_voice == TELL_VOICE_MUTANT
        given = []
        for row in writes:
            if row["route"] != TELL:
                continue
            outcome = ACK_MUTANT[row["outcome"]] if mutant else row["outcome"]
            # An old value only beside the outcome it belongs to: the mutant's "updated" on a
            # refusal has none, and its "stored" on an update does not carry one along.
            old = row["old"] if outcome == ACK_UPDATED and row["outcome"] == ACK_UPDATED else None
            given.append((row["sentence"], outcome, old))
        got = self.bridge.ack_many([given])[0]
        self.last_turn["ack"] = {"voice": self.tell_voice, "given": [o for _, o, _ in given],
                                 "raw": got.raw, "fallback": got.reason, "voiced": got.text is not None,
                                 "fixed": fixed, "seconds": time.perf_counter() - t0}
        return fixed if got.text is None else got.text

    # ----- sleeping, forgetting, looking inside --------------------------------------------------

    def sleep(self) -> SleepReport:
        """Consolidate, supersede, merge, evict -- then compose, then train the slow adapter.

        In that order, and the order is the rule. A composite may only be consolidated once both
        its parents are in the slow store, so it has to be written *after* the sleep that put
        them there or it would always have to wait for the next one. And weights come last
        because what they are trained on is what this sleep decided to keep: the entries it moved
        into the slow store, as the reader reconstructs them now, composites included where one
        of them was consolidated by this sleep.
        """
        report = self.memory.sleep()
        if self.memory.config.compose:
            self.compose(report)
        if self.consolidate_weights or self.edit_weights:
            self.consolidate(report)
        if self.said is not None:
            # Row A33: the self store sleeps when the system does, on its own clock, and its
            # report is its own (``stats()["said"]``); the one returned is the told store's.
            self.said.sleep()
        return report

    def consolidate(self, report: SleepReport | None = None) -> dict:
        """Train the reader's third adapter on what this sleep consolidated (row A18).

        The sentences are the reader's own reconstructions of the entries the memory just moved
        into the slow store -- not the lines the system was told, which it no longer holds, and
        never a question. An id that no longer resolves is skipped: a consolidated entry can be
        superseded or merged away in the same sleep, and there is nothing left to reconstruct.

        The report is written onto the ``SleepReport`` under ``weights``, with the sentences it
        trained on beside the counts, because "what did it train on" is the one thing a reader of
        row A18 has to be able to check for themselves (`scripts/eval_mind.py` asserts against
        them that no evaluation question is among them). It is also returned, so a caller that
        has no ``SleepReport`` -- a test -- can read it.
        """
        ids = [] if report is None else list(report.detail.get("consolidated_ids") or [])
        if self.edit_weights:
            return self._consolidate_edits(ids, report)
        held = {eid: z for eid in ids if (z := self.memory.latents(eid)) is not None}
        texts = self._reconstruct([held[eid] for eid in held]) if held else []
        got = self.reader.consolidate_step(texts, steps=self.consolidate_steps, lr=self.consolidate_lr)
        got = {**got, "consolidated_ids": list(held), "n_gone": len(ids) - len(held)}
        if report is not None:
            report.detail["weights"] = got
        return got

    def _consolidate_edits(self, ids: list[int], report: SleepReport | None) -> dict:
        """Row A18, E1: this sleep's consolidated entries become facts (``edit_split``), join the
        held set -- a fact with the key of a held one replaces it, which is how a superseded value
        is dropped -- and the whole held set is re-solved into the reader's slow deltas."""
        if self.edit_split is None:
            raise RuntimeError("edit_weights=True and no edit_split: nothing says how an entry becomes a (prompt, "
                               "value) fact. Set Mind.edit_split before the first sleep")
        new = list(self.edit_split(list(ids)))
        for fact in new:
            self.edit_held.pop(fact.key, None)
            self.edit_held[fact.key] = fact
        got = self.reader.install_edits(list(self.edit_held.values()))
        got = {**got, "consolidated_ids": list(ids), "n_new": len(new), "n_held": len(self.edit_held)}
        if report is not None:
            report.detail["weights"] = got
        return got

    def clear_edits(self) -> None:
        """Row A18, E1: forget every held fact and take every delta out of the weights."""
        self.edit_held = {}
        if self.editor is not None:
            self.reader.clear_edits()

    def compose(self, report: SleepReport | None = None) -> list[int]:
        """Write the composites of one sleep, and return their entry ids (row A11).

        For each pair `memory.compose_candidates` hands back, the reader reconstructs both
        parents' stored latents, `compose_text` joins the two sentences, and the encoder writes
        the result back through `memory.observe_inferred`. Nothing here decides *which* pairs --
        that is key-space arithmetic and lives in the memory -- and nothing here decides what
        becomes of a composite, which is the consolidation rule and lives there too.

        The cost of one sleep is two reconstructions and one encode per pair, bounded by
        ``compose_max``; the reconstruction of an entry that appears in several pairs is done
        once. It is paid at ``Mind.sleep``, which is the explicit sleep and the clocked one --
        the memory's own buffer trigger cannot compose, because it has no reader. Nothing is lost
        when it fires: a candidate stays fresh until it has actually been replayed.
        """
        pairs = self.memory.compose_candidates()
        made: list[int] = []
        skipped = 0
        if pairs:
            need = sorted({eid for pair in pairs for eid in pair})
            held = {eid: z for eid in need if (z := self.memory.latents(eid)) is not None}
            said = dict(zip(held, self._reconstruct([held[eid] for eid in held])))
            texts: list[tuple[tuple[int, int], str]] = []
            for a, b in pairs:
                text = compose_text(said.get(a, ""), said.get(b, ""))
                if text:
                    texts.append(((a, b), text))
            encoded = self.encoder.encode([text for _, text in texts]) if texts else []
            for (parents, _), enc in zip(texts, encoded):
                written = self.memory.observe_inferred(enc, parents)
                if written.entry_id is None:
                    skipped += 1
                else:
                    made.append(written.entry_id)
        if report is not None:
            detail = report.detail
            detail["composed"] = len(made)
            detail["composed_ids"] = list(made)
            detail["composed_skipped"] = skipped
            detail["composed_consolidated"] = sum(1 for eid in made
                                                  if (self.memory.entry(eid) or {}).get("store") == "slow")
        return made

    def _reconstruct(self, latents: list[np.ndarray]) -> list[str]:
        """What the reader makes of these latent sets, batched when the reader offers it."""
        if not latents:
            return []
        batch = getattr(self.reader, "reconstruct_batch", None)
        return list(batch(latents)) if callable(batch) else [self.reader.reconstruct(z) for z in latents]

    def forget(self, entry_id: int) -> bool:
        """Delete one entry and every composite inferred from it (`LatentMemory.forget`).

        Row A52: with a card in the store, a deletion reaches it too. An entry that is still a pasted line takes its
        unit's words and key out of every part that holds it (`docs.DocStore.forget_unit`), whose cards are written
        again by rule (`_recard`: a gist may quote the line); a note leaves its document's log. An entry a told
        sentence has since overwritten is that sentence, and the pasted words it once was stay in the store.

        With the cards off, a document store saved beside this memory's file by a run with them on is reached the same
        way, on disk (`_forget_on_disk`; the read-only audit, 2026-10-06), so a line forgotten now cannot come back
        when the cards are on again. With no such file the call is the one it always was."""
        cards = self._cards()
        if cards is None:
            side = self._off_store()
            if side is None:
                return self.memory.forget(int(entry_id))
            return self._forget_on_disk(int(entry_id), side)
        from .docs import note_of

        eid = int(entry_id)
        source = (self.memory.provenance([eid]).get(eid) or (None, None))[0]
        gone = self.memory.forget(eid)
        if gone and paste_of(source) is not None:
            self._recard(cards.forget_unit(eid, self._self_chat_count()))
        elif gone and note_of(source) is not None:
            cards.drop_note(eid)
        if self.focus is not None and cards.get(self.focus.doc_id) is None:
            self.focus = None
        return gone

    def _off_store(self) -> Path | None:
        """Row A52 with the cards off (no store in hand): the document store saved beside this memory's file, when a run
        with them on left one there; None otherwise, and always None with the cards on, whose store in hand is the one
        a save writes."""
        if getattr(self, "docs", None) is not None or getattr(self, "_memory_path", None) is None:
            return None
        side = docs_path(self._memory_path)
        return side if side.is_file() else None

    def _forget_on_disk(self, entry_id: int, side: Path) -> bool:
        """`forget` with the cards off and a document store at ``side``: the entry out of the memory, and, when it is a
        pasted line or a note, out of the store on disk too -- a line's words and key from every part that holds them
        (its card written again by rule, `_recard`), a note from its document's log -- saved back in place. The store
        is read before the memory is touched, so one that cannot be read (another backbone's) refuses the deletion
        whole."""
        from .docs import DocStore, note_of

        source = (self.memory.provenance([entry_id]).get(entry_id) or (None, None))[0]
        pasted, noted = paste_of(source) is not None, note_of(source) is not None
        store = DocStore.load(side, key_id=key_id(self.memory.encoder_id)) if pasted or noted else None
        gone = self.memory.forget(entry_id)
        if gone and store is not None:
            if pasted:
                self._recard(store.forget_unit(entry_id, self._self_chat_count()))
            else:
                store.drop_note(entry_id)
            store.save(side)
        return gone

    def entry(self, entry_id: int) -> dict | None:
        return self.memory.entry(int(entry_id))

    @property
    def min_sim(self) -> float:
        """The recall floor in force: this ``Mind``'s override, or the memory's own when it has
        none. What ``/why`` reports and what a question is actually asked against."""
        return self.memory.config.recall_min_sim if self.recall_min_sim is None else self.recall_min_sim

    @property
    def composes(self) -> bool:
        """Does this ``Mind`` write composites at sleep (row A11)? The memory's own setting."""
        return bool(self.memory.config.compose)

    def set_compose(self, on: bool) -> bool:
        """Turn composition on or off, here and in the memory, and return what it was.

        An evaluator needs this rather than a config assignment: A11's baseline is the same
        system with the mechanism off, every episode of it starts with ``reset_memory``, and the
        constructor's override is re-applied to every memory this ``Mind`` is handed -- so a
        setting written only onto the memory would come back on at the next episode.
        """
        if on and self._reads_text:
            raise ValueError("reader_form='text' is refused beside composition (decision 46): a composite has no words "
                             "and nothing measured a text reader on its reconstruction")
        was = self.composes
        self._compose_overrides["compose"] = bool(on)
        self.memory.config = replace(self.memory.config, compose=bool(on))
        return was

    def stats(self) -> dict:
        last = self.memory.last_sleep
        cfg = self.memory.config
        return {
            "encoder_id": self.encoder_id,
            "k": self.k,
            "hops": self.hops,
            "expand_k": self.expand_k,
            "expand_decay": self.expand_decay,
            "hop_k": self.hop_k,
            "hop_min_sim": self.hop_min_sim,
            "hop_when": self.hop_when,
            # The three settings above resolved to one word, so "configured and never fires" is
            # never something a reader of an artefact has to work out (`hop_runs`).
            "hop_runs": self.hop_runs,
            # Row A31's settings, None at every hop_when but "during", where they are read.
            "hop_during": self.hop_during,
            "compose_slots": self.compose_slots,
            "reader_can_hop": self.can_hop,
            "recall_min_sim": self.min_sim,
            "abstain_threshold": self.abstain_threshold,
            "second_look": self.second_look,
            # Not None means the emitted queries were random: A12's floor arm, never the system.
            "random_query_seed": self.random_query_seed,
            # Who answers (row A14), and which model does it when that is the bridge. Both are
            # reported whatever the setting, so an artefact from a system that *could* have
            # bridged and did not says as much.
            "answerer": self.answerer,
            # ...and who decides *whether* to answer when the bridge decides what to say. Always
            # reported, at either answerer, so an abstain recall read off an artefact is never
            # read at an unknown gate.
            "bridge_gate": self.bridge_gate,
            # ...and whether it was shown one told entry per topic. Same rule: a stale-answer
            # rate read off an artefact that did not say this would be read at an unknown recency.
            "bridge_collapse": self.bridge_collapse,
            # ...and whether a reader span is also written out as a sentence (decision 20), which
            # changes what a transcript reads like and nothing a row is scored on.
            "phrase": self.phrase,
            # ...and which corrector re-read the answer against the memory (row A19). Reported at
            # every setting, "off" included, because this one *does* change what a row is scored
            # on, and a number read off an artefact that did not say so would be read at an
            # unknown readout.
            "correct": self.correct,
            # Row A17: the tools a chat turn could call here, and what they were asked for. None
            # is the route as decision 18 left it, which is the row's own floor arm, so an
            # artefact that did not say this would be read at an unknown assistant.
            "tools": None if self.tools is None else dict(self.tools.info),
            "bridge_lm": getattr(self.bridge, "model_id", None),
            "bridge": None if self.bridge is None else dict(self.bridge.info),
            "max_entries": self.max_entries,
            "compose": {"on": cfg.compose, "k": cfg.compose_k, "min_sim": cfg.compose_min_sim,
                        "strength": cfg.compose_strength, "max": cfg.compose_max},
            # Row A18: whether a sleep trains the reader's third adapter, what it spends doing it,
            # and what that adapter is and has learned so far. None for the adapter itself where
            # there is none, so an artefact from a run without the mechanism cannot be read as one
            # whose adapter happened to learn nothing.
            "consolidate": {"on": self.consolidate_weights, "steps": self.consolidate_steps,
                            "lr": self.consolidate_lr,
                            "adapter": None if self.slow is None else dict(self.slow.info),
                            # Row A18 E1's edit store, only where there is one, so the block of a
                            # run without it reads exactly as it did before.
                            **({} if self.editor is None else
                               {"edit": {**self.editor.info, "n_held": len(self.edit_held)}})},
            "sleep_every": self.sleep_every,
            "n_told": self.n_told,
            "n_asked": self.n_asked,
            "n_conversed": self.n_conversed,
            "n_clocked_sleeps": self.n_clocked_sleeps,
            "sentence_rules": SHARED,
            "last_sleep": None if last is None else {"consolidated": last.consolidated, "superseded": last.superseded,
                                                     "merged": last.merged, "evicted": last.evicted, "kept": last.kept,
                                                     "at": last.detail.get("now"),
                                                     "composed": last.detail.get("composed", 0),
                                                     "composed_consolidated": last.detail.get("composed_consolidated", 0)},
            "memory": self.memory.stats(),
            # Row A14, M3's binding check, **only when on**: unlike the settings above it is
            # absent rather than False when off, so every artefact written before it existed and
            # every artefact written with it off are the same bytes. Absent means off.
            **({"bind_check": True} if self.bind_check else {}),
            # Decision 46 (row A54), by the same rule: absent means the latent reader reads.
            **({"reader": self.reader_record()} if self._reads_text else {}),
            # Row A43, by the same rule: absent means off.
            **({"answer_tells": self.answer_tells} if self.answer_tells != ANSWER_TELLS_OFF else {}),
            # Row A42 v2, by the same rule: absent means off.
            **({"paste_mode": self.paste_mode, "paste_doc_tokens": PASTE_DOC_TOKENS}
               if getattr(self, "paste_mode", None) is not None else {}),
            # Row A50b, by the same rule: absent means off.
            **({"paste_ask": self.paste_ask} if getattr(self, "paste_ask", None) is not None else {}),
            # Row A52, by the same rule: absent means off.
            **({"wall_clock": True} if getattr(self, "wall_clock", False) else {}),
            **({"docs": {"doc_cards": self.doc_cards, "doc_refs": self.doc_refs, "doc_notes": self.doc_notes,
                         "focus": None if self.focus is None else self.focus.record(), **self.docs.summary()}}
               if getattr(self, "docs", None) is not None else {}),
            # Row A41 L1's head and what it has cost so far, by the same rule: absent at every word rule and off.
            **({"whole_turn_l1": {"cut": float(self.whole_turn_head.meta["cut"]),
                                  "config": self.whole_turn_head.meta["config"],
                                  "sha256": self.whole_turn_head_sha256, "cost": dict(self.whole_turn_cost)}}
               if getattr(self, "whole_turn_head", None) is not None else {}),
            # Row A40, by the same rule: absent means off. v2-requests adds who decides on the chat
            # route and what its tool was asked, only when it is the model, so v1's block is unchanged.
            **({"clarify": {"tau": self.clarify_tau, **({} if self.clarify_chat == CLARIFY_CHAT_RULE else {
                "chat": self.clarify_chat,
                "ask_user": None if self._ask_box is None else dict(self._ask_box.info)})}}
               if self.clarify else {}),
            # Row A14 T1's write unit, by the same rule: absent means "sentence".
            **({"tell_unit": self.tell_unit} if self.tell_unit != TELL_SENTENCE else {}),
            # Row A14 T2's floor and what the corrections since the last reset did, only at "retire".
            **({"retire": {"floor": self.retire_floor, "corrections": len(self.retirements),
                           "retired": sum(r["retired"] is not None for r in self.retirements),
                           # Row A14 T3's veto, only when set: absent means T2's rule.
                           **({"attr_theta": self.retire_attr_theta, "vetoed": sum(
                               r["why"] == "disagree" for r in self.retirements)}
                              if self.retire_attr_theta is not None else {}),
                           # Row A14 T5's scorer, only when set: absent means the cue rule.
                           **({"scorer": {"floor": self.retire_scorer.floor,
                                          "threshold": self.retire_scorer.threshold,
                                          "low_score": sum(r["why"] == "low_score" for r in self.retirements)}}
                              if self.retire_scorer is not None else {})}}
               if self.tell_unit == TELL_RETIRE else {}),
            # Row A14, M4's attribute check, by the same rule: absent means off.
            **({"attr_check": {"tau": self.attr_tau, "probe": dict(self.attr_probe.info)}} if self.attr_check else {}),
            # Row A14 R7b's rerank, by the same rule: absent means off.
            **({"attr_rerank": {"lambda": self.attr_rerank, "m": self.attr_rerank_m,
                                "probe": dict(self.rerank_probe.info)}} if self.attr_rerank is not None else {}),
            # Row A33's self store, by the same rule: absent means off. Row A33 v2's flags inside it,
            # each only when on, so a v1 block is the bytes it was.
            **({"said": {"recall": self.self_recall, "memory": self.said.stats(),
                         **({"route": self.self_route} if self.self_route != SELF_ROUTE_V1 else {}),
                         # Row A33 routing v3's head, by the same rule: absent at v1 and v2.
                         **({"route_head": {"cut": float(self.self_route_head.meta["cut"]),
                                            "sha256": self.self_route_head_sha256}}
                            if self.self_route == SELF_ROUTE_V3 else {}),
                         # Row A33 routing v4's, with its configuration and what routing has cost so far.
                         **({"route_head": {"cut": float(self.self_route_head.meta["cut"]),
                                            "sha256": self.self_route_head_sha256,
                                            "config": self.self_route_head.meta["config"],
                                            "cost": dict(self.self_route_cost)}}
                            if self.self_route == SELF_ROUTE_V4 else {}),
                         **({"verbatim": True} if self.self_verbatim else {}),
                         **({"bind": {"theta": self.self_bind_theta}} if self.self_bind else {}),
                         # Row A33 v5's chat slot, by the same rule: absent is v4's reconstruction.
                         **({"chat": self.self_chat}
                            if getattr(self, "self_chat", SELF_CHAT_RECONSTRUCT) != SELF_CHAT_RECONSTRUCT else {})}}
               if self.said is not None else {}),
        }

    # ----- persistence ---------------------------------------------------------------------------

    def save_memory(self, path) -> None:
        """Save the memory, and with self-memory on the self store beside it (`said_path`); with row A52's cards, the
        document store beside it too (`docs_path`), empty or not, so the file on disk is always the store. The file
        is this memory's from here on, which is where a deletion with the cards off looks for a store (`forget`)."""
        self.memory.save(path)
        if self.said is not None:
            self.said.save(said_path(path))
        if getattr(self, "docs", None) is not None:
            self.docs.save(docs_path(path))
        self._memory_path = Path(path)

    def load_memory(self, path) -> LatentMemory:
        """Replace the memory with one read from disk, refusing another encoder's file. The
        payload goes where the current memory keeps its own, at the current memory's precision
        (row A32): an int4 Mind loading an f16 file stays int4, as ``reset_memory`` keeps it.
        With self-memory on, the self store saved beside it comes back too, or starts empty when
        there is none: a self store from another memory's conversation is not this one's."""
        name = self.encoder_id or self.memory.encoder_id
        self._bind(LatentMemory.load(path, encoder_id=name, worth=self.memory.worth,
                                     latents_on=self.memory.latents_on, latents_dir=self.memory.latents_dir,
                                     payload_dtype=self.memory.payload_dtype))
        # Another memory's ids: row A14 T2's subject table would name the wrong entries.
        self._subjects, self.retirements, self._attr_pe, self._retire_keys = {}, [], {}, {}
        if self.said is not None:
            self.said = self._new_said()
            if said_path(path).is_file():
                self._load_said(said_path(path))
        if getattr(self, "docs", None) is not None:
            # Row A52: the document store saved beside it, or one backfilled from its pastes (`_load_docs`).
            self._load_docs(path)
        # Row A52: the file this memory is, where a deletion with the cards off looks for a store (`forget`).
        self._memory_path = Path(path)
        return self.memory

    def _load_said(self, path) -> None:
        """Open a saved self store for this encoder, as the told store is opened."""
        m = self.memory
        said = LatentMemory.load(path, encoder_id=self.encoder_id or m.encoder_id, worth=None,
                                 latents_on=m.latents_on, latents_dir=m.latents_dir, payload_dtype=m.payload_dtype)
        said._next_id = max(said._next_id, SELF_ID_BASE)
        if self.self_verbatim and not said.config.keep_debug_text:
            # A store saved without its text (v1, or verbatim off) keeps it from here on; what it
            # held before has no words to read, and the verbatim route skips those entries.
            said.config = replace(said.config, keep_debug_text=True)
        self.said = said

    def reset_memory(self, *, config: MemoryConfig | None = None, latents_on=None, latents_dir=None,
                     payload_dtype: str | None = None) -> LatentMemory:
        """A fresh, empty memory with the same encoder, gate and thresholds: what an evaluator
        starts every episode with, and what ``/forget everything`` would be. ``latents_on``,
        ``latents_dir`` and ``payload_dtype`` (row A32) default to the current memory's, so a tier
        and a precision chosen at ``load`` hold across every episode; given, they change them from
        here on."""
        self._bind(LatentMemory(self.memory.d_key, config=config or self.memory.config,
                                worth=self.memory.worth, encoder_id=self.memory.encoder_id,
                                latents_on=self.memory.latents_on if latents_on is None else latents_on,
                                latents_dir=self.memory.latents_dir if latents_dir is None else latents_dir,
                                payload_dtype=self.memory.payload_dtype if payload_dtype is None else payload_dtype))
        self.n_told = self.n_asked = self.n_conversed = self.n_clocked_sleeps = 0
        self._subjects, self.retirements, self._attr_pe, self._retire_keys = {}, [], {}, {}
        if self.said is not None:
            self.said = self._new_said()
        # Row A40: a question put back about the old memory is not pending over a new one.
        self.pending = None
        if getattr(self, "docs", None) is not None:
            # Row A52: a fresh memory holds no document, and nothing is in focus.
            from .docs import DocStore

            self.docs = DocStore(self.memory.d_key, key_id(self.memory.encoder_id))
            self.focus = None
        # Row A52: a fresh memory is no file's yet. Its ids start again, so a store saved beside the old one is not its.
        self._memory_path = None
        return self.memory


__all__ = ["ALWAYS", "ANSWERERS", "ASK", "Answer", "BRIDGE", "BRIDGE_GATES", "BRIDGE_GATE_NONE", "CHAT",
           "CLARIFY_CHATS", "CLARIFY_CHAT_RULE", "CLARIFY_CHAT_TOOL",
           "CLOSED_BOOK_BASE", "CLOSED_BOOK_WEIGHTS", "DEFAULT_CONSOLIDATE_LR", "DEFAULT_CONSOLIDATE_STEPS",
           "CORRECTORS", "CORRECT_DENOISE", "CORRECT_OFF", "CORRECT_SNAP", "DEFAULT_CORRECT",
           "DEFAULT_ANSWERER", "DEFAULT_BRIDGE_COLLAPSE", "DEFAULT_BRIDGE_GATE", "DEFAULT_HOP_MIN_SIM",
           "DEFAULT_HOP_WHEN", "DURING", "FIRST_PERSON", "GREETINGS", "HOP_FIRE_KINDS", "HOP_PLACES",
           "HOP_WHEN", "IDK", "LEARNED", "Mind",
           "READER", "REJECTED", "REQUEST_VERBS", "ROUTES", "SECOND_LOOK", "TELL", "TellResult",
           "SELF_ID_BASE", "SELF_RECALLS", "SELF_RECALL_ALWAYS", "SELF_RECALL_NEVER", "SELF_RECALL_RULE",
           "SELF_SOURCE", "VIA_SELF", "about_self", "said_path", "self_entry_text",
           "SELF_BIND_THETA", "SELF_ROUTES", "SELF_ROUTE_V1", "SELF_ROUTE_V2", "about_self_v2", "self_bind_audit",
           "self_coverage", "self_object", "self_request_line", "self_route_fingerprint",
           "SELF_ROUTE_HEAD_KIND", "SELF_ROUTE_V3", "load_self_route_head", "self_route_fires", "self_route_scores",
           "self_route_v3_fingerprint",
           "SELF_ROUTE_V4", "SELF_ROUTE_V4_BATCH", "SELF_ROUTE_V4_MAX_LEN", "SELF_ROUTE_V4_ROW",
           "load_self_route_head_v4", "self_route_v4_features", "self_route_v4_fingerprint", "self_route_v4_model",
           "SELF_CHATS", "SELF_CHAT_ANSWERED", "SELF_CHAT_CUT", "SELF_CHAT_MARK", "SELF_CHAT_MAX_TOKENS",
           "SELF_CHAT_RECONSTRUCT", "SELF_CHAT_SAID", "SELF_CHAT_VERBATIM", "cap_tokens", "self_chat_text",
           "self_chat_words",
           "ACK_MUTANT", "ACK_OUTCOMES", "ACK_PRIORITY", "ACK_REFUSED", "ACK_REPEAT", "ACK_STORED", "ACK_UPDATED",
           "TELL_VOICES", "TELL_VOICE_MUTANT", "TELL_VOICE_OFF", "TELL_VOICE_ON", "ack_outcome", "fixed_ack",
           "turn_outcome",
           "ANSWER_TELLS", "ANSWER_TELLS_MUTANT", "ANSWER_TELLS_OFF", "ANSWER_TELLS_ON", "answer_tells_setting",
           "ANSWER_TELLS_V2", "ANSWER_TELLS_V2_MUTANT",
           "PASTE_DOCUMENT", "PASTE_DOC_MARK", "PASTE_DOC_TOKENS", "PASTE_GAP", "PASTE_LATENT", "PASTE_MARK",
           "PASTE_MODES", "PASTE_SOURCE", "PASTE_VERBATIM", "PasteResult", "SHOWN_DOCUMENT", "SHOWN_IN_DOCUMENT",
           "SHOWN_RECONSTRUCTED", "SHOWN_SELF", "SHOWN_TEXT", "find_tables", "paste_document",
           "paste_document_ranked", "paste_mode_setting",
           "PASTE_ASKS", "PASTE_ASK_BARE", "PASTE_ASK_NOTE", "PASTE_NOTE_TEXT", "paste_ask_setting", "paste_ask_text",
           "DOC_CARDS", "DOC_CARDS_HEAD", "DOC_CARDS_MODEL", "doc_cards_setting", "docs_path", "local_now",
           "paste_of", "paste_source", "paste_text", "paste_units", "table_cells", "table_row_text",
           "VIA_COMPOSITE", "VIA_QUERY", "about_the_user", "compose_text", "is_abstention", "is_question",
           "hop_fire_text", "is_request", "parse_hop_fire", "parse_hops", "route", "split_sentences", "words",
           "WHOLE_CHAT_QUESTION", "WHOLE_CODE", "WHOLE_LINES", "WHOLE_MATHS", "WHOLE_OPTIONS", "WHOLE_REQUEST",
           "WHOLE_SHAPES", "WHOLE_TRIGGERS", "asks_for_help", "code_line", "count_numbers", "is_maths",
           "is_task_request", "message_lines", "option_line", "refers_back", "tellable_in_task",
           "whole_turn_fingerprint", "whole_turn_plan",
           "ATTRIBUTES", "CASUAL_FILLERS", "CASUAL_SPELLINGS", "PIECE_ASK", "PIECE_CHAT_QUESTION", "PIECE_REQUEST",
           "PIECE_STATEMENT", "V2_REQUEST_VERBS", "WHOLE_TURN_RULES", "WHOLE_TURN_V1", "WHOLE_TURN_V2", "asks_back",
           "asks_for_help_v2", "casual_pieces", "casual_text", "is_maths_v2", "is_question_v2", "is_request_v2",
           "piece_kind_v2", "piece_kinds_v2", "tellable_v2", "whole_turn_plan_v2", "whole_turn_rule",
           "WHOLE_TURN_V3", "casual_pieces_v3", "is_request_v3", "piece_kind_v3", "piece_kinds_v3", "without_opener",
           "whole_turn_plan_v3",
           "WHOLE_TASK_REQUEST", "WHOLE_TURN_V11", "about_life_v11", "request_shape_v11", "task_request_v11",
           "whole_turn_plan_v11",
           "WHOLE_CONTINUATION", "WHOLE_IMPERATIVE", "WHOLE_TURN_V12", "continuation_v12", "imperative_v12",
           "task_cue_v12", "whole_turn_plan_v12",
           "WHOLE_TURN_V13", "whole_turn_plan_v13", "WHOLE_TURN_V14", "whole_turn_plan_v14", "is_loose_question",
           "SIMPLE_PROBE_FLOOR",
           "WHOLE_LEARNED", "WHOLE_TURN_L1", "WHOLE_TURN_L1_BATCH", "WHOLE_TURN_L1_MAX_LEN", "WHOLE_TURN_L1_ROW",
           "WHOLE_TURN_LEARNED", "load_whole_turn_head_l1", "whole_turn_l1_compute", "whole_turn_l1_consults",
           "whole_turn_l1_features", "whole_turn_l1_fingerprint", "whole_turn_l1_model", "whole_turn_plan_l1",
           "TASK_REQUEST", "about_the_assistant", "task_turn", "NO_SYSTEM_IMPERSONAL",
           "HOUSEHOLD_ROLES", "KIN_NAMES", "NAME_DETERMINERS", "NO_SYSTEM_IMPERSONAL_WIDE", "NO_SYSTEM_SETTINGS",
           "about_the_users_people",
           "CHECKS_READ", "CHECKS_RECONSTRUCTIONS", "CHECKS_WORDS", "READER_FORMS", "READER_LATENTS", "READER_TEXT",
           "READ_NEXT_ID", "READ_RECONSTRUCTED", "READ_ROTATED", "READ_ROTATED_NONE", "READ_WORDS", "ROTATED_NONE_TEXT",
           "TEXT_AFTER_FETCH", "TEXT_ARCHIVE", "TEXT_NEXT_ID", "TEXT_OWN", "TEXT_READS", "TEXT_RECONSTRUCTIONS",
           "TEXT_ROTATED", "TEXT_WORDS"]
