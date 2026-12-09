#!/usr/bin/env python3
"""Talk to it. Acceptance row **A9** (`docs/plan/endgame.md`): it runs where the user is.

    .venv/bin/python scripts/chat.py --checkpoint checkpoints/mind-reader.pt \\
        --worth checkpoints/mind-worth.npz --memory runs/chat-memory.npz

    .venv/bin/python scripts/chat.py --checkpoint checkpoints/mind-reader.pt \\
        --script docs/log/a9-script.txt --transcript docs/log/a9-transcript.md --metrics docs/log/a9.json

**The frozen base weights are float16 on a CPU, and that needs no flag.** Four cores, AVX2 and no
native bfloat16, about 2.3 GB of RAM actually free; a 360M reader in float32 is 1.45 GB of base
weights alone, and the ``gist`` readout cannot merge its LoRA away because the encoder adapter has
to stay live for every ``tell`` (`jepa.mind.reader.merge_lora`). So on a CPU the base weights of
every adapted layer are stored as float16 while every activation and accumulation stays float32,
which is measured to change nothing the reader says (top-1 next-token agreement 1.000 against the
float32 model) and to be faster than float32, because a decode step is bound by how many bytes of
weight it reads. That is what brings row A9 inside its bounds; the table is in
`docs/log/2026-09-19.md`. ``--cpu-weights float32`` restores the old behaviour and
``--cpu-weights int8`` is a quarter of the size again and a different model (agreement 0.409) --
it is there for a reader too large to fit any other way, and it is not what anyone should type.
Nothing about training or the laptop's evaluation is touched by any of this.

Tell it things in ordinary English and ask about them later in different words. Each turn goes
through `Mind.turn`: a line that ends in "?" (or starts with an interrogative) is a question and
is answered from what the memory holds; anything else is told, split into sentences, and written.
A mixed line is routed sentence by sentence. With ``--assistant`` a third route joins those two
and a greeting or a task is neither told nor asked of the memory; see below.

    /sleep            consolidate, supersede, merge and evict now (and compose, with --compose),
                      then save
    /status           what the memory holds and what the last sleep did
    /why <question>   the entries that question recalls, with what the reader makes of each
                      latent set and which round of recall found it -- the only view of a store
                      that keeps no text
    /forget <id>      delete one entry (the ids are the ones /why prints)
    /help  /quit

The memory is a file (``--memory``) and outlives the process: it is saved on ``/quit``, on every
sleep, and when a scripted run ends. It names the encoder that wrote it and is refused by any
other checkpoint (endgame decision 10), which is the one thing that must not fail silently --
every entry would still be there and none could be found.

Three knobs decide how hard it tries to answer, all of them at today's behaviour by default:
``--recall-min-sim`` lowers the cosine floor a recalled entry has to clear (the memory's own is
0.5, and a fact worded unlike the question sits just under it), ``--abstain-threshold`` overrules
an "I don't know" the reader is not confident in, and ``--second-look`` re-asks a question that
abstained with the floor at 0 and the reader's full context. The reader's refusal is trained
behaviour; these three are the only part of it that can be changed without retraining, and the
transcript and the metrics JSON record which of them were on.

``--hops learned`` (row A12) lets the reader ask for the next recall itself: after the first round
it emits a vector in the memory's own key space from its hidden state, the memory answers it, and
the entries that come back are added to the first round's -- never in place of them, and only
while the reader's context is under the size it was trained on. It needs a checkpoint with a
query head (`scripts/train_reader.py --hop-weight`) and refuses to run on one without, rather
than quietly doing a single recall. ``--hop-when`` says which look it runs on: ``second_look``
(the default) only re-asks the memory for a question the reader has just refused, because a hop
on every question costs A1 0.09 by adding a distractor to questions the first look had already
answered (`docs/log/mind-eval-hop3.md`); ``always`` is the ungated behaviour that run measured.
``/why`` marks what the query found with ``hop 2 via query, second look``, naming the look, and
says when the hop is configured but never fires (``--hops learned --no-second-look``).
``--hop-when during`` is row A31's hop inside the answer's own decode, and ``--hop-fire
call:@docs/log/a31-call-tau.json`` fires it where the reader's trained call head says so, at the tau
the pre-registered rule wrote into that file; the metrics record the rule, the file's sha256 and
each answer's ``call_prob``, ``call_fired``, ``hop_steps`` and ``hop_added``.

Only a turn a model answered enters the ``--history`` window (2026-09-28): a told fact lives in
the memory, and its "Noted." in the window taught the chat model to say "Noted." to conversation.

``--answer-tells`` (row **A43**, decision 35, off by default) answers a told turn: a turn every piece
of which went to tell keeps "Noted." (or "I know.") as its opening, streamed at once, and the chat
route then answers the whole message with the conversation's history and its recall, streamed after
it. So "google sheets", the answer to the assistant's own "Excel or Google Sheets?", is answered and
not only noted. The writes are exactly the flag off's. Such a turn enters the window as what the model
said, without the acknowledgement, for the reason above. It needs the assistant route, and it is
refused beside ``--clarify``, ``--tools`` and ``--answerer bridge`` (whose ask route reads that window);
the header and the metrics name it only when it is on. ``--answer-tells v2`` is row **A43 v2**: the
same, with the continuation asked with the plain chat prompt (the identity line alone) when its recall
shows nothing; ``--answer-tells`` alone, or ``v1``, is A43 as it was measured.

``--paste-mode verbatim`` or ``document`` (row **A42 v2**, decision 36, off by default) adds ``/paste``:
the lines after it, up to a line ``/end``, are one block, kept as a paste (`Mind.tell_paste`): every
sentence and line one entry, each table row with its header attached, the write gate bypassed, the
words kept. Each line arrives as a turn of its own (the relay's ``jobctl chat`` sends one line per send
and waits for the prompt, which is printed for every line), and nothing is said until ``/end``. A
recalled pasted entry is shown to the chat model as its words (``verbatim``) or as its paste's lines in
order within 1,000 tokens (``document``), and a question whose recall hits one is answered on the chat
route. A paste is not a turn a model answered, so it does not enter the window. It needs the assistant
route; the header and the metrics name it only when it is on, and with it off ``/paste`` is an unknown
command, as before.

``--wall-clock --doc-cards`` (row **A52** slice 1, decision 44, off by default) dates the memory's ticks with the wall
clock and keeps a card for every ``/paste`` (needs ``--paste-mode document``): a rule title, the first two sentences as
its gist, the date and the size, in a store saved beside the memory (``<memory>.docs.npz``) that keeps every pasted
line whatever the memory evicts. The paste's reply names its title, ``/docs`` lists the cards, ``/forget doc <id>``
deletes a whole document and its entries, and a document the chat route shows is headed by its card and today's date.
``--doc-cards model`` asks the chat model for the gist. ``--doc-refs`` (slice 2) reads "the book I pasted a week ago",
resolves it over the cards and keeps a focus; a question is asked as a reading of the document only on a turn that
resolves to one. ``--doc-notes rule`` (slice 3; ``sim:<tau>`` and ``margin:<tau>`` are options) writes told news about
the focused document as a dated note on it and names the document in the acknowledgement. The header, the metrics and
each turn name them only when on.

``--no-system-on-tasks`` (row **A38 step 8**, off by default) asks a task turn that recalls nothing with **no
system message**, the turn and its history alone, as plain Qwen3 is asked: any system message takes Qwen3-1.7B out
of the thinking it does on a bare turn (A38 step 7's diagnosis). A task turn is one the whole-turn plan reads whole
or a one-sentence request, and not about the assistant itself (`system.task_turn`); greetings, identity questions,
a turn that shows an entry and a told turn's continuation keep their prompt. It needs ``--whole-turn`` and is
refused beside ``--clarify`` and ``--tools``; the header, the metrics and each turn name it only when it is on.

``--no-system-on-impersonal-tasks`` (row **A38 step 9**, off by default, not with ``--no-system-on-tasks``) is step
8's flag with one exception: a task turn about the user (`system.about_the_user`: a first-person word, or "you"
before a verb of remembering) keeps its system message and the honesty rule in it, which steps 7 and 8 found is what
keeps the model from inventing a user's life on a personal request. It has step 8's needs and refusals, and the header, the metrics and each turn (with
``about_user`` beside ``task_turn``) name it only when it is on.

``--keep-told-text`` (decision 38, "Memory continuity", off by default) keeps every told sentence beside
its entry in the memory file, as an archive that **no route reads**: no answer, no ``/why``, no chat
prompt. Its one use is to re-encode the memory when the reader changes, because the stored latents are
this reader's own states and die with it; ``scripts/memory_export.py`` writes the archive out. A sentence
goes with its entry: ``/forget``, a newer value superseding it, a merge into an older twin or eviction
from the buffer drops the words too. The header and the metrics name it only when it is on.

``--reader text`` (decision 46, row A54; ``latents`` by default) makes an asked question's reader the
text-trained ``--text-checkpoint``, built on the latent reader's own base weights so one card holds both,
and hands it each recalled entry's archived words (so it needs ``--keep-told-text``); an entry with none,
such as one told before the archive, gets the latent reader's reconstruction. ``--text-reads`` says whose
call fetches during the answer, and ``--checks-read`` what the binding, attribute and snap checks read.
The chat route, ``/why`` and the prompts are unchanged. The header, the metrics, the transcript and each ask
name the text reader only when it is on: absent means the latent reader read, as for every flag here.

``--compose`` (row A11) turns on composition at sleep: every sleep replays what is new with its
nearest neighbours and writes a composite entry carrying both facts, so a two-hop question later
needs one recall. It is off by default and it is not free -- a sleep then costs two reader
reconstructions and an encode per composite -- so a chat that sleeps on the clock
(``--sleep-every``) pays for it in that turn; A9's bounds were measured without it. ``/why``
marks an inferred entry with the two entries it was inferred from, and ``/forget`` on a parent
takes its composites with it -- as does telling it something that changes what a parent says,
because a conclusion may not outlive the fact it was drawn from. A composite is read in its own
``--compose-slots`` slots, after the question's own ``-k`` told entries and never in place of
one, so turning composition on cannot cost a told fact its answer.

``--answerer bridge`` (row **A14**, decision 16) keeps the memory exactly as it is and changes
only who puts the recall into words: the reader reconstructs the entries a question recalled and
an instruct model (``--bridge-lm``, `Qwen/Qwen2.5-1.5B-Instruct` by default) answers from them in
sentences, with the question and the last ``--history`` turns. The store still holds no text --
every word that model sees came out of the reader -- and ``/why`` shows exactly those
reconstructions. It needs a GPU and about 3 GB beside the reader, so it is **not** what runs on
the four-core box A9 measures: A14's own bound is 3 s per turn on the laptop. ``--answerer
reader`` is the default and is the system every number before 2026-09-19 was produced with.

``--bridge-grounding`` is the floor under how much of an answer had to be in front of the model:
A14's first transcript fabricated on three of thirty turns, each time where nothing relevant was
recalled, so a non-refusal whose content words are mostly absent from the reconstructions, the
question and the recent turns is replaced by "I don't know." -- which is what the rubric wanted
there, and which also makes ``--second-look`` re-ask the memory. The metrics keep what the model
actually said (``bridge_raw`` in each ask) so the check's price can be counted; ``/why`` prints
it after a replaced answer, and ``--bridge-grounding 0`` turns the check off.

``--bridge-gate reader`` (the default) is the other half of that: the check above is lexical and
cannot see an answer made of words the memory holds but does not say, which is how the bridge
came to answer 0.725 of never-told questions in the suite against the reader's 0.377
(`docs/log/mind-eval-bridge.md`). So the reader answers first and **its** refusal is the turn's
refusal, the bridge never being asked that question; ``/why`` says when that happened, the
metrics count it, and ``--bridge-gate none`` is the ungated bridge the first run measured.

``--bridge-collapse`` (the default) shows it **one told entry per topic**: among what a question
recalled, a told entry with a newer told entry inside the memory's ``topic_sim`` of its address
is not reconstructed. Recency is the memory's job -- it supersedes by that threshold at sleep --
and an instruct model handed the old value and the new one, oldest first and told the later is
current, still answers from the older a third of the time (0.315 against the latent reader's
0.183, `docs/log/mind-eval-bridge-rescored.md`). So after "I live in Veldhorst." and "I have
moved to Almen.", the bridge is shown the second alone. ``/why`` lists both and marks the one
that was collapsed, with what collapsed it; ``--no-bridge-collapse`` is the whole recall, which
is what the first two bridge runs were measured on. The reader path is untouched at either
setting: it was trained to resolve recency itself from the order it is given.

``--bridge-lm self`` (decision 20) is the same three routes with **one model**: the reader is
Qwen2.5-1.5B-Instruct with two LoRA adapters, and a second copy of it does not fit the laptop's
6 GB, so a chat turn runs the reader's own weights with the adapters switched off and no memory
in front of them -- which is that instruct model exactly as it was published. It can be named
beside ``--answerer reader``, and then memory questions are answered by the reader's own
attention over its entries (the configuration every A1-A5 number is measured at) while greetings,
requests and tasks are answered by the same file as an assistant. ``--phrase`` (on by default
with it) completes the arrangement: a reader answer is a span, so the same model is asked to
write that span as one plain sentence and the sentence is kept only if it still **contains** the
span. The metrics record both, and ``/why`` prints the span under a phrased answer.

``--assistant`` (decision 18, and **on by default wherever a model that can converse is
loaded**) gives a turn a third route. Until 2026-09-20 a line was a question or it was a fact,
because the benchmark has
those two; the user's first session showed what that costs an assistant -- "hello" was written
as a fact, the gate refused it and the reply was "I did not keep that.", and "can you help me?"
was asked of the memory, the reader refused it in 0.34 s and the instruct model was never
asked. So a greeting, a request or a task ("write two sentences about my cat", "summarise what
you know about my job") now goes to the bridge as a plain assistant with the same recall in
front of it, and **neither the reader's gate nor the grounding replacement**: a task answer is
not a memory claim. Questions about the user's own life keep the memory path and its refusals.
The routing is `jepa.mind.system.route` plus the write gate's own verdict -- a line the gate
rejects was not a fact, and is answered as conversation instead of refused. Each turn's route is
in the transcript's metrics and counted per route in the ``a14`` block; a chat reply that
recalled something and used none of it is marked ``(not from memory)`` in the transcript.
``--no-assistant`` is the two-route chat every transcript before this date was produced with,
and is forced wherever no model that can converse is loaded.

``--tools`` (row **A17**, decision 25, and **off unless it is asked for**, 2026-09-21) lets a
chat turn call the memory and two small utilities through the base model's own
function-calling format: ``recall``, ``remember``, ``forget``, ``explain``, ``calculate`` and
``today`` (`jepa.mind.tools`). So a task can look a fact up in the middle of being done, a sum
over two told prices is arithmetic and not a guess, and something the user says inside a task is
stored -- by a ``remember`` call, which is the **only** way a chat turn can write the memory. At
most three calls a turn; each call and its result is in the transcript above the reply and in the
metrics' ``a14`` block, and a call the model did not make is never recorded, because the record is
parsed out of what it said. ``--no-tools`` is the chat route of decision 18 exactly, which is
A17's floor arm, and tools are forced off where there is no model that can converse or where
``--no-assistant`` leaves no chat turn for them to fire on.

``--script`` runs a file of turns with no terminal and writes the markdown transcript A9 asks
for, with the seconds each turn took. A9's four numbers are printed at the end of every run and
written as JSON by ``--metrics``, each beside the bound it is read against: peak RSS under 2 GB,
model load under 45 s, the **first answer after the load** under 15 s, every later turn under
10 s. The load has its own bound and is not inside the answer's since the 2026-09-18 amendment
in `docs/plan/endgame.md`: loading is a property of the machine, the answer is a property of the
system.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import eval_reader as ER  # noqa: E402  peak_rss_mb and git_head: one implementation
from jepa.mind.bridge import (DEFAULT_GROUNDING, DEFAULT_HISTORY, DEFAULT_MAX_NEW_TOKENS,  # noqa: E402
                              DEFAULT_MODEL, LOOP_NGRAM, LOOP_REPEATS, MAX_TOOL_CALLS, SELF_LM)
from jepa.mind.tools import tool_counts  # noqa: E402  row A17: the per-tool count, one implementation
from jepa.mind.tools import MAX_RECALL_K  # noqa: E402  row C1: the recall-k cap, read where /recall parses k
from jepa.mind.tools import PROMPT_TODAY, TOOL_PROMPTS, ToolProtocol  # noqa: E402  row A45's protocol
from jepa.mind.system import (ANSWER_TELLS_OFF, ANSWER_TELLS_ON, ANSWER_TELLS_V2,  # noqa: E402
                              ANSWERERS, ASK, BRIDGE, BRIDGE_GATES, CHAT,
                              CORRECTORS, CORRECT_DENOISE, CORRECT_OFF, DEFAULT_ANSWERER, DEFAULT_BRIDGE_COLLAPSE,
                              DEFAULT_BRIDGE_GATE, DEFAULT_CORRECT, DEFAULT_HOP_MIN_SIM,
                              DEFAULT_HOP_WHEN, DEFAULT_TELL_UNIT, HOP_PLACES, HOP_WHEN, LEARNED,
                              NO_SYSTEM_IMPERSONAL, PASTE_DOCUMENT, PASTE_VERBATIM, READER,
                              ROUTES, SELF_CHAT_RECONSTRUCT, SELF_CHAT_VERBATIM, SELF_CHATS, SELF_ROUTE_V1,
                              SELF_ROUTE_V3, SELF_ROUTE_V4, SELF_ROUTES, TELL, TELL_RETIRE, TELL_SENTENCE,
                              TELL_UNITS, TELL_VOICE_OFF, TELL_VOICES, WHOLE_TURN_L1, WHOLE_TURN_RULES, WHOLE_TURN_V1,
                              Mind, ack_outcome, hop_fire_text, parse_hops, whole_turn_fingerprint,
                              whole_turn_l1_fingerprint)
# Decision 46 (row A54): who reads an asked question's recall.
from jepa.mind.system import (CHECKS_READ, CHECKS_WORDS, READER_FORMS, READER_LATENTS, READER_TEXT,  # noqa: E402
                              TEXT_AFTER_FETCH, TEXT_READS)
# Decision 63: the ask route as A55-simple's R3 (`jepa.mind.simple`), behind --memory-mode simple; P5's chat notes.
from jepa.mind.simple import MEMORY_MODES, SIMPLE as MEMORY_SIMPLE, plain_reply  # noqa: E402
from jepa.mind.system import CHAT_NOTES, CHAT_NOTES_LATENT, CHAT_NOTES_SIMPLE  # noqa: E402

# `jepa.mind.reader.CPU_WEIGHTS`, written out rather than imported: importing that module here
# would pull torch in before the clock starts, and the load time this script reports is meant to
# be the whole wait, torch included. `load_reader` validates the value it is given anyway.
CPU_WEIGHTS = ("float32", "float16", "int8")
# Rows A33 routing v3 and v4: each learned self route's head, read from here unless --self-route-head
# names another, and what writes it.
SELF_ROUTE_HEADS = {SELF_ROUTE_V3: "checkpoints/mind-self-route.npz", SELF_ROUTE_V4: "checkpoints/mind-self-route-v4.npz"}
SELF_ROUTE_HEAD_WRITERS = {SELF_ROUTE_V3: "scripts/train_self_route.py",
                           SELF_ROUTE_V4: "scripts/self_route_probe.py --mode fit"}
# Row A41 L1: the learned whole-turn route's head, read from here unless --whole-turn-head names another.
WHOLE_TURN_HEAD = "checkpoints/mind-whole-turn-L1.npz"
# Row A9's four bounds, as amended 2026-09-18 (`docs/plan/endgame.md`): "under 2 GB; model load
# under 45 s and first answer under 15 s after it, later turns under 10 s".
A9_RSS_MB = 2048.0      # "under 2 GB"
A9_LOAD_S = 45.0
A9_FIRST_ANSWER_S = 15.0
A9_TURN_S = 10.0
# Row A14's own per-turn bound, on the laptop GPU and not on this box (decision 16: the bridge
# does not fit the four-core VPS, so A9's bounds do not apply to it and this one does).
A14_TURN_S = 3.0
# Row A39's two bounds (pre-registered 2026-09-30): a streamed chat turn is bounded by its first
# byte and not by the whole turn, and the card must keep headroom under its 6 GB.
A39_FIRST_BYTE_S = 3.0
A39_GPU_MB = 5600.0
HELP = """  /sleep            consolidate now and save the memory
  /status           stores, counts and the last sleep
  /why <question>   what that question recalls, and what each entry reconstructs to
  /forget <id>      delete one entry
  /help  /quit"""
# Row A42 v2: the one more line `/help` prints with --paste-mode on, and the commands that open and close a
# paste. The paste modes chat.py offers (row A42 v2's "latent" is an experiment's arm, not a product setting).
PASTE_HELP = "  /paste ... /end   keep the lines between them as one block, word for word"
PASTE_OPEN, PASTE_CLOSE = "/paste", "/end"
# Row C1 (FFT memory API): a command that is an API operation emits its result as ONE line beginning
# with this prefix and then compact `json.dumps(...)`, so `tools/fftweb/fft_web.py` can pick it out of
# the printed turn unambiguously (it mirrors this literal, as it does PASTE_OPEN/PASTE_CLOSE).
FFT_OP_PREFIX = "[fft-op] "
# Row A52: the two more lines `/help` prints with --doc-cards on.
DOCS_HELP = ("  /docs             the documents pasted, with their cards\n"
             "  /forget doc <id>  delete a whole document and its entries")
CHAT_PASTE_MODES = (PASTE_VERBATIM, PASTE_DOCUMENT)
# Row A43's versions as `--answer-tells` names them, and the `Mind` setting each is: v1 is ``True``, as
# every A43 run passed it, so its artefacts stay the bytes they were; v2 is row A43 v2's ``"v2"``.
ANSWER_TELLS_VERSIONS = {"v1": True, "v2": ANSWER_TELLS_V2}


def bridge_line(s: dict) -> str:
    """Which model answers a chat turn and whether it phrases the reader's spans (decision 20).

    ``self:<lm>`` is the reader's own language model with its LoRA adapters switched off, which
    is not a second model and not the reader either: the same weights, read as the instruct model
    they were published as, with no memory in front of them. Saying so in as many words is the
    point -- a transcript in which one 1.5B model does all three routes and one in which two
    models split them are different systems and cost very differently.
    """
    name = s["bridge_lm"]
    info = s.get("bridge") or {}
    how = ("the reader's own model with its adapters off, no second model loaded" if info.get("reader_lm")
           else "loaded beside the reader")
    phrased = info.get("n_phrased", 0)
    return (f"{name} ({how})"
            + (f"; phrasing on: {phrased} span(s) written as sentences, {info.get('n_phrase_dropped', 0)} dropped "
               "for losing the span" if s.get("phrase") else "; phrasing off: answers are spans"))


def render_status(mind: Mind, assistant: bool = False) -> str:
    s = mind.stats()
    m = s["memory"]
    last = s["last_sleep"]
    gate = "a trained worth scorer is attached" if m["has_worth_scorer"] else "no worth scorer: every line is admitted"
    inferred = m["n_fast_inferred"] + m["n_slow_inferred"]
    # Composites whose evidence changed under them and which were therefore deleted: the rule
    # that keeps a conclusion from outliving the fact it was drawn from (`memory.py`, row A11).
    stale = sum(m[f"n_composites_dropped_{name}"] for name in ("superseded", "updated", "evicted"))
    lines = [f"  encoder   {s['encoder_id']}",
             # The vectors in use, not the matrices the stores preallocated: the allocated number
             # read 20.1 MiB for a memory whose file was 3.3 MB (`docs/log/2026-09-19.md`).
             f"  stores    fast {m['n_fast']}, slow {m['n_slow']}  ({m['bytes_used'] / 2 ** 20:.1f} MiB of vectors "
             f"in {m['bytes_allocated'] / 2 ** 20:.1f} MiB allocated)"
             + (f"; {inferred} of them inferred ({m['n_fast_inferred']} fast, {m['n_slow_inferred']} slow)"
                if inferred else ""),
             f"  clock     t={m['now']}, {m['n_sleeps']} sleep(s), {m['new_since_sleep']} new since the last",
             f"  seen      {m['n_observed']} sentences: {m['n_stored']} stored, {m['n_strengthened']} strengthened, "
             f"{m['n_updated']} updated, {m['n_rejected']} rejected",
             f"  sleep did {m['n_consolidated']} consolidated, {m['n_superseded']} superseded, {m['n_merged']} merged, "
             f"{m['n_evicted']} evicted, {m['n_forgotten']} forgotten by hand",
             f"  gate      {gate}",
             f"  recall    k={s['k']}, {s['hops']} hop(s)"
             + (f" (expand_k={s['expand_k']}, decay={s['expand_decay']})" if s["hops"] == 2 else "")
             + (f" (the reader emits the second key; hop_k={s['hop_k']}, floor {s['hop_min_sim']}, "
                f"hop_when={s['hop_when']}: runs {s['hop_runs']})"
                if s["hops"] == LEARNED else "")
             + f", floor {s['recall_min_sim']}, at most {s['max_entries']} entries to the reader",
             f"  refusal   abstain threshold {s['abstain_threshold']}"
             + (", second look on" if s["second_look"] else ", no second look"),
             # Row A14: which of the two answerers is in front of the same memory, and what it
             # is. A transcript is read against a rubric that differs by this line.
             f"  answerer  {s['answerer']}"
             + (f": the reader reconstructs and {s['bridge_lm']} answers in sentences "
                f"(up to {s['bridge']['max_new_tokens']} new tokens, {s['bridge']['max_history']} turns of history; "
                + (f"grounding floor {s['bridge']['grounding']}, {s['bridge']['n_replaced']} answer(s) replaced "
                   "by the refusal so far" if s["bridge"]["grounding"] > 0 else "no grounding check")
                # Which refusal decides whether it is asked at all (row A14): a transcript's
                # never-told turns are the gate's work as much as the bridge's. And which entries
                # it is shown: a transcript's changed-fact turns are the collapse's as much.
                + ("; the reader's own refusal gates it" if s["bridge_gate"] == READER else "; ungated")
                + ("; one told entry per topic" if s["bridge_collapse"] else "; the whole recall") + ")"
                if s["answerer"] == BRIDGE else
                " (the latent reader answers; a bridge is loaded and answers only when it is asked for)"
                if s["bridge_lm"] else " (the latent reader answers: a span or a refusal)"),
             # Decision 20: which model the chat route uses, and whether it also writes the
             # reader's spans out as sentences. A transcript is read differently by both -- a
             # sentence where every earlier run has a span is this line and not a new reader.
             f"  chat lm   " + (bridge_line(s) if s["bridge_lm"] else "none: there is no model that can converse "
                                "here, so every turn is a fact or a memory question"),
             # Decision 18: which routes a turn can take here. A transcript is read differently
             # by it -- with the assistant off, every greeting is a fact the gate refused.
             f"  routing   " + (f"assistant on: tell, ask or chat ({s['n_conversed']} turn(s) answered as "
                                "conversation so far); a line the gate rejects is answered, not refused"
                                if assistant else
                                "assistant off: a question is asked of the memory, anything else is told to it"),
             # Row A19: whether an answer here is the reader's first pass or that pass re-read
             # against the memory. It replaces what is said, so it belongs on the status line
             # beside the two settings above that change how a transcript reads.
             # Row A17: which tools a chat turn could call here, and what it has called so far.
             # A transcript is read differently by it -- a turn that gives the day's date with
             # tools on read a clock, and with them off said a number out of its weights.
             f"  tools     " + (f"{', '.join(s['tools']['names'])} (at most {MAX_TOOL_CALLS} calls a turn; "
                                f"{s['tools']['n_calls']} call(s) so far, {s['tools']['n_errors']} refused: "
                                + (", ".join(f"{name} {n}" for name, n in s["tools"]["counts"].items() if n)
                                   or "none yet") + ")"
                                if s["tools"] else "none: a chat turn answers from what it was given and "
                                "cannot look anything up"),
             f"  correct   " + (f"{s['correct']}: an answer that is not a refusal is re-read beside the "
                                "reconstructions of what it recalled and its names, codes and numbers "
                                "pulled onto the memory's own spelling"
                                if s["correct"] != CORRECT_OFF else
                                "off: an answer is the reader's first pass, as in every run before 2026-09-21"),
             f"  compose   " + (f"on: {s['compose']['k']} neighbours above {s['compose']['min_sim']}, strength "
                                f"{s['compose']['strength']}, at most {s['compose']['max']} per sleep, "
                                f"{s['compose_slots']} reserved slot(s) at recall "
                                f"({m['n_composed']} written, {m['n_compose_duplicate']} skipped as duplicates, "
                                f"{stale} dropped when their evidence changed)"
                                if s["compose"]["on"] else "off: nothing is inferred at sleep")]
    if last:
        lines.append(f"  last sleep at t={last['at']}: consolidated {last['consolidated']}, superseded "
                     f"{last['superseded']}, merged {last['merged']}, evicted {last['evicted']}, kept {last['kept']}"
                     + (f", composed {last['composed']} ({last['composed_consolidated']} of them consolidated)"
                        if last["composed"] else ""))
    return "\n".join(lines)


def render_why(mind: Mind, question: str, last: list | None = None) -> str:
    """Each recalled entry: its id, where it lives, its cosine, and what the reader makes of its
    latents. A wrong answer with the right entry here is a reading failure; the same answer with
    an entry about something else is a retrieval failure.

    At ``--hops learned`` the entries the reader's own query found name the look they arrive on
    (`Mind.explain`), and a hop that is configured but can never fire says so before the rows: it
    is the one combination of three settings that looks like a working hop and is not.

    At ``--answerer bridge`` these reconstructions are not a view of the memory but the actual
    prompt: they are the words the instruct model answers from (row A14), so a wrong answer
    beside a right row here is the bridge's fault and a wrong row is the reader's.

    At ``--correct`` the reply is not the reader's first pass but that pass re-read against these
    very reconstructions (row A19), so the **draft** is printed above the rows: a draft repaired
    to what a row below spells is the mechanism working, and a right draft rewritten is its price,
    and neither can be seen from the reply alone.

    ``last`` is the answers to the turn just taken. When one of them was the same question and
    the grounding check replaced it, the refusal the user saw is explained here by what the model
    had actually said: without that line a replaced answer and a real refusal look identical, and
    the whole point of keeping ``bridge_raw`` is that the check's price can be seen. The same
    goes for the reader's gate (``--bridge-gate reader``): when it refused, the rows below were
    **not** shown to the bridge -- it was never asked -- and a reader of this page who assumed
    they were would blame the wrong model for the refusal. And for the recency collapse
    (``--bridge-collapse``): a row it kept out says so and says what collapsed it (`Mind.explain`),
    so a stale answer and an entry that was never in front of the model are told apart here.
    """
    if not question.strip():
        return "  /why needs a question"
    rows = mind.explain(question)
    head = ([f"  the hop never runs here: hops=learned with hop_when={mind.hop_when!r} and no second look, "
             "so this is one recall (--hop-when always, or --second-look)"]
            if mind.hops == LEARNED and mind.hop_runs == "never" else [])
    if mind.answerer == BRIDGE:
        head.append(f"  these reconstructions are what {mind.bridge.model_id} is given to answer from")
    for answer in last or ():
        if answer.question.strip().lower() != question.strip().lower():
            continue
        if answer.route == CHAT:
            # The third route (decision 18): the rows below were in front of the model, but as
            # context for a task and not as the answer to a memory question -- no gate decided
            # whether to reply and no grounding check could replace what it said. Which of them
            # it actually used is the one thing a reader of a chat turn wants.
            head.append(f"  that turn took the chat route: {mind.bridge.model_id} was asked as a plain assistant, "
                        "with no reader gate and no grounding check, and these rows were its context"
                        + ("" if answer.from_memory is None else
                           "; the reply used what was recalled" if answer.from_memory else
                           "; the reply used none of it (not from memory)"))
        if answer.bridge_gated:
            head.append(f"  the reader's gate refused that question, so {mind.bridge.model_id} was never asked it "
                        f"and the rows below are a view of the memory and not its prompt "
                        f"(p_abstain {'-' if answer.p_abstain is None else f'{answer.p_abstain:.2f}'}; "
                        "--bridge-gate none asks it anyway)")
        if answer.bridge_replaced:
            head.append(f"  that answer was replaced by the refusal: only {answer.bridge_grounding:.2f} of its "
                        f"content words had been given to it (floor {mind.bridge.grounding}), and what it said was "
                        f"{answer.bridge_raw!r}")
        if answer.correction is not None:
            # Row A19: the reply is the *corrected* answer, so the draft it was corrected from is
            # the one thing a reader of this page cannot see, and it is exactly what the rows
            # below have to be judged against -- a draft repaired to what the memory spells is
            # the mechanism working, and a right draft rewritten is its price.
            draft = answer.correction.get("draft")
            head.append(f"  the reader's draft was {draft!r} and the corrector "
                        + (f"made it {answer.text!r}" if answer.correction.get("changed") else
                           f"left it ({answer.correction.get('reason')})"))
        if answer.phrase_kept is not None:
            # Decision 20: the reply was a sentence and the memory's answer was a span. Which
            # span is the one thing a reader of a phrased answer cannot see, and it is what the
            # rows below have to be judged against.
            head.append(f"  the reader's own answer was {answer.text!r}"
                        + (f" and it was phrased as {answer.phrased!r}" if answer.phrase_kept else
                           f"; the phrasing {answer.phrased!r} lost it, so the span was said instead"))
    if not rows:
        return "\n".join(head + [f"  nothing above the recall floor ({mind.min_sim}) for that, so it would say it "
                                 "does not know"])
    out = list(head)
    # Row A42 v2: a pasted entry is shown to the chat model as its kept words, so they are printed beside
    # the reconstruction. Looked up only with a paste mode on.
    pasted = mind.pasted([r.entry_id for r, _, _ in rows]) if getattr(mind, "paste_mode", None) is not None else {}
    for recall, text, where in rows:
        out.append(f"  #{recall.entry_id} {recall.store} sim={recall.sim:.3f} t={recall.t_first}..{recall.t_last}"
                   f" [{where}] -> {text!r}")
        if recall.debug_text is not None:
            out.append(f"      (written from: {recall.debug_text!r})")
        if recall.entry_id in pasted:
            got = pasted[recall.entry_id]
            out.append(f"      (pasted, paste {got['paste']}"
                       + (f", kept word for word: {got['text']!r})" if got["text"] is not None else ", no words kept)"))
    return "\n".join(out)


def save(mind: Mind, memory_path: str | None) -> str:
    if not memory_path:
        return ""
    Path(memory_path).parent.mkdir(parents=True, exist_ok=True)
    mind.save_memory(memory_path)
    return f"  memory saved to {memory_path} ({mind.memory.stats()['bytes_used'] / 2 ** 20:.1f} MiB of vectors)"


def command(mind: Mind, line: str, *, memory_path: str | None, last: list | None = None,
            assistant: bool = False) -> tuple[bool | None, str]:
    """Run a slash command. ``(True, ...)`` to quit, ``(False, output)`` when it was handled,
    ``(None, "")`` when the line is not a command at all.

    ``last`` is the answers to the turn before this command, which only ``/why`` reads, and
    ``assistant`` is this run's routing, which only ``/status`` prints: both are settings of the
    *chat* and not of the ``Mind``, so they travel as arguments rather than through `Mind.stats`.
    ``/paste`` is not run here: it reads the lines after it (`read_paste`), which only the loop can.
    """
    if not line.startswith("/"):
        return None, ""
    verb, _, rest = line.partition(" ")
    verb = verb.lower()
    if verb in ("/quit", "/exit", "/q"):
        return True, ""
    if verb == "/help":
        # Row A42 v2: /paste is listed only where it runs; row A52's /docs by the same rule.
        return False, (HELP + ("\n" + PASTE_HELP if getattr(mind, "paste_mode", None) is not None else "")
                       + ("\n" + DOCS_HELP if getattr(mind, "docs", None) is not None else ""))
    if verb == "/status":
        return False, render_status(mind, assistant)
    if verb == "/why":
        return False, render_why(mind, rest, last)
    if verb == "/docs" and getattr(mind, "docs", None) is not None:
        return False, render_docs(mind)
    if verb == "/forget" and getattr(mind, "docs", None) is not None and rest.split()[:1] == ["doc"]:
        # Row A52: a whole document and every entry of it, because a deletion must reach every copy.
        target = rest.split()[1:2]
        try:
            doc_id = int(target[0])
        except (IndexError, ValueError):
            return False, f"  /forget doc needs a document id (/docs lists them), got {' '.join(target)!r}"
        gone = mind.forget_doc(doc_id)
        return False, (f'  document #{doc_id} "{gone["title"]}" is gone, with {gone["entries"]} entries'
                       if gone else f"  no document #{doc_id}")
    if verb == "/sleep":
        report = mind.sleep()
        out = (f"  consolidated {report.consolidated}, superseded {report.superseded}, merged {report.merged}, "
               f"evicted {report.evicted}, kept {report.kept}")
        if report.detail.get("composed"):
            out += (f", composed {report.detail['composed']} "
                    f"({report.detail.get('composed_consolidated', 0)} of them consolidated)")
        return False, "\n".join(x for x in (out, save(mind, memory_path)) if x)
    if verb == "/forget":
        try:
            eid = int(rest.strip())
        except ValueError:
            return False, f"  /forget needs an entry id, got {rest.strip()!r}"
        return False, (f"  entry #{eid} is gone" if mind.forget(eid) else f"  no live entry #{eid}")
    if verb == "/recall":
        # Row C1: the FFT ask route as an operation -- the told-text of what `query` recalls, with id and
        # cosine, as one `FFT_OP_PREFIX` line fft_web.py reads. `explain` is the no-touch public view of the
        # store (tools.recall's choice: a browse must not consolidate), so this cannot count as a use.
        query, k = rest, None
        head, _, tail = rest.rpartition(" ")
        if tail.startswith("k=") and tail[2:].isdigit():  # k is an explicit trailing `k=5`, never a bare trailing
            query, k = head, int(tail[2:])                # number, so a query that ends in one ("day 17") keeps it
        query = query.strip()
        if not query:
            return False, FFT_OP_PREFIX + json.dumps({"op": "recall", "error": "recall needs a query"})
        want = None if k is None else max(1, min(int(k), MAX_RECALL_K))  # mirror tools.py:602
        rows = mind.explain(query, k=want)
        entries = [{"id": int(r.entry_id), "text": text, "score": round(float(r.sim), 4), "store": str(r.store)}
                   for r, text, where in rows]
        # vibe is deliberately None here: it is Qwen's one-line fit read, bridge-only and not available CPU-side.
        return False, FFT_OP_PREFIX + json.dumps({"op": "recall", "entries": entries, "vibe": None})
    if verb == "/remember":
        # Row C1: the FFT tell route as an operation -- one line through the write gate (`Mind.tell`, the only
        # gated path), returning the ids written and a human ack, so a rejection is never dressed up as a save.
        line_text = rest.strip()
        if not line_text:
            return False, FFT_OP_PREFIX + json.dumps({"op": "remember",
                                                      "error": "remember needs something to store"})
        writes = mind.tell(line_text)
        stored = [{"id": int(w.entry_id), "action": str(w.action)}
                  for w in writes if w.entry_id is not None and w.action != "rejected"]
        if not writes:
            ack = "There was no sentence in that, so nothing was stored."
        else:
            said = []
            for w in writes:
                if w.action == "rejected":
                    said.append("the write gate judged that not worth keeping, so it was not stored")
                elif w.action == "strengthened":
                    said.append(f"already known as #{w.entry_id}; that memory was strengthened")
                elif w.action == "updated":
                    said.append(f"that changed what #{w.entry_id} said and the memory now holds the new version")
                else:
                    said.append(f"stored as #{w.entry_id}")
            ack = "; ".join(said).capitalize() + "."
        return False, FFT_OP_PREFIX + json.dumps({"op": "remember", "stored": stored, "ack": ack,
                                                  "actions": [str(w.action) for w in writes]})
    return False, f"  unknown command {verb}; /help lists them"


def read_script(path) -> list[str]:
    """One turn per line. Blank lines and lines starting with ``#`` are skipped, so a script can
    be annotated and still be exactly what was run."""
    return [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")]


def seeded_store(args):
    """The exchange store beside ``--memory``, and on its first open beside a memory file that already exists, begun
    with what that memory was told (decision 64's migration, `simple.ExchangeStore.seed`): otherwise every question
    the route answers about what was told before the move would be answered from nothing. No ``--memory``, or a memory
    file not yet written (every replay and demo), is a store as it was."""
    from jepa.mind.simple import ExchangeStore, seed_from_memory

    store = ExchangeStore(f"{args.memory}.exchanges.jsonl" if args.memory else None)
    if store.path is not None and not store.path.exists() and Path(args.memory).exists():
        n = seed_from_memory(store, args.memory)
        if n:
            store.save()
        if not getattr(args, "quiet", False):
            print(f"exchange store begun: {n} told sentences from {args.memory}'s told archive", flush=True)
    return store


def attach_simple(mind, args):
    """Decision 63's ask route (`jepa.mind.simple`, A55-simple's R3): a store of every exchange beside the memory file,
    keyed by the product's bge-small key on its own backbone, as R3 keyed (the encoder's ``encode`` also writes latents,
    a model pass a text), and answered by the base model with thinking under the shipped budget, adapters off
    (`bench_product.base_think_generate`, the call R3 and Co were measured with). Returns the store."""
    import bench_product as P
    import numpy as np

    from jepa.mind.encoder import DEFAULT_BACKBONE, Backbone
    from jepa.mind.simple import SimpleAnswerer

    store = seeded_store(args)
    bb = Backbone.from_pretrained(DEFAULT_BACKBONE, device=args.device)

    def key_fn(texts):
        texts = list(texts)
        return np.concatenate([bb(texts[i:i + 64])[2].float().cpu().numpy() for i in range(0, len(texts), 64)])

    def generate(prompts):
        return [P.strip_thinking_all(o["reply"]) for o in P.base_think_generate(mind.reader.model, list(prompts))]

    mind.simple = SimpleAnswerer(store, key_fn, generate, dates=getattr(args, "dates", False),
                                 update=getattr(args, "update_line", False))
    # P5: whether a chat call's told reconstructions are the store's words (`Mind._simple_notes`).
    mind.chat_notes = getattr(args, "chat_notes", CHAT_NOTES_LATENT)
    return store


def read_paste(first: str, next_line) -> tuple[list[str], bool]:
    """The block of a ``/paste`` (row A42 v2): the rest of its own line, if any, and then every line up
    to one that is ``/end`` alone, each read by ``next_line`` -- the script's next line, or ``input``
    with the chat's own prompt, so the relay's ``jobctl chat``, which sends one line per send and waits
    for that prompt each time, carries a block line by line. The lines and whether ``/end`` closed the
    block (False: the input ended first, and what came is the block)."""
    lines = [first] if first.strip() else []
    while True:
        line = next_line()
        if line is None:
            return lines, False
        if line.strip().lower() == PASTE_CLOSE:
            return lines, True
        lines.append(line)


def paste_reply(got, closed: bool, doc=None) -> str:
    """What a paste turn says: how many entries the block became, and under which paste; with row A52's card
    (``doc``), the title it was given, so a wrong title is seen at once."""
    n = len(got.sentences)
    if not n:
        return "Nothing was pasted, so nothing was kept."
    titled = "" if doc is None else f'"{doc.title}", '
    said = f"Kept what you pasted, word for word: {titled}{n} {'entry' if n == 1 else 'entries'} (paste {got.paste})."
    return said if closed else f"{said} The input ended before {PASTE_CLOSE}."


def render_docs(mind: Mind) -> str:
    """``/docs`` (row A52): every card, oldest first -- id, title, kind, date, size, notes -- and the focus."""
    from jepa.mind.docs import when_text

    tz = mind._now().tzinfo
    docs = list(mind.docs)
    if not docs:
        return "  no document has been pasted"
    out = [f"  {len(docs)} document{'s' if len(docs) != 1 else ''}, oldest first:"]
    for d in docs:
        notes = f", {len(d.notes)} note{'s' if len(d.notes) != 1 else ''}" if d.notes else ""
        out.append(f'  #{d.doc_id} "{d.title}" -- {d.kind}, pasted '
                   + ("before dates were kept" if d.made_at is None else when_text(d.made_at, tz))
                   + f", {d.n_units} lines, {d.n_words} words{notes}")
    focus = getattr(mind, "focus", None)
    if getattr(mind, "doc_refs", False):
        out.append("  in focus: " + ("nothing" if focus is None else
                                     f"#{focus.doc_id} ({focus.why}, {focus.turns_left} turns left)"))
    return "\n".join(out)


def vm_hwm_mb() -> float | None:
    """The kernel's own high-water mark for this process's resident set, in MB.

    ``resource.getrusage`` (`eval_reader.peak_rss_mb`) is the portable number and this is the one
    the box itself would show; they are read from the same accounting and are quoted together so
    that a disagreement is visible rather than averaged away. None off Linux.
    """
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return None


def turn_cell(turns: list[dict], kind: str | None = None, after: int = 0) -> dict:
    """Seconds over one kind of turn: n, median, max. Kinds are not pooled by default because a
    statement is an encode and a write and a question is an encode, a recall and a generation --
    different problems, and `CLAUDE.md` asks for the cells before the pool."""
    secs = sorted(t["seconds"] for i, t in enumerate(turns) if i >= after and (kind is None or t["kind"] == kind))
    if not secs:
        return {"n": 0, "median_s": None, "max_s": None}
    return {"n": len(secs), "median_s": secs[len(secs) // 2], "max_s": secs[-1]}


def reply_line(turn: dict) -> str:
    """One turn's reply as the transcript shows it, with the chat route's one mark.

    ``(not from memory)`` is appended when a turn took the chat route, recalled something and
    used none of it (`jepa.mind.system.Mind.converse`). It is the difference between an
    assistant that answered from what it was told and one that answered from its own weights
    with the memory in front of it, and a judge reading the markdown cannot otherwise see it.
    Nothing is marked where there was nothing to use: a request the memory has no bearing on is
    supposed to be answered without it.
    """
    text = turn["reply"].strip().replace(chr(10), "<br>")
    if any(a.get("route") == CHAT and a.get("from_memory") is False and a.get("n_recalled")
           for a in turn.get("asks", ())):
        text += " *(not from memory)*"
    return text


def turn_tool_calls(turn: dict) -> list[dict]:
    """Every tool call made on one turn, in order, over all of its answers (row A17).

    The records and nothing else: a turn's calls are what `jepa.mind.tools.ToolBox.run` recorded
    from what the model itself wrote, so a count taken here is a count of calls that happened.
    Reading the reply for the word "calculate" would credit a call nobody made, which is exactly
    what the row forbids.
    """
    return [record for answer in turn.get("asks", ()) for record in (answer.get("tool_calls") or ())]


def render_tool_call(record: dict, width: int = 64) -> str:
    """One call as the transcript shows it: ``[calculate("148 + 92") -> 240]``.

    Compact on purpose -- a judge reads thirty turns and the arguments matter more than the
    formatting -- and it says which of three things happened: a result, an error the tool
    returned, or a call the loop refused because the turn's budget was spent (``ran`` False), which
    is not the same as a call that failed and must not be read as one.
    """
    args = ", ".join(json.dumps(value, ensure_ascii=False) if isinstance(value, str) else str(value)
                     for value in (record.get("arguments") or {}).values())
    what = record.get("result") if record.get("error") is None else record.get("error")
    said = " / ".join(str(what or "").splitlines()) or "-"
    if len(said) > width:
        said = said[:width - 3] + "..."
    mark = "" if record.get("ran") else "not run: "
    return f"[{record.get('name')}({args}) &rarr; {mark}{said}]"


def writes_line(writes: list[dict]) -> str:
    """A turn's writes as the transcript shows them: ``stored; updated (was: My dog is Pim.)``.
    The old value is the reader's reconstruction, garbled or not, because the judge rules on it."""
    def one(w: dict) -> str:
        was = f" (was: {w['old']})" if w.get("old") else ""
        moved = " (answered as conversation)" if w.get("route") not in (None, TELL) else ""
        return f"{w['outcome']}{was}{moved}"

    return "; ".join(one(w) for w in writes)


def tool_line(turn: dict) -> str:
    """A turn's calls as one markdown line, or "" when it made none."""
    calls = turn_tool_calls(turn)
    return ("*" + " ".join(render_tool_call(c) for c in calls) + "*") if calls else ""


def route_counts(turns: list[dict]) -> dict:
    """How many turns took each route (decision 18), commands excluded: they take none.

    ``mixed`` is a turn whose sentences did not agree -- "I live in Oslo. Write me a note." --
    which is one line and two routes, and is counted as itself rather than as either.
    """
    counts = {name: 0 for name in (*ROUTES, "mixed")}
    for turn in turns:
        name = turn.get("route")
        if name in counts:
            counts[name] += 1
    return counts


def converses(header: dict) -> bool:
    """Did this run have a model that can hold a conversation in it?

    Which decides the bounds the run is read against. A9's four numbers are the four-core box's
    and a bridge does not run there (decision 16); since decision 20 a run may answer memory
    questions with the latent reader and still carry a conversational model -- ``--answerer
    reader --bridge-lm self`` -- and it is on the laptop GPU, where A14's per-turn bound is the
    one that means anything and a 4 GB resident set is not a failure of anything.
    """
    return header.get("answerer") == BRIDGE or bool(header.get("bridge_lm"))


def render_transcript(turns: list[dict], header: dict) -> str:
    first = header.get("first_answer_s")
    first_s = "-" if first is None else f"{first:.1f} s"
    later = header.get("later_turn_max_s")
    later_s = "-" if later is None else f"{later:.2f} s"
    secs = sorted(t["seconds"] for t in turns)
    n = len(turns)
    how = f"{header.get('cpu_weights', 'float32')} base weights"
    # The retrieval and refusal settings belong in the transcript's own header: two runs of this
    # script differ by them and by nothing else a reader of the markdown can see.
    knobs = (f"k={header.get('k')}, hops={header.get('hops')}, recall floor {header.get('recall_min_sim')}, "
             f"abstain threshold {header.get('abstain_threshold')}"
             + (f", hop_when={header.get('hop_when')} (the hop runs {header.get('hop_runs')})"
                if header.get("hops") == LEARNED else "")
             # Row A31: the call route's rule and where its tau came from, which is what makes a
             # during-decode transcript a different system from a second-look one.
             + (f", fire {header.get('hop_fire')}"
                + (f" (tau from {header['hop_fire_from']['path']})" if header.get("hop_fire_from") else "")
                + f", place {header['hop_during'].get('place')}, max {header['hop_during'].get('max')}"
                if header.get("hops") == LEARNED and header.get("hop_during") else "")
             + (", second look on" if header.get("second_look") else "")
             + (", composition on" if header.get("compose") else "")
             + (f", answerer {header.get('answerer')} ({header.get('bridge_lm')} reading the reader's "
                f"reconstructions, {header.get('history')} turns of history, grounding floor "
                f"{header.get('bridge_grounding')}, bridge_gate {header.get('bridge_gate')}, "
                f"bridge_collapse {header.get('bridge_collapse')})"
                if header.get("answerer") == BRIDGE else ", answerer reader")
             # Decision 20: the model behind the chat route where the reader answers the memory,
             # and whether the reader's spans were written out as sentences. Two transcripts of
             # one script differ by exactly this and a reader of the markdown cannot see it.
             + (f" (conversation through {header.get('bridge_lm')}"
                + (", the reader's own model with its adapters off" if header.get("bridge_reader_lm") else "")
                + (", phrasing its spans into sentences" if header.get("phrase") else "") + ")"
                if header.get("answerer") != BRIDGE and header.get("bridge_lm") else "")
             + (f", bridge generations capped at {header.get('bridge_max_seconds')} s"
                if header.get("bridge_max_seconds") else "")
             # Row A39, only when set, so a transcript without it is the bytes it was.
             + (f", chat replies up to {header['bridge_chat_max_new_tokens']} tokens"
                if header.get("bridge_chat_max_new_tokens") else "")
             + (f", chat history within {header['history_tokens']} tokens" if header.get("history_tokens") is not None
                else "")
             + (", chat replies streamed with no clock" if header.get("stream") else "")
             + (", chat replies stopped when they loop" if header.get("loop_stop") else "")
             + (", chat replies thought out first (shown marked, never kept)" if header.get("think") else "")
             + (f", thinking closed and answered after {header['think_budget']} tokens"
                if header.get("think_budget") is not None else "")
             + (", a plain chat prompt when nothing is recalled" if header.get("plain_when_empty") else "")
             # Row A38 step 8, only when on.
             + (", a task turn asked with no system message when nothing is recalled (A38 step 8)"
                if header.get("no_system_on_tasks") else "")
             # Row A38 step 9, only when on.
             + (", a task turn not about the user asked with no system message when nothing is recalled (A38 step 9)"
                if header.get("no_system_on_impersonal_tasks") else "")
             + (f", a task read whole (A41 "
                f"{header['whole_turn'] if isinstance(header.get('whole_turn'), str) else 'v1'})"
                if header.get("whole_turn") else "")
             # Row A43, only when on: two transcripts of one script differ by exactly this.
             + (", a told turn answered after its acknowledgement (A43"
                + (" v2, a plain prompt when its recall shows nothing" if header.get("answer_tells") == ANSWER_TELLS_V2
                   else "") + ")" if header.get("answer_tells") else "")
             # Row A42 v2, only when on, by the same rule.
             + (f", /paste kept word for word and shown as {header['paste_mode']} (A42 v2)"
                if header.get("paste_mode") else "")
             # Decision 38, only when on, by the same rule.
             + (", told sentences archived for a re-encode and read by no route (decision 38)"
                if header.get("keep_told_text") else "")
             # Decision 46, only when on, by the same rule.
             + (f", asked questions read by the text reader {(header.get('text_checkpoint') or {}).get('path')} "
                f"({(header.get('reader') or {}).get('reads')}; decision 46)"
                if (header.get("reader") or {}).get("form") == READER_TEXT else "")
             # Row A33, only when on: what it said kept and asked, and by which route and flags. Two
             # transcripts of one script differ by exactly this.
             + (f", its own replies kept and asked (A33, route {header.get('self_route', SELF_ROUTE_V1)}"
                + (", verbatim" if header.get("self_verbatim") else "") + (", bind" if header.get("self_bind") else "")
                + (f", chat slot {header['self_chat']}" if header.get("self_chat") else "")
                + ")" if "self_memory" in header else "")
             # Row A19: whether every answer below is a first pass or a first pass re-read
             # against the memory. It replaces what the reply says, so a judge of these turns
             # has to see it in the header.
             + (f", correcting the readout with '{header.get('correct')}'"
                if header.get("correct") not in (None, CORRECT_OFF) else "")
             + (", assistant on (tell/ask/chat)" if header.get("assistant") else ", assistant off (tell/ask)")
             # Row A34: one phrase for the voiced arm and its mutant alike, so the judge is blind
             # to which of the two it is reading; the metrics JSON says which.
             + (", tell turns acknowledged by the model" if header.get("tell_voice") not in (None, TELL_VOICE_OFF)
                else "")
             # Row A17: whether a chat turn could look anything up. Two transcripts of one script
             # differ by exactly this -- it is the row's arm and its floor -- and a judge reading
             # the markdown cannot otherwise tell which of the two is in front of them.
             + (f", tools on ({', '.join(header['tools'])}, at most {MAX_TOOL_CALLS} calls a turn)"
                if header.get("tools") else ", no tools" if converses(header) else ""))
    # A9's bounds are a property of the four-core box; a model that converses does not run there
    # and row A14 carries its own (decision 16, `converses`). The header names the row this run
    # can be read against, so a transcript is never judged by bounds nothing measured it for.
    bounds = (f"Acceptance row A14 asks for at most {A14_TURN_S:.0f} s per turn on the laptop GPU and this "
              f"transcript judged against `docs/plan/a14-rubric.md`"
              if converses(header) else
              f"Acceptance row A9 asks for under 2 GB, a load under {A9_LOAD_S:.0f} s, a first answer under "
              f"{A9_FIRST_ANSWER_S:.0f} s after it, later turns under {A9_TURN_S:.0f} s, and this transcript judged "
              f"sane by a written rubric")
    lines = [f"# Chat transcript: `{header['checkpoint']}`", "",
             f"{time.strftime('%Y-%m-%d')}. `scripts/chat.py --script {header['script']}` on {header['device']} "
             f"({how}, {knobs}), git `{str(header.get('git_head'))[:7]}`, memory `{header.get('memory')}`. {bounds}; "
             f"the rubric lives with the judgement, not here.", ""]
    for turn in turns:
        lines += [f"**you** &mdash; {turn['input']}", ""]
        # Row A17: what it called, above what it said. A judge scores the call and the reply
        # separately -- a right answer with no call behind it is not credited for the call -- so
        # the two are two lines and never one sentence.
        calls = tool_line(turn)
        if calls:
            lines += [calls, ""]
        lines += [f"**mind** ({turn['seconds']:.2f} s) &mdash; {reply_line(turn)}", ""]
        # Row A34: what the memory did, which is the reference an acknowledgement is judged by.
        # The same line in every arm and nothing about what the bridge was given, so a judge
        # reading the voiced and the mutant transcripts cannot tell them apart from here.
        if turn.get("writes"):
            lines += [f"*memory: {writes_line(turn['writes'])}*", ""]
    # A run with a conversational model in it is not on A9's box, so its load and its memory are
    # reported without A9's bounds beside them and its turns against A14's (decision 16).
    bridged = converses(header)
    a9_bound = (lambda bound, unit="s": "" if bridged else f" (A9 asks under {bound:.0f} {unit})")
    slowest_question = turn_cell(turns, "question")["max_s"]
    counts = route_counts(turns)
    lines += ["## What it cost", "", "| | |", "|---|---|",
              f"| turns | {n} |",
              f"| questions asked | {sum(1 for t in turns if t['kind'] == 'question')} |"]
    if header.get("assistant"):
        # Decision 18's three routes, which are the first thing a judge of an assistant
        # transcript counts: the turns the bridge held a conversation on are not the turns it
        # answered the memory on, and the rubric scores them by different rules.
        lines.append("| routes | " + ", ".join(f"{name} {counts[name]}" for name in (*ROUTES, "mixed")
                                               if counts[name]) + " |")
    lines += [
              f"| model load | {header['load_seconds']:.1f} s{a9_bound(A9_LOAD_S)} |",
              f"| first answer after the load | {first_s}{a9_bound(A9_FIRST_ANSWER_S)} |",
              f"| slowest later turn | {later_s}{a9_bound(A9_TURN_S)} |"]
    if bridged:
        lines.append(f"| slowest question turn | "
                     + ("-" if slowest_question is None else f"{slowest_question:.2f} s")
                     + f" (A14 asks under {A14_TURN_S:.0f} s on the laptop GPU) |")
    lines += [f"| median turn | {secs[n // 2]:.2f} s |" if n else "| median turn | - |",
              f"| slowest turn | {secs[-1]:.2f} s |" if n else "| slowest turn | - |",
              f"| peak RSS | {header['peak_rss_mb']:.0f} MB{a9_bound(A9_RSS_MB, 'MB')} |",
              f"| memory at the end | {header['fast']} fast, {header['slow']} slow entries |", ""]
    return "\n".join(lines)


def a9_report(turns: list[dict], header: dict) -> dict:
    """A9's four numbers, each beside the bound it is read against, plus what produced them.

    Every number here is a field of the artefact and so is its ceiling, which is the rule
    `CLAUDE.md` states for any reported number. A9's bounds are given in the acceptance table, so
    they are constants and not a measured control.
    """
    first, later = header.get("first_answer_s"), header.get("later_turn_max_s")

    def ok(value, bound) -> bool | None:
        return None if value is None else bool(value <= bound)

    a9 = {"peak_rss_mb": header["peak_rss_mb"], "bound_rss_mb": A9_RSS_MB,
          "vm_hwm_mb": header.get("vm_hwm_mb"),
          "load_s": header["load_seconds"], "bound_load_s": A9_LOAD_S,
          "first_answer_s": first, "bound_first_answer_s": A9_FIRST_ANSWER_S,
          "later_turn_max_s": later, "bound_turn_s": A9_TURN_S,
          "rss_ok": ok(header["peak_rss_mb"], A9_RSS_MB), "load_ok": ok(header["load_seconds"], A9_LOAD_S),
          "first_answer_ok": ok(first, A9_FIRST_ANSWER_S), "later_turns_ok": ok(later, A9_TURN_S)}
    checks = ("rss_ok", "load_ok", "first_answer_ok", "later_turns_ok")
    # Nothing that was measured exceeded its bound. A run with no question in it, or none after
    # the first, leaves a bound unexercised rather than failed, and says which.
    a9["pass"] = all(a9[name] is not False for name in checks)
    a9["unmeasured"] = [name[:-3] for name in checks if a9[name] is None]
    after = header.get("first_answer_turn")
    # Row A14's bound, in the same artefact and only on a run that could be judged against it:
    # a bridge number read against A9's ten seconds would pass by being measured on the wrong
    # row. The slowest *question* turn, because a tell makes no model call at either answerer.
    a14 = None
    if converses(header):
        slowest = turn_cell(turns, "question")["max_s"]
        asks = [ask for t in turns for ask in t.get("asks", ())]
        records = [record for t in turns for record in turn_tool_calls(t)]
        a14 = {"turn_max_s": slowest, "bound_turn_s": A14_TURN_S, "turns_ok": ok(slowest, A14_TURN_S),
               "rubric": "docs/plan/a14-rubric.md", "bridge_lm": header.get("bridge_lm"),
               # The grounding check, as a count rather than as something a reader has to grep
               # the transcript for: how many answers it refused, out of how many it judged.
               "grounding": header.get("bridge_grounding"),
               "n_asks": len(asks),
               "n_grounding_judged": sum(1 for a in asks if a.get("bridge_grounding") is not None),
               "n_grounding_replaced": sum(1 for a in asks if a.get("bridge_replaced")),
               # ...and the reader's gate, the same way: of the questions it judged, how many it
               # refused before the bridge saw them. A refusal in the transcript is one or the
               # other and the two are repaired differently.
               "bridge_gate": header.get("bridge_gate"),
               "n_gate_judged": sum(1 for a in asks if a.get("bridge_gated") is not None),
               "n_gate_refused": sum(1 for a in asks if a.get("bridge_gated")),
               # Decision 18's third route, counted per turn: what the assistant was asked to be
               # on this script. A rubric scores a chat turn by different rules from a memory
               # question, so a count that pooled them would be a bare mean over two problems
               # (`CLAUDE.md`). ``n_chat_not_from_memory`` is the chat turns that recalled
               # something and used none of it, which is the mark the transcript carries.
               "assistant": header.get("assistant"),
               "routes": route_counts(turns),
               "n_chat_answers": sum(1 for a in asks if a.get("route") == CHAT),
               "n_chat_from_memory": sum(1 for a in asks if a.get("route") == CHAT and a.get("from_memory")),
               "n_chat_not_from_memory": sum(1 for a in asks if a.get("route") == CHAT
                                             and a.get("from_memory") is False),
               # Decision 20, counted the way the grounding check is: how many reader spans were
               # written out as sentences and how many of those sentences were thrown away for
               # losing the span. A check whose price nobody counts is decoration.
               "phrase": header.get("phrase"),
               "n_phrased": sum(1 for a in asks if a.get("phrase_kept") is not None),
               "n_phrase_kept": sum(1 for a in asks if a.get("phrase_kept")),
               "n_phrase_dropped": sum(1 for a in asks if a.get("phrase_kept") is False),
               # Row A19, counted the same way: how many answers the corrector looked at (a
               # refusal and a question that recalled nothing are never corrected) and how many
               # it altered. A transcript is read turn by turn against a rubric; these two say
               # whether the mechanism was doing anything at all while it was read.
               "correct": header.get("correct"),
               "n_corrector_ran": sum(1 for a in asks if a.get("correction") is not None),
               "n_corrected": sum(1 for a in asks if (a.get("correction") or {}).get("changed")),
               # Row A14, M3, counted the same way and only when on: answers judged, and refused.
               **({"n_bind_judged": sum(1 for a in asks if a.get("bind_rejected") is not None),
                   "n_bind_rejected": sum(1 for a in asks if a.get("bind_rejected"))}
                  if header.get("bind_check") else {}),
               **({"n_attr_judged": sum(1 for a in asks if a.get("attr_rejected") is not None),
                   "n_attr_rejected": sum(1 for a in asks if a.get("attr_rejected"))}
                  if header.get("attr_check") else {}),
               # Row A17, counted from the records and never from the prose: how many turns used
               # a tool, how many calls were run, how many were refused (a bad name, a bad
               # argument, a tool that failed), how many the budget turned away, and which tool
               # each call was. ``n_tool_calls`` is the row's own arithmetic -- a call the model
               # did not make is not in ``tool_calls`` and so is not here.
               "tools": header.get("tools"),
               "max_tool_calls": MAX_TOOL_CALLS,
               "n_tool_turns": sum(1 for t in turns if turn_tool_calls(t)),
               "n_tool_calls": sum(1 for c in records if c.get("ran")),
               "n_tool_errors": sum(1 for c in records if c.get("error") is not None and c.get("ran")),
               "n_tool_calls_over_budget": sum(1 for c in records if not c.get("ran")),
               "tool_counts": tool_counts(records),
               # 2026-09-28: the clock and the trim, counted from the turns, and the call route's
               # firings from the asks -- each beside the setting that produced it.
               "bridge_max_seconds": header.get("bridge_max_seconds"),
               "n_bridge_hit_time": sum(int(t.get("bridge_hit_time") or 0) for t in turns),
               "n_bridge_trimmed": sum(int(t.get("bridge_trimmed") or 0) for t in turns),
               "hop_fire": header.get("hop_fire"),
               "n_call_scored": sum(1 for a in asks if a.get("call_prob") is not None),
               "n_call_fired": sum(1 for a in asks if a.get("call_fired"))}
    return {"a9": a9, "a14": a14,
            "turns": {"statement": turn_cell(turns, "statement"), "question": turn_cell(turns, "question"),
                      "command": turn_cell(turns, "command"),
                      "after_first_answer": turn_cell(turns, after=0 if after is None else after + 1),
                      "all": turn_cell(turns)},
            "config": {**{k: header.get(k) for k in ("checkpoint", "lm", "encoder_form", "memory_injection", "device",
                                                     "cpu_weights", "k", "hops", "expand_k", "expand_decay",
                                                     "hop_k", "hop_min_sim", "hop_when", "hop_runs", "reader_can_hop",
                                                     "hop_fire", "hop_fire_from", "hop_during",
                                                     "bridge_max_seconds",
                                                     "recall_min_sim", "abstain_threshold", "second_look", "compose",
                                                     "max_new_tokens", "answerer", "bridge_gate", "bridge_collapse",
                                                     "bridge_lm", "bridge_reader_lm", "bridge_device",
                                                     "bridge_max_new_tokens", "bridge_grounding", "history",
                                                     "phrase", "correct", "tools", "assistant", "script", "memory",
                                                     "tell_voice", "stream", "history_tokens",
                                                     "bridge_chat_max_new_tokens", "git_head")},
                       # Row A39 v2, only when on.
                       **({"loop_stop": True} if header.get("loop_stop") else {}),
                       # Row A38 step 3, only when on.
                       **({"plain_when_empty": True} if header.get("plain_when_empty") else {}),
                       # Row A38 step 8, only when on.
                       **({"no_system_on_tasks": True} if header.get("no_system_on_tasks") else {}),
                       # Row A38 step 9, only when on.
                       **({"no_system_on_impersonal_tasks": True} if header.get("no_system_on_impersonal_tasks")
                          else {}),
                       # Row A38 step 4, only when on.
                       **({"think": True} if header.get("think") else {}),
                       # Row A38 step 6, only when on.
                       **({"think_budget": header["think_budget"]} if header.get("think_budget") is not None
                          else {}),
                       # Row A41, only when on: True for v1, any other rule ("v2", "v3", "v1.1") by name.
                       **({"whole_turn": header.get("whole_turn"),
                           "whole_turn_fingerprint": header.get("whole_turn_fingerprint")}
                          if header.get("whole_turn") else {}),
                       # Row A41 L1's head and its price, only at L1.
                       **{k: header[k] for k in ("whole_turn_head", "whole_turn_cost") if k in header},
                       # Row A43, only when on: True for v1, "v2" by name.
                       **({"answer_tells": header["answer_tells"]} if header.get("answer_tells") else {}),
                       # Row A42 v2, only when on.
                       **({"paste_mode": header["paste_mode"]} if header.get("paste_mode") else {}),
                       # Row A52, only when on.
                       **{k: header[k] for k in ("wall_clock", "doc_cards", "doc_refs", "doc_notes", "docs")
                          if k in header},
                       # Decision 38's told archive, only when on.
                       **({"keep_told_text": True} if header.get("keep_told_text") else {}),
                       # Row A55's trace, only when on.
                       **({"trace": True} if header.get("trace") else {}),
                       # Decision 46: the text reader, only at --reader text (absent means the latent reader).
                       **{k: header[k] for k in ("reader", "text_checkpoint") if k in header},
                       # Row A45, only with --tools-a45: the protocol, the head and its price.
                       **({"tool_a45": header["tool_a45"]} if header.get("tool_a45") else {}),
                       # Row A33, only when on: the self store, A33 v2's flags and the route, each only when
                       # the header has it.
                       **{k: header[k] for k in ("self_memory", "self_verbatim", "self_bind", "self_route",
                                                 "self_route_head", "self_chat") if k in header}},
            "a34": a34_report(turns, header),
            "a39": a39_report(turns, header),
            # Row A40, only when on, so the metrics of a run without it are the bytes they were.
            **({"a40": a40_report(turns, header)} if header.get("clarify") else {}),
            "memory": header.get("memory_stats"),
            "host": {"cpu_count": os.cpu_count(), "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
                     "torch_threads": header.get("torch_threads")},
            "transcript": [{**{k: t[k] for k in ("input", "reply", "seconds", "kind")},
                            "route": t.get("route"), "bridge_hit_time": t.get("bridge_hit_time"),
                            "bridge_trimmed": t.get("bridge_trimmed"),
                            "bridge_hit_tokens": t.get("bridge_hit_tokens"),
                            "bridge_new_tokens": t.get("bridge_new_tokens"),
                            "first_byte_s": t.get("first_byte_s"), "streamed": t.get("streamed"),
                            **({"bridge_hit_loop": t["bridge_hit_loop"]} if "bridge_hit_loop" in t else {}),
                            **({"bridge_think_open": t["bridge_think_open"], "thinking": t.get("thinking", [])}
                               if "bridge_think_open" in t else {}),
                            **({"think_forced": t["think_forced"]} if "think_forced" in t else {}),
                            "writes": t.get("writes", []),
                            **({"clarify": t.get("clarify")} if "clarify" in t else {}),
                            **({"whole_turn": t.get("whole_turn")} if "whole_turn" in t else {}),
                            **({"answer_tells": t.get("answer_tells")} if "answer_tells" in t else {}),
                            **{k: t[k] for k in ("task_turn", "about_user", "no_system") if k in t},
                            **({"paste": t["paste"]} if "paste" in t else {}),
                            # Row A52 slice 2's per-turn record, only with --doc-refs on.
                            **({"docs": t["docs"]} if "docs" in t else {}),
                            **({"tool_events": t["tool_events"], "tool_head": t.get("tool_head")}
                               if "tool_events" in t else {}),
                            # Row A55's trace, only with --trace on.
                            **({"trace": t["trace"]} if "trace" in t else {}),
                            "ack": t.get("ack"), "asks": t.get("asks", [])}
                           for t in turns]}


def a34_report(turns: list[dict], header: dict) -> dict:
    """Row A34's counts, from the turns: tell-turn seconds (the row reports them voiced and not),
    the outcomes the writes had, and how many acknowledgements were voiced or fell back, and why.

    A tell turn is one whose route is ``tell``. Its seconds are a cell of their own and not
    `turn_cell`'s ``statement``: voiced, a tell turn makes a model call, and pooling it with the
    tell turns of an unvoiced run would hide exactly the price being reported.
    """
    tells = [t for t in turns if t.get("route") == TELL]
    secs = sorted(t["seconds"] for t in tells)
    acks = [t["ack"] for t in tells if t.get("ack")]
    reasons: dict = {}
    for ack in acks:
        if ack.get("fallback"):
            reasons[ack["fallback"]] = reasons.get(ack["fallback"], 0) + 1
    outcomes: dict = {}
    for t in turns:
        for w in t.get("writes") or ():
            outcomes[w["outcome"]] = outcomes.get(w["outcome"], 0) + 1
    return {"tell_voice": header.get("tell_voice"), "rubric": "docs/plan/a34-rubric.md",
            "tell_turn_s": {"n": len(secs), "median_s": secs[len(secs) // 2] if secs else None,
                            "max_s": secs[-1] if secs else None},
            "n_tell_turns": len(tells), "write_outcomes": outcomes,
            "n_voiced": sum(1 for a in acks if a.get("voiced")), "n_fallback": sum(1 for a in acks if a.get("fallback")),
            "fallback_reasons": reasons}


def hops_flag(value: str):
    """``--hops`` as argparse takes it: `jepa.mind.system.parse_hops`, with its message kept."""
    try:
        return parse_hops(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def resolve_fire(value: str | None) -> tuple[str | None, dict | None]:
    """``--hop-fire`` as `Mind` takes it, and where its threshold came from.

    ``call:@docs/log/a31-call-tau.json`` is the call route with the tau the pre-registered rule
    wrote into that file, resolved by `scripts/eval_mind.py`'s own `resolve_hop_fire` -- imported,
    not copied, so a chat transcript and a suite run read the same file the same way and the
    provenance (path, sha256, value) is the same record. Imported only when a file is named, so a
    chat that never asks for one does not load the evaluation script at all. Any other spelling
    comes back as given, with no provenance.
    """
    if value is None or ":@" not in value:
        return value, None
    from eval_mind import resolve_hop_fire

    return resolve_hop_fire(value)


def bridge_counts(mind: Mind) -> tuple[int, int]:
    """``(generations the clock cut, chat replies trimmed)`` so far, or zeros with no bridge: read
    before and after a turn, the difference is that turn's (2026-09-28, ``--bridge-max-seconds``).
    """
    bridge = mind.bridge
    return (0, 0) if bridge is None else (int(getattr(bridge, "n_hit_time", 0)), int(getattr(bridge, "n_trimmed", 0)))


def bridge_tokens(mind: Mind) -> tuple[int, int]:
    """``(generations the token budget cut, new tokens generated)`` so far, or zeros with no
    bridge: `bridge_counts`' pair for row A39, read before and after a turn in the same way."""
    bridge = mind.bridge
    return (0, 0) if bridge is None else (int(getattr(bridge, "n_hit_tokens", 0)),
                                          int(getattr(bridge, "n_new_tokens", 0)))


def bridge_loops(mind: Mind) -> int:
    """Generations row A39 v2's loop stop ended so far, or 0 with no bridge. Read before and after a
    turn, like `bridge_tokens`."""
    bridge = mind.bridge
    return 0 if bridge is None else int(getattr(bridge, "n_hit_loop", 0))


def bridge_thinking(mind: Mind) -> tuple[int, int, int]:
    """Row A38 step 4: chat replies generated thinking so far (the length of the bridge's
    ``thoughts``) and those whose think block the budget cut, and row A38 step 6's blocks the thinking
    budget closed (``n_think_forced``), or zeros with no bridge. Read before and after a turn, like
    `bridge_loops`; the turn's reasoning is ``thoughts`` between the two."""
    bridge = mind.bridge
    if bridge is None:
        return 0, 0, 0
    return (len(getattr(bridge, "thoughts", ())), int(getattr(bridge, "n_think_open", 0)),
            int(getattr(bridge, "n_think_forced", 0)))


class StreamOut:
    """Row A39's sink: every piece of a reply written to stdout and flushed as it arrives, with
    the time of the turn's first byte.

    Flushed piece by piece because the relay reads this process's stdout through a pipe, where
    nothing is line-buffered, and a piece held in a buffer is a first byte that has not arrived.
    ``first_s`` is from ``begin``'s clock, which the loop starts where it starts a turn's seconds,
    so the two numbers are read off one clock."""

    def __init__(self, write=None) -> None:
        self.write = write or sys.stdout.write
        self.t0, self.first_s, self.n = 0.0, None, 0
        self.marks: list[tuple[float, int]] = []

    def begin(self, t0: float) -> None:
        self.t0, self.first_s, self.n = t0, None, 0
        self.marks = []

    def __call__(self, piece: str) -> None:
        if not piece:
            return
        if self.first_s is None:
            self.first_s = time.time() - self.t0
        self.n += len(piece)
        self.marks.append((time.time() - self.t0, self.n))
        self.write(piece)
        sys.stdout.flush()

    def past(self, n: int) -> float | None:
        """When the turn's text first ran past ``n`` characters, on ``begin``'s clock: with ``n`` the
        acknowledgement and its space, the first byte of a told turn's continuation (row A43)."""
        return next((t for t, total in self.marks if total > n), None)


def peak_gpu_mb() -> dict:
    """The CUDA caching allocator's peaks, in MB, or Nones off a GPU (row A39's ``peak_gpu_mb``).

    ``reserved`` is the bar's number: it is what the process holds of the card, and it is the
    nearer of the two to what ``nvidia-smi`` would show; ``allocated`` is what tensors used."""
    try:
        import torch

        if not torch.cuda.is_available():
            return {"peak_gpu_mb": None, "peak_gpu_allocated_mb": None}
        return {"peak_gpu_mb": torch.cuda.max_memory_reserved() / 2 ** 20,
                "peak_gpu_allocated_mb": torch.cuda.max_memory_allocated() / 2 ** 20}
    except Exception:
        return {"peak_gpu_mb": None, "peak_gpu_allocated_mb": None}


def a39_report(turns: list[dict], header: dict) -> dict:
    """Row A39's numbers, each beside its bound: the first byte of every chat turn (streamed or
    not -- a buffered turn's first byte is its whole turn, which is mutant M2), the whole-turn
    seconds of the ask and tell turns against A14's bound, the peak GPU memory, and how many chat
    turns the budget or the clock cut. The per-prompt not-cut rate and its interval are
    `scripts/eval_long_answers.py`'s, which knows the cells."""
    chats = [t for t in turns if t.get("route") == CHAT]
    firsts = sorted(t["first_byte_s"] for t in chats if t.get("first_byte_s") is not None)
    other = [t for t in turns if t.get("route") in (ASK, TELL)]
    other_max = max((t["seconds"] for t in other), default=None)
    gpu = header.get("peak_gpu_mb")
    return {"stream": header.get("stream"), "bridge_chat_max_new_tokens": header.get("bridge_chat_max_new_tokens"),
            "history_tokens": header.get("history_tokens"),
            "n_chat_turns": len(chats),
            "first_byte_max_s": firsts[-1] if firsts else None,
            "first_byte_median_s": firsts[len(firsts) // 2] if firsts else None,
            "bound_first_byte_s": A39_FIRST_BYTE_S,
            "first_byte_ok": None if not firsts else bool(firsts[-1] <= A39_FIRST_BYTE_S),
            "chat_total_max_s": max((t["seconds"] for t in chats), default=None),
            "ask_tell_turn_max_s": other_max, "bound_turn_s": A14_TURN_S,
            "ask_tell_ok": None if other_max is None else bool(other_max <= A14_TURN_S),
            "peak_gpu_mb": gpu, "peak_gpu_allocated_mb": header.get("peak_gpu_allocated_mb"),
            "bound_gpu_mb": A39_GPU_MB, "gpu_ok": None if gpu is None else bool(gpu < A39_GPU_MB),
            "n_chat_cut": sum(1 for t in chats if (t.get("bridge_hit_time") or 0) + (t.get("bridge_hit_tokens") or 0)),
            # Row A39 v2, only when on: the chat turns the loop stop ended. They are not in
            # ``n_chat_cut``, which stays the budget's and the clock's.
            **({"loop_stop": True, "n_chat_loop": sum(1 for t in chats if t.get("bridge_hit_loop"))}
               if header.get("loop_stop") else {}),
            # Row A38 step 4, only when on: the turns that thought, and those with a think block that
            # never closed (no answer). Read over every turn and not only the chat ones, because a
            # whole-turn task that tells a statement first is "mixed" and still thinks.
            **({"think": True, "n_chat_thought": sum(1 for t in turns if any(t.get("thinking") or ())),
                "n_chat_think_open": sum(1 for t in turns if t.get("bridge_think_open"))}
               if header.get("think") else {}),
            # Row A38 step 6, only with a thinking budget: the turns whose block it closed. They are in
            # ``n_chat_cut`` only if the answer after the close then ran out.
            **({"think_budget": header["think_budget"],
                "n_chat_think_forced": sum(1 for t in turns if t.get("think_forced"))}
               if header.get("think_budget") is not None else {})}


def a40_report(turns: list[dict], header: dict) -> dict:
    """Row A40's counts, from the turns: how many turns put a question back, by signal, and what
    the next turn did with it (bound, retold, told, dropped). The asks-when-it-should rates need
    gold labels and are `scripts/eval_clarify.py`'s; this is what a transcript can say."""
    fired: dict = {}
    folds: dict = {}
    for t in turns:
        for c in t.get("clarify") or ():
            if c.get("fired"):
                fired[c["fired"]] = fired.get(c["fired"], 0) + 1
            if c.get("fold_back"):
                folds[c["fold_back"]] = folds.get(c["fold_back"], 0) + 1
    return {"clarify": header.get("clarify"), "clarify_tau": header.get("clarify_tau"),
            "clarify_tau_from": header.get("clarify_tau_from"),
            "n_asked_turns": sum(1 for t in turns if any(a.get("asked") for a in t.get("asks") or ())),
            "fired_by_signal": fired, "fold_backs": folds,
            "questions": [a["asked"] for t in turns for a in t.get("asks") or () if a.get("asked")]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--worth", default=None, help="checkpoints/mind-worth.npz, the trained write gate")
    ap.add_argument("--memory", default=None, help="the memory file; loaded if it exists, saved on /quit and /sleep")
    ap.add_argument("--script", default=None, help="a file of turns, one per line: no terminal is needed")
    ap.add_argument("--transcript", default=None, help="markdown transcript of a --script run (A9)")
    ap.add_argument("--metrics", default=None, help="JSON artefact of A9's numbers and their bounds")
    ap.add_argument("--k", type=int, default=4, help="entries recalled per question")
    ap.add_argument("--hops", type=hops_flag, default=1, metavar="{1,2,learned}",
                    help="rounds of recall: 1 is the question's key alone, 2 lets each recalled entry recall again "
                         "from its own key, which is how a two-hop question reaches its bridged fact (A8), and "
                         "'learned' lets the reader emit the second round's key from its own hidden state after "
                         "reading the first (A12) -- which needs a checkpoint trained with a query head and is "
                         "refused, loudly, by one without")
    ap.add_argument("--expand-k", type=int, default=4, help="entries each first-round entry may pull in at --hops 2")
    ap.add_argument("--expand-decay", type=float, default=0.8,
                    help="discount on an entry reached through a bridge rather than by the question itself")
    ap.add_argument("--hop-k", type=int, default=2,
                    help="entries the reader's emitted query may bring back at --hops learned; they are added only "
                         "while the reader's context is under the size it was trained on, so nothing the first "
                         "round found is ever dropped for them")
    ap.add_argument("--hop-min-sim", type=float, default=DEFAULT_HOP_MIN_SIM,
                    help="cosine floor for the emitted query's round; the default is nearly rank-only, because the "
                         "head ranks the answer fact first without reaching a high cosine (docs/log/diag-hop.md)")
    ap.add_argument("--hop-when", choices=HOP_WHEN, default=DEFAULT_HOP_WHEN,
                    help=f"which look the emitted query's round runs on at --hops learned (default "
                         f"{DEFAULT_HOP_WHEN}): 'second_look' only re-asks the memory for a question the reader has "
                         "just refused, which leaves an answered question's context exactly as one recall left it; "
                         "'always' hops on every question, which cost A1 0.09 end to end "
                         "(docs/log/mind-eval-hop3.md). With --no-second-look, 'second_look' means no hop at all and "
                         "/status and /why say so. 'during' is row A31's hop inside the answer's own decode, "
                         "and needs --hop-fire")
    ap.add_argument("--hop-fire", default=None,
                    help="row A31, at --hop-when during: when the hop fires. 'call:<tau>' reads the reader's "
                         "trained call head at the answer cue (needs a checkpoint with one), and "
                         "'call:@docs/log/a31-call-tau.json' takes tau from the file the pre-registered rule "
                         "wrote -- resolved by scripts/eval_mind.py's resolve_hop_fire, and the path, its sha256 "
                         "and the value are recorded in the metrics. The other rules of jepa.mind.system."
                         "parse_hop_fire are accepted too")
    ap.add_argument("--hop-place", choices=HOP_PLACES, default="rebuild",
                    help="row A31: where a fired hop's entries go, 'rebuild' (the context rebuilt with them) or "
                         "'tail'. Inert unless --hop-when during")
    ap.add_argument("--hop-max", type=int, default=1,
                    help="row A31: firings per decode at --hop-when during. Inert otherwise")
    ap.add_argument("--recall-min-sim", type=float, default=None,
                    help="cosine floor a recalled entry must clear; the default is the memory's own (0.5). Lower it "
                         "to reach a fact worded unlike the question")
    ap.add_argument("--abstain-threshold", type=float, default=None,
                    help="overrule 'I don't know' when the reader is less sure of it than this. 0 is plain greedy "
                         "decoding (the default), 1 abstains only when nothing else can be said")
    ap.add_argument("--second-look", action=argparse.BooleanOptionalAction, default=True,
                    help="when an answer abstains and the memory holds more than was recalled, ask once more with "
                         "the floor at 0 and the reader's full context, and keep that answer. On by default since "
                         "2026-09-19: it runs only after a refusal, so it cannot cost a right answer, and on the A9 "
                         "script it took 5 of 15 asks to 7 with the never-told question still refused "
                         "(docs/log/2026-09-19.md); --no-second-look turns it off")
    ap.add_argument("--compose", action=argparse.BooleanOptionalAction, default=None,
                    help="row A11: at every sleep, replay each fresh entry with its nearest neighbours and write a "
                         "composite entry carrying both facts, so a two-hop question later needs one recall. Off "
                         "unless asked for; given, it also overrides whatever the memory file was written with")
    ap.add_argument("--compose-k", type=int, default=1, help="neighbours of a fresh entry that may be composed with it")
    ap.add_argument("--compose-min-sim", type=float, default=0.5, help="key cosine a neighbour must clear")
    ap.add_argument("--compose-slots", type=int, default=1,
                    help="entries of the reader's context reserved for composites; they are recalled after the "
                         "question's own k told entries and never in place of one, and 0 turns the slot off")
    ap.add_argument("--compose-strength", type=float, default=0.5,
                    help="multiplier on a composite's activation: under 1 it fades faster than a told fact")
    ap.add_argument("--compose-max", type=int, default=64, help="composites written per sleep")
    ap.add_argument("--answerer", choices=ANSWERERS, default=DEFAULT_ANSWERER,
                    help=f"who turns the recall into words (default {DEFAULT_ANSWERER}): 'reader' is the latent "
                         "reader, which answers with a span or a refusal and is what every number before "
                         "2026-09-19 was measured on; 'bridge' is row A14 -- the reader reconstructs the recalled "
                         "entries and an instruct model answers from them in sentences. Retrieval, the gate, sleep "
                         "and what is stored are identical either way")
    ap.add_argument("--bridge-gate", choices=BRIDGE_GATES, default=DEFAULT_BRIDGE_GATE,
                    help=f"who decides *whether* to answer at --answerer bridge (default {DEFAULT_BRIDGE_GATE}): "
                         "'reader' generates the latent reader's own answer first and makes its refusal the turn's "
                         "refusal, so the bridge is never asked a question the reader would not answer -- the "
                         "reader was trained on this world and knows when the memory does not hold the answer, "
                         "where an instruct model given nearby entries answers from them anyway. 'none' asks it "
                         "everything that recalled something. Inert at --answerer reader")
    ap.add_argument("--bridge-collapse", action=argparse.BooleanOptionalAction, default=DEFAULT_BRIDGE_COLLAPSE,
                    help=f"show the bridge one told entry per topic (default {DEFAULT_BRIDGE_COLLAPSE}): a told "
                         "entry with a newer told entry inside the memory's topic_sim of its address is not "
                         "reconstructed, which is the memory's own supersession rule read at ask time. It is here "
                         "because an instruct model given the old value and the new one, oldest first and told the "
                         "later is current, still answers from the older a third of the time. /why lists both and "
                         "marks the collapsed one; --no-bridge-collapse shows the whole recall. Inert at "
                         "--answerer reader")
    ap.add_argument("--bridge-lm", default=None,
                    help=f"the instruct model that converses: {DEFAULT_MODEL} when --answerer bridge is given "
                         "without it, and 'self' for the reader's own language model with its LoRA adapters "
                         "switched off (decision 20), which is how a 1.5B reader holds a conversation on a card "
                         "that has no room for a second copy of it. Naming one at --answerer reader loads it for "
                         "the chat route alone, which is what --assistant needs; nothing is loaded when it is not "
                         "named and the answerer is the reader")
    ap.add_argument("--bridge-device", default=None, help="where the bridge runs; the default is --device")
    ap.add_argument("--bridge-max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS,
                    help="tokens the bridge may generate for one answer; two plain sentences fit in far fewer")
    ap.add_argument("--bridge-max-seconds", type=float, default=None,
                    help="wall-clock budget of one bridge generation (transformers' max_time), off by default. A "
                         "chat reply the clock or the token budget cut is trimmed back to its last whole "
                         "sentence, and each ask records whether the clock cut it (hit_time). It exists because "
                         "A14's bound is 3 s per turn and the token budget is only a proxy for it")
    ap.add_argument("--bridge-grounding", type=float, default=DEFAULT_GROUNDING,
                    help=f"the fraction of an answer's content words that must already be in the reconstructions, "
                         f"the question or the recent turns for the bridge to say it (default {DEFAULT_GROUNDING}); "
                         "below it the answer becomes \"I don't know.\", which is what A14's first transcript "
                         "should have said on the three turns it fabricated on instead. 0 turns the check off")
    ap.add_argument("--assistant", action=argparse.BooleanOptionalAction, default=None,
                    help="give a turn a third route (decision 18): a greeting, a request or a task goes to the "
                         "bridge as a plain assistant with the same recall in front of it and no reader gate and "
                         "no grounding replacement, and a line the write gate rejects is answered as conversation "
                         "instead of met with 'I did not keep that.'. Questions about the user's own life keep the "
                         "memory path and its refusals. On by default wherever a model that can converse is "
                         "loaded -- --answerer bridge, or --bridge-lm self beside the reader -- and forced off "
                         "where there is none, because the latent reader answers with a span")
    ap.add_argument("--tools", action=argparse.BooleanOptionalAction, default=None,
                    help="row A17 (decision 25): let a chat turn call recall, remember, forget, explain, "
                         "calculate and today through the base model's function-calling format, so a task can "
                         f"look a fact up while it is being done. At most {MAX_TOOL_CALLS} calls a turn, each "
                         "shown in the transcript and counted in the metrics. A 'remember' call is the only way a "
                         "chat turn can write the memory. **Off unless asked for** (row A17 is not met: the 1.5B "
                         "model made one call in thirty turns and it was `forget` on a guessed id), and forced "
                         "off anyway where no model can converse or where --no-assistant leaves no chat turn to "
                         "fire on. Without it the chat route is decision 18's, which is this row's floor")
    ap.add_argument("--tools-a45", action="store_true",
                    help="row A45 (off by default; needs --tools): the toolbox runs in row A45's loop, which may "
                         "think (--think: a call follows the think block in Qwen3's own format, each generation "
                         "under --think-budget) and may sit beside --answer-tells (a told turn's continuation is "
                         "asked without tools, so it writes nothing a told turn did not). Alone it offers A17's "
                         "six tools as they are; the four flags below are its other parts")
    ap.add_argument("--tool-fixes", action="store_true",
                    help="row A45 (needs --tools-a45): A17's three fixes. forget takes the words of what to delete "
                         "and deletes the one best match above the recall floor, or refuses when two match about "
                         "equally; no tool prints or takes an entry id; and a call-shaped JSON written without its "
                         "<tool_call> tags is read as the call")
    ap.add_argument("--tool-grammar", action="store_true",
                    help="row A45 (needs --tools-a45): once the model writes <tool_call>, the call body is held to "
                         "the offered tools' names and argument schemas (a logits processor; the think block and the "
                         "prose are never constrained)")
    ap.add_argument("--tool-head", default=None,
                    help="row A45 (needs --tools-a45): the tool-necessity head (scripts/a45_tools.py --mode fit "
                         "writes it), read once on each message before it is routed; at or above its cut the "
                         "message goes to the chat route whole (a first-person statement in it still told, and never "
                         "a message the self route claims), and the reply is prefilled with the call's opening after "
                         "the think block, the model picking the tool and its arguments. Refused when fitted on "
                         "other features or on another dtype or device")
    ap.add_argument("--tool-prompt", choices=TOOL_PROMPTS, default=PROMPT_TODAY,
                    help="row A45 (needs --tools-a45 away from 'today'): the chat route's system message with tools. "
                         "'today' is the chat route's own; 'tool-centric' drops the memory framing and the recalled "
                         "entries, so the memory is reached through the tools alone")
    ap.add_argument("--phrase", action=argparse.BooleanOptionalAction, default=None,
                    help="write a reader answer out as a sentence (decision 20): after the reader answers a memory "
                         "question with a span, the same model with its adapters off is asked to say that span as "
                         "one plain sentence, and the sentence is kept only if it still contains the span. On by "
                         "default with --bridge-lm self and off otherwise; it needs a bridge, it is refused at "
                         "--answerer bridge (which answers in sentences already), and the span is what every "
                         "metric records either way")
    ap.add_argument("--correct", choices=CORRECTORS, default=DEFAULT_CORRECT,
                    help="row A19 (decision 26): re-read each answer beside the reader's reconstructions of what "
                         "it recalled and correct a name, a code or a number the memory spells differently. 'off' "
                         "is every transcript before 2026-09-21; 'snap' costs no model call; 'denoise' is the "
                         "model pass and uses the bridge, which at --bridge-lm self is the reader's own weights "
                         "with the adapters off. A refusal is never corrected, and /why shows the draft under a "
                         "corrected answer")
    ap.add_argument("--bind-check", action="store_true",
                    help="row A14, M3 (off by default): keep a memory answer only if a reconstruction of a recalled "
                         "entry that carries it, or that entry's bridge, names the question's subject "
                         "(jepa.mind.bind); otherwise the reply is the refusal. Chat turns are never checked")
    ap.add_argument("--tell-unit", choices=TELL_UNITS, default=DEFAULT_TELL_UNIT,
                    help="row A14 T1: what one memory entry is when a turn tells something. 'sentence' is every "
                         "transcript before 2026-09-29; 'cue-merge' carries a sentence the gate refuses, or one "
                         "that names nobody, into the next told sentence of the turn (the entry keeps that "
                         "sentence's key, its latents read the merged text); 'line' writes a turn's run of told "
                         "sentences as one entry. Away from 'sentence', consecutive told sentences of a turn are "
                         "told together (Mind.turn_detail)")
    ap.add_argument("--attr-check", action="store_true",
                    help="row A14, M4 (off by default): after the binding check, refuse a memory answer when every "
                         "reconstruction carrying it is about another attribute than the question asks "
                         "(jepa.mind.attr). Chat turns are never checked")
    ap.add_argument("--attr-path", default="checkpoints/mind-attr.npz",
                    help="the attribute probe (--attr-check, --retire-attr-theta)")
    ap.add_argument("--retire-attr-theta", type=float, default=None,
                    help="row A14 T3, only at --tell-unit retire (default off: T2's rule): a correction retires "
                         "the older entry only if the attribute probe reads the same attribute off both keys, "
                         "cos(pe_new, pe_old) >= this; otherwise nothing is retired")
    # Gate 1′'s file (gate 1's says go_to_test false and is refused by resolve_tau).
    ap.add_argument("--attr-tau", default="@docs/log/a14-attr-tau-prime.json",
                    help="the attribute check's cut: a number, or @path to scripts/attr_tau.py's JSON (tau.value)")
    ap.add_argument("--record-attr", action="store_true",
                    help="the transcript's records keep the attribute check's per-carrier scores (under attr); "
                         "without it only the verdict and the reason are kept")
    ap.add_argument("--self-memory", action="store_true",
                    help="row A33: every reply a model produced is written to a self store beside the memory "
                         "(saved as <memory>.said.npz), and 'what did you suggest ...?' is asked of it. Off by "
                         "default")
    ap.add_argument("--self-verbatim", action="store_true",
                    help="row A33 v2 (with --self-memory, off by default): each self entry keeps its text beside its "
                         "key and latents, and a question asked of the self store is answered by the bridge from "
                         "the recalled entries' words instead of their latents. Told entries stay latent-only. "
                         "Needs a bridge. Measured with --self-bind and --self-route v4 (row A33 routing v4, "
                         "2026-10-02)")
    ap.add_argument("--self-bind", action="store_true",
                    help="row A33 v2 (with --self-verbatim, off by default): only the recalled self entries whose "
                         "request line names the question's object are read (system.self_bind_audit), and a "
                         "question none of them names is refused with no model call. Measured with --self-verbatim "
                         "and --self-route v4")
    ap.add_argument("--self-route", choices=SELF_ROUTES, default=SELF_ROUTE_V1,
                    help="rows A33 v2 and A33 routing v3 and v4 (with --self-memory): which questions are asked of "
                         "the self store. 'v1' (the default) is row A33's rule (system.about_self); 'v2' the wider "
                         "word rule (system.about_self_v2); 'v3' a learned head on the question's key; 'v4' the same "
                         "kind of head on the reader's own language model's state, adapters off (one forward per "
                         "asked batch). Each head fires at the cut written in its file (--self-route-head)")
    ap.add_argument("--self-route-head", default=None,
                    help="rows A33 routing v3 and v4: the head, read only at --self-route v3 or v4. v3's is "
                         f"{SELF_ROUTE_HEADS[SELF_ROUTE_V3]} by default (scripts/train_self_route.py writes it), refused "
                         f"when fitted on another encoder's keys; v4's {SELF_ROUTE_HEADS[SELF_ROUTE_V4]} "
                         "(scripts/self_route_probe.py --mode fit writes it), refused when fitted on another "
                         "configuration or model width")
    ap.add_argument("--self-chat", choices=SELF_CHATS, default=SELF_CHAT_RECONSTRUCT,
                    help="row A33 v5 (with --self-verbatim): what a chat turn's self slot shows of a recalled reply. "
                         "'reconstruct' (the default) is the reader's reconstruction of its latents, as A33 v4 was "
                         "measured; 'verbatim' is its stored words, capped at 400 of the bridge's tokens and marked "
                         "as the assistant's own earlier reply, never reconstructed. Told entries and the ask route "
                         "are not touched")
    ap.add_argument("--tell-voice", choices=TELL_VOICES, default=TELL_VOICE_OFF,
                    help="row A34 (off by default): a turn that only told something is acknowledged by the "
                         "bridge from the told words, what the write did (stored, updated, repeat, refused) and "
                         "the old value it replaced, instead of 'Noted.'; a cut or failed reply is the fixed "
                         "string. 'mutant' permutes the outcomes the bridge is given (the row's control). Needs "
                         "a bridge")
    ap.add_argument("--clarify", action="store_true",
                    help="row A40 v1 (off by default): a question the memory cannot settle -- two people of the "
                         "asked relation recalled, two cueless values (needs --attr-check), nothing known -- or an "
                         "underspecified request is answered with a question; the next turn is the reply, and the "
                         "question is asked again once")
    ap.add_argument("--clarify-tau", default=None,
                    help="row A40: the 'nothing known' signal's cut on the reader's p_abstain, a number or @path "
                         "to scripts/eval_clarify.py --mode fit-tau's JSON (tau.value). Unset, the reader's own "
                         "refusal is the signal")
    ap.add_argument("--history", type=int, default=DEFAULT_HISTORY,
                    help="(user, assistant) turns kept in front of the bridge, so a follow-up question can depend "
                         "on the answer before it. The reader never sees them: it was trained on a question and "
                         "latents and has nowhere to put a conversation")
    ap.add_argument("--history-tokens", type=int, default=None,
                    help="row A39 (off by default): the chat route keeps whole turns, newest first, while they fit "
                         "in this many tokens of the bridge's tokenizer; --history stays the ceiling on turns. "
                         "1536 is the pre-registered budget")
    ap.add_argument("--bridge-chat-max-new-tokens", type=int, default=None,
                    help="row A39 (off by default): the chat route's own token budget; the default is "
                         "--bridge-max-new-tokens. The ask route (--max-new-tokens) and the tell voice (32) are "
                         "not touched. 768 is the pre-registered budget")
    ap.add_argument("--stream", action=argparse.BooleanOptionalAction, default=False,
                    help="row A39 (off by default): a chat reply is printed as it is decoded, flushed piece by "
                         "piece, with no clock on it (its bound is the first byte, under 3 s); a cut one ends in "
                         "'[cut]' and is never trimmed. The metrics record each turn's first byte and the peak GPU "
                         "memory")
    ap.add_argument("--loop-stop", action=argparse.BooleanOptionalAction, default=False,
                    help=f"row A39 v2 (off by default): a chat reply stops once its last {LOOP_NGRAM} tokens have "
                         f"occurred {LOOP_REPEATS} times without overlapping, which is a greedy decode repeating "
                         "itself (bridge.LoopCheck). A stopped reply is a cut like the budget's: '[cut]' when "
                         "streamed, trimmed to a sentence when buffered. The metrics count it per turn "
                         "(bridge_hit_loop)")
    ap.add_argument("--think", action=argparse.BooleanOptionalAction, default=False,
                    help="row A38 step 4 (off by default): the chat route runs Qwen3 with its thinking on. The "
                         "reasoning is streamed between '[thinking]' and '[/thinking]' and is never kept: the "
                         "reply, the history and the self store hold the answer after it. It spends tokens, so give "
                         "it a chat budget (the pre-registered one is --bridge-chat-max-new-tokens 4096). Not with "
                         "--loop-stop (a reasoning trace repeats itself legitimately) and not with --tools unless "
                         "--tools-a45 (row A45's loop, a call after the think block). The "
                         "metrics keep each turn's reasoning (thinking) and count the blocks the budget cut "
                         "(bridge_think_open)")
    ap.add_argument("--think-budget", type=int, default=None,
                    help="row A38 step 6 (off by default; needs --think): Qwen3's own thinking budget, in new "
                         "tokens. A think block still open after it is closed with the Qwen docs' sentence "
                         "('Considering the limited time by the user, I have to give the solution based on the "
                         "thinking directly now.' and '</think>'), written by the model in the same generation, "
                         "and the model answers from what it has thought; the answer keeps the whole chat budget "
                         "(--bridge-chat-max-new-tokens), so a reply may run to the two budgets together. A reply "
                         "that opened no block is never touched, and one whose block closes in time is decoded "
                         "token for token as without the budget, under that wider limit. 1536 is the "
                         "pre-registered budget. The metrics count the blocks it closed (think_forced)")
    ap.add_argument("--plain-when-empty", action=argparse.BooleanOptionalAction, default=False,
                    help="row A38 step 3 (off by default): a chat turn that recalled nothing is asked with the "
                         "identity line alone as its system message (bridge.plain_chat_system), with no memory "
                         "framing and no rules; a turn that recalled something gets the full prompt, byte for "
                         "byte. Needs a model that converses")
    # store_true and not BooleanOptionalAction, which refuses an option whose name already starts with "--no-".
    ap.add_argument("--no-system-on-tasks", action="store_true",
                    help="row A38 step 8 (off by default): a task turn that recalls nothing -- one the whole-turn plan "
                         "reads whole, or a one-sentence request, and not about the assistant itself "
                         "(system.task_turn) -- is asked with no system message at all, the turn and its history "
                         "alone, as plain Qwen3 is asked. Every other turn keeps its prompt. Needs --whole-turn; not "
                         "with --clarify or --tools")
    ap.add_argument("--no-system-on-impersonal-tasks", action="store_true",
                    help="row A38 step 9 (off by default; not with --no-system-on-tasks): step 8's flag, except that a "
                         "task turn about the user (system.about_the_user: a first-person word, or 'you' before a verb "
                         "of remembering) keeps its system message and the honesty rule in it. Only a task turn that recalls nothing and is not about "
                         "the user is asked with no system message. Needs --whole-turn; not with --clarify or --tools")
    ap.add_argument("--whole-turn", nargs="?", const=WHOLE_TURN_V1, default=None,
                    choices=WHOLE_TURN_RULES + (WHOLE_TURN_L1,),
                    help="row A41 (off by default): a message shaped like a task -- options, code, a word "
                         "problem, or two sentences or more with a request or a question for the chat route -- "
                         "goes to the chat route once, whole, and only a first-person statement about the user's "
                         "life inside it is offered to the write gate. Bare, or 'v1', it is v1 "
                         "(system.whole_turn_plan), the shipped line's; 'v2' is row A41 v2 "
                         "(system.whole_turn_plan_v2), the same reading for casual writing: run-ons cut, "
                         "questions with no '?', 'can u'/'pls' requests, 'remind me ...' asked; 'v3' is row "
                         "A41 v3 (system.whole_turn_plan_v3), v2's reading with openers, world cues, told "
                         "plans, pleasantries before news and pointing tails read as A1-A3 needs; 'v1.1' is row "
                         "A41 v1.1 (system.whole_turn_plan_v11), v1 and a formal request v1 would tell or ask "
                         "('Show me how ...', 'How would I ... in Swift?') read whole; 'L1' is row A41 L1 "
                         "(system.whole_turn_plan_l1), v1.2 and a message it leaves to its pieces read whole when "
                         "a learned head on the reader's own state scores it at its cut (--whole-turn-head; one "
                         "forward per such message); 'v1.4' (decision 63, system.whole_turn_plan_v14) is v1.3's "
                         "recall probe widened to informal questions and recall requests ('remind me where ...'), "
                         "each sent to the simple route when its store holds a close exchange (needs --memory-mode "
                         "simple). Every other message routes as before. Needs the assistant route")
    ap.add_argument("--whole-turn-head", default=None,
                    help=f"row A41 L1: the head, read only at --whole-turn L1; {WHOLE_TURN_HEAD} by default "
                         "(scripts/whole_turn_probe.py --mode fit writes it), refused when fitted on another "
                         "configuration, feature or model width")
    ap.add_argument("--no-whole-turn", dest="whole_turn", action="store_const", const=None,
                    help="row A41 off (the default)")
    ap.add_argument("--answer-tells", nargs="?", const="v1", default=None, choices=tuple(ANSWER_TELLS_VERSIONS),
                    help="row A43 (off by default): a turn every piece of which went to tell keeps its acknowledgement "
                         "('Noted.', 'I know.') as the opening, and the chat route then answers the whole message, "
                         "with the history and recall of any chat turn, streamed after it. What is written is exactly "
                         "what the flag off writes, and the window keeps the answer without the acknowledgement. Needs "
                         "the assistant route; not with --clarify, --tools or --answerer bridge. Alone or 'v1': A43 as "
                         "measured; 'v2': row A43 v2, the continuation asked with the plain chat prompt (the identity "
                         "line alone) when its recall shows nothing")
    ap.add_argument("--paste-mode", choices=CHAT_PASTE_MODES, default=None,
                    help="row A42 v2 (off by default): /paste, then the block's lines, then /end keeps the block as "
                         "one paste, word for word (each table row with its header, the write gate bypassed); a "
                         "recalled pasted entry is shown to the chat model as its words ('verbatim') or as its "
                         "paste's lines in order within 1,000 tokens ('document'), and a question that recalls one "
                         "is answered on the chat route. Needs the assistant route")
    ap.add_argument("--wall-clock", action="store_true",
                    help="row A52 slice 1 (off by default): the memory's ticks dated with the wall clock (a header key "
                         "of the memory file, written only when there are marks)")
    ap.add_argument("--doc-cards", nargs="?", const="head", default=None, choices=("head", "model"),
                    help="row A52 slice 1 (off by default): a card for every /paste -- a rule title, the first two "
                         "sentences as its gist ('head'; 'model' asks the chat model), the date and the size -- in a "
                         "store beside the memory that keeps every pasted line; /docs and /forget doc <id>. Needs "
                         "--paste-mode document and --wall-clock")
    ap.add_argument("--doc-refs", action="store_true",
                    help="row A52 slice 2 (off by default): 'the book I pasted a week ago' resolved over the cards, a "
                         "3-turn focus, and a question asked as a reading of the document only on a turn that "
                         "resolves to one. Needs --doc-cards; not with --clarify or --tools")
    ap.add_argument("--doc-notes", default=None,
                    help="row A52 slice 3 (off by default): 'rule' (or 'sim:<tau>', 'margin:<tau>') writes told news "
                         "about the focused document as a dated note on it. Needs --doc-refs; not with --tell-voice")
    ap.add_argument("--keep-told-text", action="store_true",
                    help="decision 38 (off by default): every told sentence is kept beside its entry in the memory "
                         "file as an archive no route reads, so the memory can be re-encoded when the reader changes "
                         "(scripts/memory_export.py writes it out); it goes with its entry when that is forgotten, "
                         "superseded, merged or evicted")
    ap.add_argument("--trace", action="store_true",
                    help="row A55 (off by default): every turn's trace for the failure ladder in the metrics' "
                         "transcript -- each piece's route and the plan's reading, every write with its store, every "
                         "sleep and retirement, and per answer each look and each check (system.TurnTrace). It only "
                         "reads: every reply, route, write and store is what it is with the flag off")
    ap.add_argument("--thermal-guard", action="store_true",
                    help="pause decoding while the laptop's CPU is at or over 93 °C, until it is back to 85, and stop "
                         "on a sustained 97 or any 99 (thermal_probe.ThermalGovernor on the reader's model, which the "
                         "self bridge shares: the guard every long laptop job runs under). Off by default: the "
                         "shipped line is as before")
    ap.add_argument("--memory-mode", choices=MEMORY_MODES, default=MEMORY_MODES[0],
                    help="decision 63: 'simple' answers the ask route with A55-simple's R3 (every exchange kept word "
                         "for word in <memory>.exchanges.jsonl, a dense + BM25 hybrid search, the base model with "
                         "thinking and the decline line), in place of the reader and its checks; met bar E on A55's "
                         "sealed set (docs/log/a55-simple-sealed-judged.json). Every other route is unchanged. "
                         "'latent' (default) is the ask route as before")
    ap.add_argument("--dates", action="store_true",
                    help="a55_simple's R3D in the simple route: the person's words shown with the days their date phrases "
                         "fix, counted from the day each was said (jepa.mind.dates; a seeded row is never annotated); "
                         "needs --memory-mode simple. Off by default")
    ap.add_argument("--update-line", action="store_true",
                    help="a55_simple's R3U in the simple route: simple.UPDATE_LINE before the decline line (the later of "
                         "two notes holds); needs --memory-mode simple. Off by default")
    ap.add_argument("--chat-notes", choices=CHAT_NOTES, default=CHAT_NOTES_LATENT,
                    help="P5 (decision 64's next step): 'simple' shows a chat turn the exchange store's own words in "
                         "place of the latent memory's reconstructions of what was told (system.Mind._simple_notes), "
                         "whenever its recall shows any; needs --memory-mode simple. 'latent' (default) is the chat "
                         "route as before")
    ap.add_argument("--reader", choices=READER_FORMS, default=READER_LATENTS,
                    help="decision 46 (row A54): who reads an asked question's recall. 'latents' (default) is the "
                         "latent reader, as before. 'text' is --text-checkpoint, a text-trained reader built on the "
                         "latent reader's own base weights, handed each recalled entry's archived words (needs "
                         "--keep-told-text); an entry with none gets the latent reader's reconstruction. The chat "
                         "route and /why are unchanged")
    ap.add_argument("--text-checkpoint", default=None, help="at --reader text, the text reader's checkpoint")
    ap.add_argument("--text-reads", choices=TEXT_READS, default=TEXT_AFTER_FETCH,
                    help="at --reader text, whose call fetches during the answer: 'after-fetch' (shape H, the latent "
                         "reader's, the text reader reading the final entries) or 'own' (shape T, refused until the "
                         "text checkpoint has a query head and, under the call rule, a call head)")
    ap.add_argument("--checks-read", choices=CHECKS_READ, default=CHECKS_WORDS,
                    help="at --reader text, what --bind-check, --attr-check and --correct snap read: the text reader's "
                         "words (default) or the latent reader's reconstructions, as at --reader latents")
    ap.add_argument("--sleep-every", type=int, default=50, help="sentences told between clocked sleeps; 0 for none")
    ap.add_argument("--max-new-tokens", type=int, default=24)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--cpu-weights", choices=CPU_WEIGHTS, default="float16",
                    help="how the frozen base weights of the adapted layers are held on a CPU. float16 is the "
                         "default and is measured to change nothing the reader says; int8 is smaller and is a "
                         "different model; float32 is what a GPU run uses and what this did before A9")
    ap.add_argument("--threads", type=int, default=None, help="torch CPU threads; the default is torch's own")
    ap.add_argument("--max-rss-check", action="store_true", help="print peak RSS against A9's 2 GB at the end")
    ap.add_argument("--quiet", action="store_true", help="only the replies")
    args = ap.parse_args(argv)
    # Before anything is loaded: a tau file that is missing or holds no tau is a refusal, and
    # finding that out after a minute of loading on a queued laptop is the wrong order.
    hop_fire, hop_fire_from = resolve_fire(args.hop_fire)
    if args.record_attr and not args.attr_check:
        ap.error("--record-attr records the attribute check's scores: it needs --attr-check")
    if args.whole_turn == "v1.4" and args.memory_mode != MEMORY_SIMPLE:
        ap.error("--whole-turn v1.4 decides its marked questions by the simple route's store: it needs "
                 "--memory-mode simple")
    if args.chat_notes == CHAT_NOTES_SIMPLE and args.memory_mode != MEMORY_SIMPLE:
        ap.error("--chat-notes simple shows a chat turn the simple route's store: it needs --memory-mode simple")
    for flag, on in (("--dates", args.dates), ("--update-line", args.update_line)):
        if on and args.memory_mode != MEMORY_SIMPLE:
            ap.error(f"{flag} changes the simple route's prompt: it needs --memory-mode simple")
    if args.retire_attr_theta is not None and args.tell_unit != TELL_RETIRE:
        ap.error("--retire-attr-theta is read only at --tell-unit retire")
    if args.tell_voice != TELL_VOICE_OFF and not (args.bridge_lm or args.answerer == BRIDGE):
        ap.error("--tell-voice needs a model to speak with (--bridge-lm, or --answerer bridge)")
    a39_set = (args.stream or args.history_tokens is not None or args.bridge_chat_max_new_tokens is not None
               or args.loop_stop)
    if a39_set and not (args.bridge_lm or args.answerer == BRIDGE):
        ap.error("--stream, --history-tokens, --bridge-chat-max-new-tokens and --loop-stop are the chat route's: "
                 "they need a model that converses (--bridge-lm, or --answerer bridge)")
    if args.plain_when_empty and not (args.bridge_lm or args.answerer == BRIDGE):
        ap.error("--plain-when-empty is the chat route's prompt: it needs a model that converses (--bridge-lm, or "
                 "--answerer bridge)")
    # Row A38 step 8, refused here for the reasons `Mind` refuses them, only sooner.
    if args.no_system_on_tasks and not args.whole_turn:
        ap.error("--no-system-on-tasks reads the whole-turn plan to know a task turn: it needs --whole-turn")
    if args.no_system_on_tasks and args.clarify:
        ap.error("--no-system-on-tasks and --clarify are not measured together: the chat route may put a question back "
                 "instead of answering the task")
    if args.no_system_on_tasks and args.tools:
        ap.error("--no-system-on-tasks asks a task turn with no system message, and with --tools the template writes "
                 "their schemas into one: the two were never measured together")
    # Row A38 step 9: step 8's flag with one exception, so never beside it, and refused where step 8's is.
    if args.no_system_on_impersonal_tasks and args.no_system_on_tasks:
        ap.error("--no-system-on-impersonal-tasks is --no-system-on-tasks with one exception (row A38 step 9): give one "
                 "of the two")
    if args.no_system_on_impersonal_tasks and not args.whole_turn:
        ap.error("--no-system-on-impersonal-tasks reads the whole-turn plan to know a task turn: it needs --whole-turn")
    if args.no_system_on_impersonal_tasks and args.clarify:
        ap.error("--no-system-on-impersonal-tasks and --clarify are not measured together: the chat route may put a "
                 "question back instead of answering the task")
    if args.no_system_on_impersonal_tasks and args.tools:
        ap.error("--no-system-on-impersonal-tasks asks a task turn with no system message, and with --tools the "
                 "template writes their schemas into one: the two were never measured together")
    if args.think and not (args.bridge_lm or args.answerer == BRIDGE):
        ap.error("--think is the chat route's: it needs a model that converses (--bridge-lm, or --answerer bridge)")
    if args.think and args.loop_stop:
        ap.error("--think runs without --loop-stop (row A38 step 3's amendment: a reasoning trace repeats itself "
                 "legitimately, and the stop cut 5 of step 2's 7 unclosed think blocks); drop one")
    a45_parts = bool(args.tool_fixes or args.tool_grammar or args.tool_head or args.tool_prompt != PROMPT_TODAY)
    if (args.tools_a45 or a45_parts) and not args.tools:
        ap.error("--tools-a45, --tool-fixes, --tool-grammar, --tool-head and --tool-prompt are row A45's toolbox: they "
                 "need --tools")
    if a45_parts and not args.tools_a45:
        ap.error("--tool-fixes, --tool-grammar, --tool-head and --tool-prompt are parts of row A45's loop: add "
                 "--tools-a45")
    if args.tool_head is not None and not Path(args.tool_head).is_file():
        # Before anything is loaded, for the reason a missing tau file is refused here.
        ap.error(f"--tool-head reads its head and there is none at {args.tool_head} (scripts/a45_tools.py --mode fit "
                 "writes it)")
    if args.think and args.tools and not args.tools_a45:
        ap.error("--think was measured on the chat route without tools (row A38 step 4); drop --tools, or add "
                 "--tools-a45 (row A45's loop, which thinks)")
    if args.think_budget is not None and not args.think:
        ap.error("--think-budget closes a think block, and without --think nothing opens one (row A38 step 6); "
                 "add --think")
    if args.think_budget is not None and args.think_budget < 1:
        ap.error(f"--think-budget must be at least 1 token, got {args.think_budget}")
    if args.clarify_tau is not None and not args.clarify:
        ap.error("--clarify-tau is read only with --clarify")
    # Decision 46 (row A54), refused here for the reasons `Mind` refuses them, only sooner.
    if args.reader == READER_TEXT:
        if not args.text_checkpoint:
            ap.error("--reader text reads with a text-trained reader: name it with --text-checkpoint")
        if not args.keep_told_text:
            ap.error("--reader text reads the told archive: it needs --keep-told-text, or every entry told from here "
                     "on would reach the text reader as a reconstruction")
        if args.device == "cpu" and args.cpu_weights != "float32":
            ap.error("--reader text builds the text reader on the latent reader's float base layers, which "
                     f"--cpu-weights {args.cpu_weights} converts: add --cpu-weights float32")
        for on, what in ((args.answerer == BRIDGE, "--answerer bridge"), (bool(args.compose), "--compose"),
                         (args.clarify, "--clarify"), (bool(args.tools), "--tools")):
            if on:
                ap.error(f"--reader text is refused beside {what}: decision 46 puts the text reader on the ask route "
                         "alone, and nothing else was measured with it")
    elif args.text_checkpoint or (args.text_reads, args.checks_read) != (TEXT_AFTER_FETCH, CHECKS_WORDS):
        ap.error("--text-checkpoint, --text-reads and --checks-read are read only at --reader text")
    # Row A43, refused here for the reasons `Mind` refuses them, only sooner.
    if args.answer_tells and not (args.bridge_lm or args.answerer == BRIDGE):
        ap.error("--answer-tells answers a told turn on the chat route: it needs a model that converses (--bridge-lm, "
                 "beside the reader)")
    if args.answer_tells and args.clarify:
        ap.error("--answer-tells and --clarify are not measured together: a turn answering a pending question is "
                 "answered by the question asked again (row A40), and the chat route may put a question back")
    if args.answer_tells and args.tools and not args.tools_a45:
        ap.error("--answer-tells continues a told turn on the chat route, where a remember call would be a write the "
                 "told turn did not make: drop --tools (or add --tools-a45, whose loop asks it without tools)")
    if args.answer_tells and args.answerer == BRIDGE:
        # The window keeps the continuations (below), and at --answerer bridge the ask route reads the
        # window: a bridge refusal there re-asks with a wider recall that touches entries, so the stored
        # memory could drift from the flag off's. Measured (row A43's guard) with the reader answering.
        ap.error("--answer-tells was measured with --answerer reader: at --answerer bridge the ask route reads the "
                 "window the continuations enter, and its second look could touch other entries than the flag off's")
    if args.paste_mode and not (args.bridge_lm or args.answerer == BRIDGE):
        # Row A42 v2, refused here for the reason `Mind` refuses it, only sooner.
        ap.error("--paste-mode shows a pasted block on the chat route: it needs a model that converses (--bridge-lm, "
                 "beside the reader)")
    # Row A52, refused here for the reasons `Mind` refuses them, only sooner.
    if args.doc_cards and args.paste_mode != PASTE_DOCUMENT:
        ap.error("--doc-cards heads a pasted document's view with its card: it needs --paste-mode document")
    if args.doc_cards and not args.wall_clock:
        ap.error("--doc-cards dates every card with the wall clock: it needs --wall-clock")
    if args.doc_refs and not args.doc_cards:
        ap.error("--doc-refs resolves a reference over the cards: it needs --doc-cards")
    if args.doc_refs and (args.clarify or args.tools):
        ap.error("--doc-refs asks a question about a document with no system message: not with --clarify or --tools")
    if args.doc_notes is not None:
        from jepa.mind.docs import doc_notes_setting

        try:
            doc_notes_setting(args.doc_notes)
        except ValueError as exc:
            ap.error(str(exc))
        if not args.doc_refs:
            ap.error("--doc-notes attaches told news to the focused or referenced document: it needs --doc-refs")
        if args.tell_voice != TELL_VOICE_OFF:
            ap.error("--doc-notes names the document in the acknowledgement, which --tell-voice does not: not together")
    if args.self_route != SELF_ROUTE_V1 and not args.self_memory:
        ap.error("--self-route chooses which questions read the self store: it needs --self-memory")
    # Row A33 v2's flags, refused here for the reason `Mind` refuses them, only sooner.
    if args.self_verbatim and not args.self_memory:
        ap.error("--self-verbatim keeps the text of the self store's entries: it needs --self-memory")
    if args.self_bind and not args.self_verbatim:
        ap.error("--self-bind reads the recalled self entries' request lines, which only --self-verbatim keeps: it "
                 "needs --self-verbatim")
    if args.self_chat == SELF_CHAT_VERBATIM and not args.self_verbatim:
        ap.error("--self-chat verbatim shows a recalled self entry's stored words, which only --self-verbatim keeps: "
                 "it needs --self-verbatim")
    if args.self_route in SELF_ROUTE_HEADS:
        args.self_route_head = args.self_route_head or SELF_ROUTE_HEADS[args.self_route]
        if not Path(args.self_route_head).is_file():
            # Before anything is loaded, for the reason a missing tau file is refused here.
            ap.error(f"--self-route {args.self_route} reads its head and there is none at {args.self_route_head} "
                     f"({SELF_ROUTE_HEAD_WRITERS[args.self_route]} writes it)")
    elif args.self_route_head is not None:
        ap.error("--self-route-head is read only at --self-route v3 or v4")
    # Row A41 L1, by the same rule as the self route's heads.
    if args.whole_turn == WHOLE_TURN_L1:
        args.whole_turn_head = args.whole_turn_head or WHOLE_TURN_HEAD
        if not Path(args.whole_turn_head).is_file():
            ap.error(f"--whole-turn L1 reads its head and there is none at {args.whole_turn_head} "
                     "(scripts/whole_turn_probe.py --mode fit writes it)")
    elif args.whole_turn_head is not None:
        ap.error("--whole-turn-head is read only at --whole-turn L1")
    clarify_tau, clarify_tau_from = None, None
    if args.clarify:
        from jepa.mind.clarify import resolve_tau as resolve_clarify_tau

        try:
            clarify_tau, clarify_tau_from = resolve_clarify_tau(args.clarify_tau)
        except ValueError as exc:
            ap.error(str(exc))
    attr_tau, attr_tau_from = None, None
    if args.attr_check:
        from jepa.mind.attr import resolve_tau

        try:
            attr_tau, attr_tau_from = resolve_tau(args.attr_tau)
        except ValueError as exc:
            ap.error(str(exc))

    t0 = time.time()

    def say(text: str = "") -> None:
        if text:
            print(text, flush=True)

    from transformers.utils import logging as hf_logging

    hf_logging.disable_progress_bar()
    if args.threads:
        import torch

        torch.set_num_threads(int(args.threads))
    # Smaller base weights are a CPU inference path; a GPU run keeps whatever dtype it was built
    # with, so the flag is quietly inert there rather than an error the user has to route around.
    cpu_weights = args.cpu_weights if args.device == "cpu" else "float32"
    # Loaded when it is named, and at --answerer bridge whether or not it is: naming one beside
    # the reader is decision 20's arrangement, where the chat route has a model and the memory
    # route is still the reader's own attention over its entries. Nothing is fetched otherwise.
    # ...and at --correct denoise, which is a model pass and needs one: the reader's own weights
    # with the adapters off, which loads nothing extra and is the arrangement the string bench
    # measured the arm with (`docs/log/bench-strings-qwen2.md`).
    bridge_lm = args.bridge_lm or (DEFAULT_MODEL if args.answerer == BRIDGE else
                                   SELF_LM if args.correct == CORRECT_DENOISE else None)
    bridge_device = args.bridge_device or args.device
    # Decision 18's third route. On by default where there is a model that can hold a
    # conversation, and **off wherever there is not**, whatever was asked for: the latent reader
    # answers with a span or a refusal, so an assistant route in front of it would answer every
    # greeting with "I don't know." -- a worse failure than the one the route exists to fix.
    assistant = bool((bridge_lm is not None) if args.assistant is None else args.assistant)
    if assistant and bridge_lm is None:
        assistant = False
        say("--assistant needs a model that can converse (--answerer bridge, or --bridge-lm self beside the "
            "reader); routing tell/ask only")
    if args.whole_turn and not assistant:
        # Refused rather than switched off: the plan is read only on the assistant's turn, so a run
        # asked for it without one would record a setting that changed nothing.
        ap.error("--whole-turn reads a message whole for the assistant's chat route: it needs the assistant "
                 "(--assistant, with --bridge-lm or --answerer bridge)")
    if args.answer_tells and not assistant:
        # By the same rule: the flag is read only on the assistant's turn.
        ap.error("--answer-tells answers a told turn on the assistant's chat route: it needs the assistant "
                 "(--assistant, with --bridge-lm)")
    if args.paste_mode and not assistant:
        # By the same rule: a question that recalls a paste goes to the assistant's chat route.
        ap.error("--paste-mode answers a question that recalls a paste on the assistant's chat route: it needs the "
                 "assistant (--assistant, with --bridge-lm)")
    if args.self_verbatim and not bridge_lm:
        # Before the load, which `Mind` would otherwise spend before refusing it: the bridge is what
        # reads the entries' words.
        ap.error("--self-verbatim answers the self store from its entries' words with the bridge: it needs one "
                 "(--bridge-lm, --answerer bridge or --correct denoise)")
    # Row A17's tools, resolved by the same rule and with the same honesty: a toolbox that can
    # never be reached is the shape of setting this project keeps finding (a hop configured to run
    # on a look that never happens), so it is switched off out loud rather than attached and inert.
    # Off unless asked for, since 2026-09-21. It was on wherever a chat model was loaded, which
    # is every configuration the README tells a person to run; row A17 then measured what the
    # toolbox actually does at this model size and the answer was one call in thirty turns, a
    # `forget` on an id the model invented, which deleted the wrong entry and reported success
    # (`docs/log/a17-transcript-tools-qwen.md`). A destructive verb that fires on a guess does not
    # belong on by default in front of somebody's own memory file, and three documents already
    # said it was off; this is the code agreeing with them and with the measurement.
    tools_on = bool(args.tools)
    if tools_on and bridge_lm is None:
        tools_on = False
        say("--tools needs a model that can converse (--answerer bridge, or --bridge-lm self beside the "
            "reader); no tools are attached")
    elif tools_on and not assistant:
        tools_on = False
        say("--tools needs the assistant route (--assistant): the tools are the chat turn's, and with "
            "tell/ask routing only there is no chat turn to call them; no tools are attached")
    # Decision 20's phrasing, resolved by `Mind.load` from the same rule; None here means "its
    # default", and the flag is passed through so a run that asks for it at --bridge-lm self can
    # also switch it off.
    phrase = args.phrase
    if not args.quiet:
        say(f"loading {args.checkpoint} on {args.device} ({cpu_weights} base weights); this is the slow part"
            + (", and it is the only model: the chat route runs it with its adapters off" if bridge_lm == SELF_LM
               else f", and {bridge_lm} on {bridge_device} after it" if bridge_lm else ""))
    compose_kw = ({"compose": True, "compose_k": args.compose_k, "compose_min_sim": args.compose_min_sim,
                   "compose_strength": args.compose_strength, "compose_max": args.compose_max}
                  if args.compose else ({} if args.compose is None else {"compose": False}))
    mind = Mind.load(args.checkpoint, device=args.device, memory_path=args.memory, worth_path=args.worth,
                     k=args.k, hops=args.hops, expand_k=args.expand_k, expand_decay=args.expand_decay,
                     hop_k=args.hop_k, hop_min_sim=args.hop_min_sim, hop_when=args.hop_when,
                     hop_fire=hop_fire, hop_place=args.hop_place, hop_max=args.hop_max,
                     compose_slots=args.compose_slots,
                     recall_min_sim=args.recall_min_sim, abstain_threshold=args.abstain_threshold,
                     second_look=args.second_look, **compose_kw,
                     sleep_every=args.sleep_every or None, max_new_tokens=args.max_new_tokens,
                     cpu_weights=cpu_weights, answerer=args.answerer, bridge_gate=args.bridge_gate,
                     bridge_collapse=args.bridge_collapse, bridge_lm=bridge_lm,
                     bridge_device=bridge_device, bridge_max_new_tokens=args.bridge_max_new_tokens,
                     bridge_history=args.history, phrase=phrase, correct=args.correct,
                     **({"bind_check": True} if args.bind_check else {}),
                     # Row A14 T1; passed only away from the default, so a default run calls
                     # `Mind.load` as before.
                     **({"tell_unit": args.tell_unit} if args.tell_unit != TELL_SENTENCE else {}),
                     **({"attr_check": True, "attr_path": args.attr_path, "attr_tau": attr_tau}
                        if args.attr_check else {}),
                     # Row A14 T3, only when given; the probe is named once.
                     **({"retire_attr_theta": args.retire_attr_theta,
                         **({} if args.attr_check else {"attr_path": args.attr_path})}
                        if args.retire_attr_theta is not None else {}),
                     # Row A33, only when asked for, so a default run calls `Mind.load` as before.
                     **({"self_memory": True} if args.self_memory else {}),
                     # Row A33 v2's two flags, by the same rule (measured with v4's route, 2026-10-02).
                     **({"self_verbatim": True} if args.self_verbatim else {}),
                     **({"self_bind": True} if args.self_bind else {}),
                     # Rows A33 v2 and A33 routing v3 and v4, by the same rule; the head only at v3 and v4.
                     **({"self_route": args.self_route,
                         **({"self_route_head": args.self_route_head} if args.self_route in SELF_ROUTE_HEADS else {})}
                        if args.self_route != SELF_ROUTE_V1 else {}),
                     # Row A33 v5's chat slot, by the same rule.
                     **({"self_chat": args.self_chat} if args.self_chat != SELF_CHAT_RECONSTRUCT else {}),
                     # Row A34, by the same rule.
                     **({"tell_voice": args.tell_voice} if args.tell_voice != TELL_VOICE_OFF else {}),
                     # Row A40, by the same rule.
                     **({"clarify": True, "clarify_tau": clarify_tau} if args.clarify else {}),
                     # Row A41, by the same rule: True for v1, as every run before v2 passed it.
                     **({"whole_turn": True if args.whole_turn == WHOLE_TURN_V1 else args.whole_turn}
                        if args.whole_turn else {}),
                     # Row A41 L1's head, only at L1.
                     **({"whole_turn_head": args.whole_turn_head} if args.whole_turn == WHOLE_TURN_L1 else {}),
                     # Row A43, by the same rule: True for v1, as every A43 run passed it; "v2" for A43 v2.
                     **({"answer_tells": ANSWER_TELLS_VERSIONS[args.answer_tells]} if args.answer_tells else {}),
                     # Row A42 v2, by the same rule.
                     **({"paste_mode": args.paste_mode} if args.paste_mode else {}),
                     # Row A52, by the same rule: each flag only when on.
                     **({"wall_clock": True} if args.wall_clock else {}),
                     **({"doc_cards": args.doc_cards} if args.doc_cards else {}),
                     **({"doc_refs": True} if args.doc_refs else {}),
                     **({"doc_notes": args.doc_notes} if args.doc_notes else {}),
                     # Decision 38's told archive, by the same rule.
                     **({"keep_told_text": True} if args.keep_told_text else {}),
                     # Row A38 step 8, by the same rule.
                     **({"no_system_on_tasks": True} if args.no_system_on_tasks else {}),
                     # Row A38 step 9, by the same rule.
                     **({"no_system_on_tasks": NO_SYSTEM_IMPERSONAL} if args.no_system_on_impersonal_tasks else {}),
                     # Decision 46 (row A54), by the same rule.
                     **({"reader_form": READER_TEXT, "text_checkpoint": args.text_checkpoint,
                         "text_reads": args.text_reads, "checks_read": args.checks_read}
                        if args.reader == READER_TEXT else {}),
                     # Row A55's trace, by the same rule.
                     **({"trace": True} if args.trace else {}))
    if mind.bridge is not None:
        # Set here rather than threaded through `Mind.load`: the floor is this script's setting,
        # `Mind` neither reads it nor has an opinion about it, and the property validates the
        # range wherever it is assigned (`bridge.TextBridge.grounding`).
        mind.bridge.grounding = args.bridge_grounding
        # The same for the clock (2026-09-28): this script's setting, validated by the property.
        mind.bridge.max_seconds = args.bridge_max_seconds
        # Row A39, by the same rule; both None unless asked for.
        mind.bridge.chat_max_new_tokens = args.bridge_chat_max_new_tokens
        mind.bridge.history_tokens = args.history_tokens
        # Row A39 v2, by the same rule; False unless asked for.
        mind.bridge.loop_stop = bool(args.loop_stop)
        # Row A38 step 3, by the same rule; False unless asked for.
        mind.bridge.plain_when_empty = bool(args.plain_when_empty)
        # Row A38 step 4, by the same rule; and step 6's budget, None unless asked for.
        mind.bridge.think = bool(args.think)
        mind.bridge.think_budget = args.think_budget
    tool_a45 = None
    if tools_on and args.tools_a45:
        # Row A45: the same box with its protocol, and the head checked against the model that will read it
        # and against the schemas this box puts in the chat prompt.
        box = mind.attach_tools(k=args.k, protocol=ToolProtocol(fixes=args.tool_fixes, grammar=args.tool_grammar,
                                                                prompt=args.tool_prompt))
        tool_a45 = {"protocol": box.protocol.info, "head": None}
        if args.tool_head is not None:
            from jepa.mind.bridge import bridge_lm_shape, load_tool_head

            shape = bridge_lm_shape(mind.bridge)
            box.head = load_tool_head(args.tool_head, d_lm=shape["d"], n_layers=shape["n_layers"],
                                      dtype=shape["dtype"], device=shape["device"])
            import hashlib

            tool_a45["head"] = {"path": args.tool_head, "sha256": hashlib.sha256(Path(args.tool_head).read_bytes())
                                .hexdigest(), "config": box.head.config, "cut": box.head.cut}
    elif tools_on:
        # After the load and not inside it: a `ToolBox` runs over the `Mind` and cannot be built
        # before there is one (`Mind.attach_tools`). ``k`` is the run's own recall width, so a
        # ``recall`` call sees what a question of the same run would see.
        mind.attach_tools(k=args.k)
    # Decision 63 (2026-10-25): every exchange is kept word for word and the ask route is answered from them;
    # every other route is unchanged. Off (latent, the default) nothing here runs.
    exchanges = attach_simple(mind, args) if args.memory_mode == MEMORY_SIMPLE else None
    load_seconds = time.time() - t0
    start = mind.memory.stats()
    if args.thermal_guard:
        # After the memory's first read, where a capture of this load (`a57_longmemeval.chat_line`) has ended.
        import thermal_probe as TP

        TP.ThermalGovernor().attach(mind.reader.model.lm)
    if not args.quiet:
        held = start["n_fast"] + start["n_slow"]
        where = f" read from {args.memory}" if args.memory and held else ""
        say(f"ready in {load_seconds:.1f}s. {start['n_fast']} fast and {start['n_slow']} slow entries{where}. "
            f"Tell it something, ask it something, or /help.")

    turns: list[dict] = []
    first_answer_s: float | None = None
    first_answer_turn: int | None = None
    # The conversation so far, as (you, it) pairs. Only the bridge reads it (row A14), and only
    # the last ``--history`` of them: a follow-up depends on the turn before it, not on turn one.
    history: list[tuple[str, str]] = []
    # The answers to the turn just taken, so ``/why <that question>`` can say what the bridge had
    # really said when the grounding check turned it into a refusal.
    last: list = []
    # Row A39's sink, only with --stream: without it `turn_detail` is called as it always was.
    sink = StreamOut() if args.stream and mind.bridge is not None else None
    feed = iter(read_script(args.script)) if args.script else None
    while True:
        if feed is not None:
            line = next(feed, None)
            if line is None:
                break
            say(f"> {line}")
        else:
            try:
                line = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
        if not line:
            continue
        if args.paste_mode and line.split(" ", 1)[0].lower() == PASTE_OPEN:
            # Row A42 v2: the block's lines, one read each, then one paste. Off, /paste is the unknown
            # command it always was (`command`).
            def next_line() -> str | None:
                if feed is not None:
                    nxt = next(feed, None)
                    if nxt is not None:
                        say(f"> {nxt}")
                    return nxt
                try:
                    return input("> ")
                except (EOFError, KeyboardInterrupt):
                    print()
                    return None

            if not args.quiet:
                say(f"  pasting: send the block's lines, then {PASTE_CLOSE} on a line of its own")
            block, closed = read_paste(line[len(PASTE_OPEN):], next_line)
            t = time.time()
            got = mind.tell_paste("\n".join(block))
            if exchanges is not None:
                # Decision 63: each pasted line is an exchange of its own, with no reply after it.
                for row in block:
                    if row.strip():
                        exchanges.add(row, None, at=mind._now())
                exchanges.save()
            seconds = time.time() - t
            # Row A52: the paste's card, when --doc-cards keeps one; None everywhere else.
            card = mind.docs.of_paste(got.paste) if getattr(mind, "docs", None) is not None else None
            reply = paste_reply(got, closed, card)
            say(reply if args.quiet else f"{reply}   [{seconds:.2f}s]")
            # A paste is not a turn a model answered, so it does not enter the window (2026-09-28's rule).
            turns.append({"input": f"{PASTE_OPEN} ({len(block)} lines)", "reply": reply, "seconds": seconds,
                          "kind": "statement", "route": "paste",
                          "paste": {"id": got.paste, "mode": mind.paste_mode, "lines": len(block), "closed": closed,
                                    "units": len(got.sentences),
                                    "actions": dict(Counter(w.action for w in got.writes)), "text": "\n".join(block),
                                    **({"doc": None if card is None else card.summary()} if args.doc_cards else {})},
                          "writes": [{"sentence": s, "action": w.action, "outcome": ack_outcome(w.action),
                                      "entry_id": w.entry_id, "route": TELL, "old_id": None, "old": None}
                                     for s, w in zip(got.sentences, got.writes)],
                          "ack": None, "asks": []})
            continue
        t = time.time()
        quit_now, output = command(mind, line, memory_path=args.memory, last=last, assistant=assistant)
        if quit_now:
            break
        if quit_now is False:
            say(output)
            turns.append({"input": line, "reply": output, "seconds": time.time() - t, "kind": "command",
                          "route": None})
            continue
        clock_before, trims_before = bridge_counts(mind)
        cut_before, grew_before = bridge_tokens(mind)
        loops_before = bridge_loops(mind)
        thought_before, open_before, forced_before = bridge_thinking(mind)
        events_before = len(mind.tools.events) if tool_a45 is not None else 0
        # Row A38 step 8 (and step 9): chat prompts asked with no system message so far.
        bare_before = (int(getattr(mind.bridge, "n_no_system", 0))
                       if args.no_system_on_tasks or args.no_system_on_impersonal_tasks else 0)
        if sink is not None:
            sink.begin(t)
        reply, answers, routes = mind.turn_detail(line, history=history[-args.history:] if args.history else [],
                                                  assistant=assistant,
                                                  **({} if sink is None else {"stream": sink}))
        if exchanges is not None:
            # Decision 63: the turn and what was said back to it, every route, kept as R3 kept its own answers, dated
            # by the Mind's own clock, the one the route dates its question by.
            exchanges.add(line, plain_reply(reply), at=mind._now())
            exchanges.save()
        seconds = time.time() - t
        clock_after, trims_after = bridge_counts(mind)
        cut_after, grew_after = bridge_tokens(mind)
        loops_after = bridge_loops(mind)
        thought_after, open_after, forced_after = bridge_thinking(mind)
        # Only a turn a model answered enters the conversation window (2026-09-28). A told fact
        # lives in the memory, and its "Noted." in the window taught the chat model to answer
        # "Noted." to conversation (a14i turns 12, 27 and 30) while pushing the exchanges a
        # follow-up needs out of the last ``--history`` pairs.
        told = mind.last_turn.get("answer_tells")
        if told is not None:
            # Row A43: a told turn the model answered enters it as what the model said, without the
            # acknowledgement in front, for the same reason; one it said nothing to does not.
            if told["continued"]:
                history.append((line, told["continuation"]))
        elif any(r != TELL for r in routes):
            history.append((line, reply))
        last = answers
        # The turn's route, or "mixed" when its sentences disagreed (`route_counts`).
        route = routes[0] if routes and len(set(routes)) == 1 else ("mixed" if routes else None)
        # "question" is "this turn cost a model call", which for every run before --assistant is
        # exactly `is_question` over its sentences and now also covers a chat turn -- so A14's
        # per-turn bound, read off this cell, cannot miss the turns that are now the slowest.
        kind = "question" if answers else "statement"
        if kind == "question" and first_answer_s is None:
            # The turn's own seconds, not the seconds since the process started: A9's load bound
            # and its answer bound have been separate since the 2026-09-18 amendment, and folding
            # the load into the first answer made the row a measurement of this box's disk.
            first_answer_s, first_answer_turn = seconds, len(turns)
        streamed = sink is not None and sink.n > 0
        if streamed:
            # Row A39: the reply is on the screen already (`StreamOut`, which the turn's sink
            # received exactly as ``reply``); what is left is the line's end.
            print("" if args.quiet else f"   [{seconds:.2f}s]", flush=True)
        else:
            say(reply if args.quiet else f"{reply}   [{seconds:.2f}s]")
        # ``asks`` is per question and not per turn: how many entries it read, how close the
        # reader came to refusing (`Answer.p_abstain`) and whether a second look produced it. It
        # is what says *why* a threshold or a floor changed a transcript, in the artefact rather
        # than in somebody's reading of the markdown.
        # The bridge's clock and trim, which are counted on the bridge and not carried by the
        # `Answer`: exact per ask when the turn has one answer (every turn of both scripts), and
        # None per ask on a mixed turn, whose counts stay on the turn itself.
        hit_time_n, trimmed_n = clock_after - clock_before, trims_after - trims_before
        single = len(answers) == 1
        turns.append({"input": line, "reply": reply, "seconds": seconds, "kind": kind, "route": route,
                      "bridge_hit_time": hit_time_n, "bridge_trimmed": trimmed_n,
                      # Row A39: the token budget's cuts and the tokens generated on this turn, and
                      # when its first byte was shown -- streamed, the first piece; buffered, the
                      # whole reply, which is printed once the turn is over.
                      "bridge_hit_tokens": cut_after - cut_before, "bridge_new_tokens": grew_after - grew_before,
                      "first_byte_s": sink.first_s if streamed else seconds, "streamed": streamed,
                      # Row A39 v2: the generations the loop stop ended on this turn, only when on.
                      **({"bridge_hit_loop": loops_after - loops_before} if args.loop_stop else {}),
                      # Row A38 step 4, only when on: the reasoning shown before each chat reply of
                      # this turn (never in ``reply``, the history or the self store) and how many
                      # of those blocks the budget cut before any answer.
                      **({"thinking": list(mind.bridge.thoughts[thought_before:thought_after]),
                          "bridge_think_open": open_after - open_before} if args.think else {}),
                      # Row A38 step 6, only with a thinking budget: the blocks it closed on this turn
                      # (`TextBridge.n_think_forced`), each then answered. A forced close is not a cut.
                      **({"think_forced": forced_after - forced_before} if args.think_budget is not None else {}),
                      # Row A34: every write this turn made (unit, action, outcome, the route it
                      # ended on, and -- voiced -- the old value the reader reconstructed), and what
                      # the acknowledgement was given and whether it was used. Recorded in every
                      # arm, so the fixed-string floor is judged against the same reference.
                      "writes": [dict(w) for w in mind.last_turn["writes"]],
                      "ack": None if mind.last_turn["ack"] is None else dict(mind.last_turn["ack"]),
                      # Row A55: the turn's trace for the failure ladder (`system.TurnTrace`); absent with --trace
                      # off, so a transcript without it is the bytes it was.
                      **({"trace": mind.last_turn.get("trace")} if args.trace else {}),
                      # Row A40: every signal read this turn and what a pending question became;
                      # absent with --clarify off, so a transcript without it is the bytes it was.
                      **({"clarify": list(mind.last_turn.get("clarify") or [])} if args.clarify else {}),
                      # Row A41: the turn's plan (whole or not, why, what it told and asked);
                      # absent with --whole-turn off, by the same rule. None on a turn that answered
                      # a pending question (row A40's fold-back), which reads no plan.
                      **({"whole_turn": mind.last_turn.get("whole_turn")} if args.whole_turn else {}),
                      # Row A52 slice 2: the turn's reference, its resolution, what it hit and opened, the reading
                      # tasks, the notes and the focus before and after (`Mind._doc_turn_start`); absent with
                      # --doc-refs off, by the same rule.
                      **({"docs": mind.last_turn.get("docs")} if args.doc_refs else {}),
                      # Row A43: a told turn's acknowledgement, its continuation and what went to the
                      # self store, and when the continuation's first byte was shown (the turn's first
                      # byte is the acknowledgement's); None on a turn that was not all told. Absent
                      # with --answer-tells off, by the same rule.
                      **({"answer_tells": None if told is None else {
                          **told, "continuation_first_s": sink.past(len(told["ack"]) + 1) if streamed else None}}
                         if args.answer_tells else {}),
                      # Row A38 step 8: whether the turn read as a task (`system.task_turn`: "whole", "request" or
                      # None) and how many of its chat prompts were asked with no system message. Absent with
                      # --no-system-on-tasks off, by the same rule.
                      **({"task_turn": mind.last_turn.get("task_turn"),
                          "no_system": int(getattr(mind.bridge, "n_no_system", 0)) - bare_before}
                         if args.no_system_on_tasks else {}),
                      # Row A38 step 9, by the same rule, with the turn's reading by `system.about_the_user`.
                      **({"task_turn": mind.last_turn.get("task_turn"), "about_user": mind.last_turn.get("about_user"),
                          "no_system": int(getattr(mind.bridge, "n_no_system", 0)) - bare_before}
                         if args.no_system_on_impersonal_tasks else {}),
                      # Row A45, only with --tools-a45: per chat call of this turn, an injected call, the prefill,
                      # and each generation's cut, forced close, thinking and shaping; and the head's reading of the
                      # message before routing (score, fired, claimed by the self route, taken), None without one.
                      **({"tool_events": list(mind.tools.events[events_before:]),
                          "tool_head": mind.last_turn.get("tool_head")} if tool_a45 is not None else {}),
                      "asks": [{"question": a.question,
                                # Row A40: the question put back instead of this answer, when on.
                                **({"asked": a.asked} if args.clarify else {}),
                                # Which route produced this answer, and -- on the chat route --
                                # whether the reply used what was recalled (decision 18). None
                                # on every ask: a memory answer that used nothing is a refusal
                                # and is already counted as one.
                                "route": a.route, "from_memory": a.from_memory,
                                "abstained": a.abstained, "p_abstain": a.p_abstain,
                                "second_look": a.second_look, "n_recalled": len(a.recalled),
                                "recalled_sims": [round(float(r.sim), 4) for r in a.recalled],
                                # What the bridge was shown (row A14): the judgement of a wrong
                                # answer needs to separate a bad reconstruction from a bad
                                # reading of a good one, and the markdown cannot show it.
                                "answerer": a.answerer, "reconstructed": a.reconstructed,
                                # The grounding check. ``bridge_raw`` is what the model said and
                                # ``reply`` is what the user saw: they differ exactly when
                                # ``bridge_replaced`` is true, and counting the replaced answers
                                # that were *right* is how the check's price is paid openly.
                                "bridge_raw": a.bridge_raw, "bridge_grounding": a.bridge_grounding,
                                "bridge_replaced": a.bridge_replaced,
                                # ...and whether the bridge was asked at all: at
                                # --bridge-gate reader a question the reader refused never
                                # reaches it, and the refusal in the transcript is the
                                # reader's. None where no gate ran.
                                "bridge_gated": a.bridge_gated,
                                # ...and which recalled entries were kept out of its prompt as
                                # superseded (--bridge-collapse): ``n_recalled`` above is still
                                # the whole recall, so without this a transcript could not say
                                # why a turn's reconstructions are fewer than its entries.
                                "bridge_collapsed": a.bridge_collapsed,
                                # Decision 20's phrasing: what the model wrote and whether it
                                # kept the reader's span. ``question`` and the reply in the
                                # transcript are the sentence; ``abstained`` and every metric
                                # are the span, which is in "reply" only when the sentence was
                                # dropped -- so both are recorded here and neither is inferred.
                                "phrased": a.phrased, "phrase_kept": a.phrase_kept,
                                "span": a.text if a.phrase_kept is not None else None,
                                # Row A19's corrector: what it produced and its audit, which
                                # holds the draft under ``draft``. Both None where it did not
                                # run -- the setting off, a refusal, a question that recalled
                                # nothing -- and ``reply`` above is the corrected answer, so
                                # without these a transcript could not say what was changed.
                                "corrected": a.corrected, "correction": a.correction,
                                # Row A14, M3's binding check (--bind-check): whether it turned
                                # this answer into the refusal, and its audit with the answer it
                                # judged under ``draft``. Only when on.
                                **({"bind_rejected": a.bind_rejected, "bind": a.bind}
                                   if mind.bind_check else {}),
                                # Row A14, M4's attribute check, the same way; the per-carrier
                                # scores only under --record-attr.
                                **({"attr_rejected": a.attr_rejected,
                                    "attr": a.attr if args.record_attr or a.attr is None else
                                    {k: a.attr.get(k) for k in ("draft", "reason", "asked", "tau")}}
                                   if mind.attr_check else {}),
                                # Row A17: the calls this answer's model actually made, with
                                # their arguments, their results and any error. The rubric is
                                # judged off this field and not off the reply, which is the
                                # whole of "a call the model did not make is never credited".
                                "tool_calls": a.tool_calls,
                                # Row A31's call route, read off the Answer: the call head's
                                # probability at the answer cue, whether the hop fired, at which
                                # decode steps and how many entries it added. None where the
                                # route is off -- a chat turn, or --hop-when not "during".
                                "call_prob": getattr(a, "call_prob", None),
                                "call_fired": getattr(a, "call_fired", None),
                                "hop_steps": getattr(a, "hop_steps", None),
                                "hop_added": getattr(a, "hop_added", None),
                                # Decision 46 (row A54): what the text reader was handed and how each string was
                                # made (the archive's words or a reconstruction), only at --reader text.
                                **({"text_read": a.text_read} if args.reader == READER_TEXT else {}),
                                # 2026-09-28: whether --bridge-max-seconds cut a generation of
                                # this answer, and whether the reply was trimmed to a whole
                                # sentence for a cut (see ``bridge_hit_time`` on the turn).
                                "hit_time": bool(hit_time_n) if single else None,
                                "trimmed": bool(trimmed_n) if single else None}
                               for a in answers]})

    say(save(mind, args.memory))
    peak, hwm = ER.peak_rss_mb(), vm_hwm_mb()
    end = mind.memory.stats()
    later = turn_cell(turns, after=0 if first_answer_turn is None else first_answer_turn + 1)["max_s"]
    info = getattr(mind.reader, "info", None) or {}
    import torch  # already imported by the reader; here only to record the thread count

    header = {"checkpoint": args.checkpoint, "script": args.script, "device": args.device,
              "memory": args.memory, "git_head": ER.git_head(), "load_seconds": load_seconds,
              "peak_rss_mb": peak, "vm_hwm_mb": hwm, "first_answer_s": first_answer_s,
              "first_answer_turn": first_answer_turn, "later_turn_max_s": later,
              "cpu_weights": cpu_weights, "k": args.k, "hops": args.hops, "expand_k": args.expand_k,
              "expand_decay": args.expand_decay, "hop_k": args.hop_k, "hop_min_sim": args.hop_min_sim,
              "hop_when": args.hop_when, "hop_runs": mind.hop_runs,
              # Row A31's call route: the rule as `Mind` holds it, the tau file it was resolved
              # from (path, sha256, value; None when the rule was given literally), and the
              # during-decode settings the Mind itself reports (None unless --hop-when during).
              "hop_fire": hop_fire_text(getattr(mind, "hop_fire", None)), "hop_fire_from": hop_fire_from,
              "hop_during": getattr(mind, "hop_during", None),
              "bridge_max_seconds": getattr(mind.bridge, "max_seconds", None),
              "reader_can_hop": mind.can_hop, "recall_min_sim": mind.min_sim,
              "abstain_threshold": args.abstain_threshold, "second_look": args.second_look,
              "compose": mind.composes, "max_new_tokens": args.max_new_tokens,
              "answerer": mind.answerer, "bridge_gate": mind.bridge_gate,
              "bridge_collapse": mind.bridge_collapse,
              "bridge_lm": getattr(mind.bridge, "model_id", None),
              # Decision 20: whether that model is a second one or the reader's own with the
              # adapters off. The id says ``self:`` already; this is the same fact as a field, so
              # an artefact can be filtered on it without parsing a model name.
              "bridge_reader_lm": getattr(mind.bridge, "is_reader_lm", None),
              "bridge_device": bridge_device if bridge_lm else None,
              "bridge_max_new_tokens": args.bridge_max_new_tokens if bridge_lm else None,
              "bridge_grounding": args.bridge_grounding if bridge_lm else None,
              "history": args.history, "assistant": assistant, "phrase": mind.phrase,
              # Row A17: whether a chat turn could call anything here, and which tools. None
              # means it could not, which is the row's floor arm and every run before 2026-09-21.
              "tools": None if mind.tools is None else list(mind.tools.names),
              # Row A45, only with --tools-a45: the protocol, the head (path, sha256, configuration, cut) and
              # what the head cost over the run.
              **({"tool_a45": {**tool_a45, "head_cost": None if mind.tools.head is None else
                               {"n_scored": mind.tools.head.n_scored, "n_skipped": mind.tools.head.n_skipped,
                                "seconds": mind.tools.head.seconds}}}
                 if tool_a45 is not None else {}),
              # Row A19: which corrector re-read the answers of this run. Recorded at every
              # setting, "off" included, because unlike the phrasing it replaces what the
              # transcript says and what a rubric judges.
              "correct": mind.correct,
              # Row A14, M3's binding check, only when on, so a transcript without it is the
              # bytes it was.
              **({"bind_check": True} if mind.bind_check else {}),
              # Row A14 T1's write unit, by the same rule: absent means "sentence".
              **({"tell_unit": mind.tell_unit} if mind.tell_unit != TELL_SENTENCE else {}),
              # Row A14 T3's veto, by the same rule: absent means T2's rule.
              **({"retire_attr_theta": mind.retire_attr_theta} if mind.retire_attr_theta is not None else {}),
              # Row A14, M4, by the same rule: absent means off.
              **({"attr_check": {"path": args.attr_path, "tau": attr_tau, "tau_from": attr_tau_from}}
                 if mind.attr_check else {}),
              # Row A33, by the same rule: absent means off.
              **({"self_memory": mind.said.stats()} if getattr(mind, "said", None) is not None else {}),
              # Row A33 v2's two flags, by the same rule, as the `Mind` holds them.
              **({"self_verbatim": True} if getattr(mind, "self_verbatim", False) else {}),
              **({"self_bind": True} if getattr(mind, "self_bind", False) else {}),
              # ...and the route, absent at v1's rule; a learned route's head by its path and sha256.
              **({"self_route": mind.self_route,
                  **({"self_route_head": {"path": args.self_route_head, "sha256": mind.self_route_head_sha256}}
                     if mind.self_route in SELF_ROUTE_HEADS else {})}
                 if getattr(mind, "self_route", SELF_ROUTE_V1) != SELF_ROUTE_V1 else {}),
              # ...and row A33 v5's chat slot, absent at the reconstruction, as the `Mind` holds it.
              **({"self_chat": mind.self_chat}
                 if getattr(mind, "self_chat", SELF_CHAT_RECONSTRUCT) != SELF_CHAT_RECONSTRUCT else {}),
              # Row A34: recorded at every setting, "off" included, because the arms differ by it.
              "tell_voice": mind.tell_voice,
              # Row A39: recorded at every setting, off included, because its arms differ by them.
              "stream": bool(sink is not None), "history_tokens": args.history_tokens,
              "bridge_chat_max_new_tokens": args.bridge_chat_max_new_tokens,
              # Row A39 v2, only when on: absent means off, so an off run's artefacts are what they were.
              **({"loop_stop": True} if args.loop_stop else {}),
              # Row A38 step 3, by the same rule.
              **({"plain_when_empty": True} if args.plain_when_empty else {}),
              # Row A38 step 4, by the same rule.
              **({"think": True} if args.think else {}),
              # Row A38 step 6, by the same rule.
              **({"think_budget": args.think_budget} if args.think_budget is not None else {}),
              # Row A40, only when on: absent means off.
              **({"clarify": True, "clarify_tau": clarify_tau, "clarify_tau_from": clarify_tau_from}
                 if args.clarify else {}),
              # Row A41, only when on, with the rule that ran (its fingerprint pins the measured one):
              # True for v1, as before v2, and "v2" or "v3" by name.
              **({"whole_turn": True if getattr(mind, "whole_turn_rule", WHOLE_TURN_V1) == WHOLE_TURN_V1
                  else mind.whole_turn_rule,
                  "whole_turn_fingerprint": whole_turn_fingerprint(getattr(mind, "whole_turn_rule", WHOLE_TURN_V1))}
                 if mind.whole_turn and getattr(mind, "whole_turn_rule", WHOLE_TURN_V1) != WHOLE_TURN_L1 else {}),
              # Row A41 L1: its fingerprint is taken over the head as well, which is recorded by path and sha256
              # with what its forwards cost.
              **({"whole_turn": WHOLE_TURN_L1,
                  "whole_turn_fingerprint": whole_turn_l1_fingerprint(args.whole_turn_head),
                  "whole_turn_head": {"path": args.whole_turn_head, "sha256": mind.whole_turn_head_sha256},
                  "whole_turn_cost": dict(mind.whole_turn_cost)}
                 if mind.whole_turn and getattr(mind, "whole_turn_rule", WHOLE_TURN_V1) == WHOLE_TURN_L1 else {}),
              # Row A43, only when on, as the `Mind` holds it: True for v1, as before v2, and "v2" by name.
              **({"answer_tells": True if mind.answer_tells == ANSWER_TELLS_ON else mind.answer_tells}
                 if getattr(mind, "answer_tells", ANSWER_TELLS_OFF) != ANSWER_TELLS_OFF else {}),
              # Row A42 v2, only when on, as the `Mind` holds it.
              **({"paste_mode": mind.paste_mode} if getattr(mind, "paste_mode", None) is not None else {}),
              # Row A52, by the same rule: the flags as the `Mind` holds them, and the store at the end.
              **({"wall_clock": True} if getattr(mind, "wall_clock", False) else {}),
              **({"doc_cards": mind.doc_cards, "doc_refs": mind.doc_refs, "doc_notes": mind.doc_notes,
                  "docs": mind.docs.summary()} if getattr(mind, "docs", None) is not None else {}),
              # Decision 38's told archive, by the same rule.
              **({"keep_told_text": True} if getattr(mind, "keep_told_text", False) else {}),
              # Row A55's trace, by the same rule.
              **({"trace": True} if getattr(mind, "trace", False) else {}),
              # Decision 46 (row A54): the text reader and its checkpoint by its bytes, only at --reader text: absent
              # means the latent reader read, so a latents run's artefacts are the bytes they were.
              **({"reader": mind.reader_record(),
                  "text_checkpoint": {"path": args.text_checkpoint, "sha256": ER.sha256_file(args.text_checkpoint)}}
                 if args.reader == READER_TEXT else {}),
              # Row A38 step 8, by the same rule, as the `Mind` holds it.
              **({"no_system_on_tasks": True} if getattr(mind, "no_system_on_tasks", False)
                 and getattr(mind, "no_system_on_tasks", False) != NO_SYSTEM_IMPERSONAL else {}),
              # Row A38 step 9, by the same rule.
              **({"no_system_on_impersonal_tasks": True}
                 if getattr(mind, "no_system_on_tasks", False) == NO_SYSTEM_IMPERSONAL else {}),
              **peak_gpu_mb(),
              "lm": info.get("lm"), "encoder_form": info.get("encoder_form"),
              "memory_injection": info.get("memory_injection"), "torch_threads": torch.get_num_threads(),
              "memory_stats": end, "fast": end["n_fast"], "slow": end["n_slow"]}
    if args.transcript:
        Path(args.transcript).parent.mkdir(parents=True, exist_ok=True)
        Path(args.transcript).write_text(render_transcript(turns, header), encoding="utf-8")
        print(f"wrote {args.transcript} ({len(turns)} turns)", flush=True)
    if args.metrics:
        Path(args.metrics).parent.mkdir(parents=True, exist_ok=True)
        Path(args.metrics).write_text(json.dumps(a9_report(turns, header), indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.metrics}", flush=True)

    def verdict(value, bound, name: str, digits: int = 1, unit: str = "s", row: str = "A9") -> None:
        if value is None:
            return
        print(f"{'PASS' if value <= bound else 'FAIL'}  {name} {value:.{digits}f} {unit} "
              f"({row}: under {bound:.0f} {unit})", flush=True)

    if converses(header):
        # A9's bounds are the four-core box's and a conversational model does not run there
        # (decision 16), so such a run is scored against A14's own per-turn bound and nothing else.
        verdict(turn_cell(turns, "question")["max_s"], A14_TURN_S, "slowest question turn", digits=2, row="A14")
        if header.get("stream"):
            # Row A39: a streamed chat turn is read by its first byte, and the card by its peak.
            a39 = a39_report(turns, header)
            verdict(a39["first_byte_max_s"], A39_FIRST_BYTE_S, "slowest first byte of a chat turn", digits=2,
                    row="A39")
            verdict(a39["peak_gpu_mb"], A39_GPU_MB, "peak GPU memory", digits=0, unit="MB", row="A39")
        print(f"      model load {load_seconds:.1f} s, peak RSS {peak:.0f} MB"
              + ("" if hwm is None else f", VmHWM {hwm:.0f} MB") + " (A9's bounds are the VPS's and are not read here)",
              flush=True)
        return 0
    verdict(load_seconds, A9_LOAD_S, "model load")
    verdict(first_answer_s, A9_FIRST_ANSWER_S, "first answer after the load")
    verdict(later, A9_TURN_S, "slowest later turn", digits=2)
    if args.max_rss_check or args.script:
        print(f"{'PASS' if peak <= A9_RSS_MB else 'FAIL'}  peak RSS {peak:.0f} MB "
              f"(A9: under {A9_RSS_MB:.0f} MB)" + ("" if hwm is None else f"; VmHWM {hwm:.0f} MB"), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
