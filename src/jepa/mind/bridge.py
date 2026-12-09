"""The text bridge: an instruct model that answers in sentences from reconstructed memories.

Acceptance row **A14** and decision 16 of `docs/plan/endgame.md` (2026-09-19). The 360M reader
answers a question with a span or a refusal and cannot converse; what is useful under it is the
memory. So the product configuration changes nothing about what is stored -- text becomes
vectors at the edge, the gate, sleep and forgetting run on vectors, and the store holds no
words -- and decodes only at the interface: the reader reconstructs the entries a question
recalled (row A7, 0.942 token accuracy), and *this* model reads those reconstructions as text,
with the question and the last few turns, and answers in sentences.

Why the price is stated here rather than discovered later: a reconstruction error propagates
into the answer, which is why A14's ceiling is this same model reading the **gold told lines**
with no reconstruction in the way (`TextBridge.answer` takes bare strings for exactly that arm)
and its floor is the latent reader alone.

Four rules this module keeps, each because its absence is a defect this project has already
paid for:

* **Nothing here reads stored text.** ``Recall.debug_text`` exists for debugging and is never
  touched: every string that reaches this model came out of the reader's mouth, so no number
  produced through the bridge can secretly be a number produced by the pre-image
  (`src/jepa/mind/types.py`).
* **The prompt is a pure function** (`build_messages`), so what the model is asked can be
  tested without a model, and a change to the wording is a change to a tested string.
* **The abstention rule is the system's**, imported from `jepa.mind.system` and not written
  again: A3 counts refusals, and two spellings of "does it refuse?" in one repository is how a
  row gets measured against a rule nothing else uses.
* **The bridge may only say what the memory said** (`grounding_score`), because a 1.5B instruct
  model asked about a life it was shown nothing about will invent one. Also a pure function, and
  also testable without a model.

A third prompt was added on 2026-09-20 (decision 18): `build_chat_messages` and ``chat_many``,
for a turn that is neither a fact about the user nor a question about what the user told it -- a
greeting, a request, a task. It is the same memories in front of the same model, with the rules
of a plain assistant and **neither** the refusal instruction nor the grounding replacement,
because a task answer is not a memory claim. What survives is the honesty rule: it may say what
it likes as itself and nothing as a memory that is not in the list.

**The model may be the reader's own** (`TextBridge.from_reader`, ``--bridge-lm self``, decision
20, 2026-09-20). The reader is now Qwen2.5-1.5B-Instruct with two LoRA adapters, and a second
copy of it does not fit the laptop's 6 GB beside the first. It does not have to: switching the
adapters off and reading no memory leaves the published instruct model
(`reader.ReaderModel.adapters_off`), which is exactly what `TextBridge.load` would have
downloaded. Everything else here is unchanged -- the prompts, the grounding check, the batching,
the greedy left-padded decoding -- and ``model_id`` says ``self:<lm>`` so no artefact can be read
as one from a run with two models in it.

**The chat route may call tools** (row A17, decision 25, 2026-09-21). When a `tools.ToolBox` is
handed to ``chat_many``, the six tools go to the chat template's own ``tools`` argument, the reply
is read for ``<tool_call>`` blocks, each call is run and its result appended as the template
expects, and the model is asked again -- at most `MAX_TOOL_CALLS` calls to a turn. Two rules of
that loop are the row's bars and are stated here because they are what makes it measurable: every
record comes out of `tools.parse_tool_calls` over the model's **own output**, so a call it did not
make cannot be credited to it; and the memory is written only by a ``remember`` call, because the
chat route writes nothing itself and the loop has no other way in.

A fourth prompt comes with it (`build_phrase_messages`, ``phrase_many``): the *reader* answers a
memory question with a span, and the same weights under the same switch write that span as one
plain sentence. It is kept only if the sentence still contains the span
(`jepa.mind.data.contains`), so the sentence can change the wording around the answer and never
the answer -- the reader's number is what is scored either way, and a phrasing that lost the
name is thrown away rather than said.

**Row A45** (pre-registered 2026-10-03): a toolbox built with a `tools.ToolProtocol` runs in its own
loop (`TextBridge._chat_with_tools_a45`), which may run on the thinking line: the think block is
generated freely, a call may follow it in Qwen3's own ``<tool_call>`` format, and the reply after the
tool result continues, each generation under the thinking budget. On a loaded model it may hold the
call body to the offered tools (`tools.CallGrammar`, a logits processor that never touches the think
block or the prose), prefill the call's opening when a tool-necessity head (`ToolHead`) fires on the
turn's own prompt state, and inject a gold call (the oracle arm). An A17 box, without a protocol, runs
the loop it always ran, and every path without a toolbox is untouched.

**Row A45 v2** (pre-registered 2026-10-05): with ``protocol.v2`` the same loop refuses a call identical to one
already made in the turn (`REPEATED_CALL`) and answers a turn whose budget is spent with one more generation with no
tools offered. Its first gate is here too: `TextBridge.call_margin`, the model's own untrained first-token call margin
with the tools in the template, read by `CallMarginGate`.

Numpy and the standard library only at import; torch and transformers arrive inside ``load``.
"""
from __future__ import annotations

import contextlib
import re
import time
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from .data import contains, normalize_answer
from .system import is_abstention
from .tools import (CALL_CLOSE, CALL_OPEN, PROMPT_TOOL_CENTRIC, CallGrammar, TokenMasker, call_key,
                    parse_tool_calls, schemas_sha256, strip_tool_calls)

# Decision 16 fixes the model: fp16 it is about 3.1 GB and fits the laptop's 6 GB beside the
# reader and the encoder, and nothing the user says leaves the machine. The fallback is from the
# reader's own family, for a box where the first is not cached.
DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
FALLBACK_MODEL = "HuggingFaceTB/SmolLM2-1.7B-Instruct"
# ``--bridge-lm self``: no second model at all, the reader's own weights with the adapters off
# (`TextBridge.from_reader`, decision 20). A reserved *value* of the model-id flag and not a
# separate flag, because "which model answers a chat turn" is one question with one answer.
SELF_LM = "self"
# Two plain sentences fit in far fewer; 64 is the room for a sentence that has to name a date or
# a firm, and it is also the per-turn budget A14's 3 s bound is read against.
DEFAULT_MAX_NEW_TOKENS = 64
# Turns, as (user, assistant) pairs, kept in front of the model. Six is two exchanges more than
# any follow-up in `configs/a14-turns.txt` needs and still a short prompt.
DEFAULT_HISTORY = 6
# Row A39 ("room to talk", pre-registered 2026-09-30). All three are **off unless set** on a
# bridge (`TextBridge.chat_max_new_tokens`, ``history_tokens``, and a stream sink passed to
# `TextBridge.chat_many`), so every run before the row generates exactly as it did. On, the chat
# route may write 768 new tokens -- room for a function or a real explanation, where 64 cut both
# -- and its history window is 1,536 tokens of whole turns in the bridge's own tokenizer, so six
# long replies cannot make a prompt the 6 GB card has no KV room for (112 KB a token on Qwen3-1.7B,
# so the two together are about 250 MB). The ask route's 24 and the voice's 32 are not touched.
A39_CHAT_MAX_NEW_TOKENS = 768
A39_HISTORY_TOKENS = 1536
# What a streamed reply that the budget or the clock cut ends with. A streamed reply has already
# been shown, so it cannot be trimmed back to a sentence as a buffered one is (`trim_to_sentence`);
# it is marked instead, and the mark is part of the text the caller gets.
CUT_MARK = "[cut]"
# Row A39 v2's loop stop (decided 2026-10-01, `docs/plan/endgame.md`, "A39 v2 step 1"). It is **off
# unless set** (`TextBridge.loop_stop`), and like the budget above it belongs to the chat route
# alone. A greedy decode that starts repeating itself never stops on its own: v1's ceiling ended a
# DNS answer with 85 lines of ";; 48. 12.34.56.78  IN A 93.184.216.34", the number counting up,
# until the 4,096-token budget cut it. A reply stops once its last `LOOP_NGRAM` tokens have
# occurred `LOOP_REPEATS` times without overlapping (`LoopCheck`). The check only stops a reply and
# never edits a token, so a reply it does not stop is the reply it would have been. A stopped one
# is a cut like the budget's: marked when streamed, trimmed when buffered.
#
# Set on design data only: the 280 chat replies of v1's ceiling, on and m2 arms and v2's dev
# ceiling, in Qwen3's tokens (`tests/test_bridge_loop_stop.py`). At 32 and 4 it stops three, all
# degenerate: the DNS answer; a B-tree answer that printed one tree for steps 5 to 9; and an email
# test list growing ".co.uk.com". No other reply holds any 32-token span more than twice. At 16 it
# also stopped four test suites that reuse one fixture, which is code and not a loop. A loop it
# misses runs to the budget and is cut there, as without the stop; a stop it gets wrong cuts an
# answer, so precision is what the numbers were chosen for.
LOOP_NGRAM = 32
LOOP_REPEATS = 4
# Row A38 step 4 (pre-registered 2026-10-01, `docs/plan/endgame.md`): Qwen3's thinking on the chat
# route, **off unless set** (`TextBridge.think`). What the model writes between the two tags is its
# reasoning: streamed to the user with the tags shown as marks (`THINK_SHOWN`), so the first byte
# stays fast, and never kept as the reply -- only the answer after it is, which is what history and
# the self store then hold (`split_thinking`). Step 3 measured it on maths: 0.83 against base's 0.76
# and product-v2's 0.64, at about 3.3 times the seconds, with the loop stop off.
THINK_OPEN, THINK_CLOSE = "<think>", "</think>"
THINK_SHOWN = {THINK_OPEN: "[thinking]", THINK_CLOSE: "[/thinking]"}
# Row A38 step 6 (pre-registered 2026-10-02, `docs/plan/endgame.md`): Qwen3's own thinking budget,
# **off unless set** (`TextBridge.think_budget`, which needs ``think``). A think block still open after
# the budget's new tokens is closed with this text, written by the model token by token, and the model
# answers from what it has thought (`qwen3-tech`; `docs/research/06-iterative-refinement-and-beyond-gpu.md`,
# Part D). It is the Qwen docs' code verbatim (`qwen-quickstart-budget`): the report's prose ends in
# "</think>." and the code is what Qwen runs. Step 4 lost HumanEval because 58 of its 68 failures were
# blocks the 2,048 budget cut before any code.
THINK_EARLY_STOP = ("\n\nConsidering the limited time by the user, I have to give the solution based on the "
                    "thinking directly now.\n</think>\n\n")
# The batch the model generates at once. The laptop has one GPU and 6 GB; an evaluation asks
# hundreds of questions and a per-question call would spend all of A14's time in the launcher.
DEFAULT_BATCH = 8
# Tool calls one turn may run (row A17). Three, because the hardest turn of
# `configs/a17-turns.txt` needs three -- today, recall, calculate -- and because a loop with no
# ceiling is a loop that can spend a laptop's evening on a model that decided to keep looking
# something up. A turn that hits the ceiling ends with whatever prose it has, which is a visible
# failure in the transcript rather than an invisible cost.
MAX_TOOL_CALLS = 3
# What the model is told when what it wrote could not be read as a call. Said once per turn: a
# model that cannot produce the format twice will not produce it on the third try either, and the
# turn is better spent answering.
MALFORMED_CALL = ("That was not a readable tool call. {error} Either write one "
                  "<tool_call>{{\"name\": ..., \"arguments\": {{...}}}}</tool_call> block, or just answer.")
# Row A45: what a streamed tool loop shows the user in place of a call block, which is the model talking
# to the toolbox and not to them (`_CallHidden`).
TOOL_SHOWN = "[tool call]"
# Row A45 v2 (pre-registered 2026-10-05): what the model is shown in place of the result of a call identical to one
# it already made in the turn, which is not run again (A45's guards found identical calls repeated to the budget).
REPEATED_CALL = ("You already made this exact call in this turn, and its result is above; it was not run again. "
                 "Use that result, or answer.")
# Row A45's tool-centric arm (`tool_centric_system`): the chat system message without the memory framing --
# no "personal memory", no recalled list, no honesty rule about the list -- and the memory reached through
# the tools alone. Written before any reply, as the arm's one change.
TOOL_CENTRIC_RULE = ("You can call tools while you help: recall looks up anything the user told you before, "
                     "remember stores something they ask you to note, forget deletes something they ask you to "
                     "forget, explain says where an answer comes from, calculate works out arithmetic exactly, and "
                     "today gives the date. Call one whenever the request needs it, and answer from what it "
                     "returns. Never say a tool found, stored or deleted something unless a call you made "
                     "returned that.")

# The three rules of the system message, as constants because the tests pin them and a reworded
# instruction is a changed experiment, not a typo fix.
CONFLICT_RULE = "When two memories conflict, the later one is what is true now."
ANSWER_RULE = "Answer the question in one or two plain sentences, using only those memories."
ABSTAIN_INSTRUCTION = "If they do not contain the answer, reply exactly \"I don't know.\""
SYSTEM = ("You are an assistant with a personal memory of what one person has told you about their life. "
          "The memories listed below are things that person told you, oldest first. "
          f"{CONFLICT_RULE} {ANSWER_RULE} {ABSTAIN_INSTRUCTION}")

# The same three positions for a turn that is **not** a question about what the user told it:
# a greeting, a request, a task (``build_chat_messages``, decision 18 of `docs/plan/endgame.md`,
# 2026-09-20). The difference from ``SYSTEM`` is the whole of the third route: the model is asked
# to do the thing and to converse, not to answer from the list and refuse when the list is
# silent, because a task answer is not a memory claim and "I don't know." to "write two sentences
# about my cat" is not an honest refusal but a failure to do the work. What survives unchanged is
# the recency rule -- the list is still a clock -- and the honesty rule, which is the one thing a
# chat turn must keep: the model may say anything it likes *as itself*, and nothing that is not
# in the list *as a memory*.
CHAT_USE_RULE = ("Use them when they bear on what is being said, and otherwise answer out of your own "
                 "knowledge.")
# "At most three short sentences, plain text" since 2026-09-28: "a few sentences" let Qwen3 write
# markdown lists that ran into the 64-token budget mid-word, and those same long replies were the
# 3.03 s breach of A14's per-turn bound (`docs/log/2026-09-28.md`).
CHAT_ANSWER_RULE = ("Do what is asked or reply to the conversation, naturally, in at most three short sentences "
                    "of plain text, with no lists or headings.")
# Row A39's amendment (manager, 2026-09-30, before any GPU run): with room to talk, the three-
# sentence rule would make the row's own budget unused, so a chat turn run with a chat budget of
# its own (`TextBridge.chat_max_new_tokens`) is asked to answer as fully as the request needs
# instead. The budget, and not the stream, is the switch: a stream is how a reply is shown, so a
# streamed turn says exactly what the same turn buffered would have said (tested on a loaded
# model). With no chat budget the rule above is the one in the prompt, byte for byte.
CHAT_LONG_ANSWER_RULE = ("Do what is asked or reply to the conversation, naturally: answer as fully as the "
                         "request needs, briefly when it is small talk, and put any code in fenced code blocks.")
CHAT_HONESTY_RULE = ("Never state as a memory anything that is not in the list: if what is asked needs "
                     "something the memory does not hold, say so plainly and do as much of it as you can "
                     "without inventing it.")
# The identity sentence exists because of the user's first live session on 2026-09-20: asked
# its name, the stock 1.5B model with its own identity prompt gone answered "I am called
# Claude" -- the most common assistant persona in the synthetic conversations such models are
# trained on, not anything in this repository (no prompt, module or memory named one). An
# assistant that does not know what it is will borrow a name, so the prompt tells it the
# truth (decision 22): it is the base model the checkpoint was trained over, with FFT -- the
# memory layer of this repository -- attached. It is not renamed; a name it was not given is
# as much a fabrication as a fact it was not told.
GENERIC_MODEL = "an open language model"


def chat_identity(model_name: str | None = None) -> str:
    """The first sentence of every chat turn's system message: what the model is, truthfully."""
    who = str(model_name).strip() if model_name else GENERIC_MODEL
    return (f"You are {who}, connected to a personal-memory layer called FFT (Food For Thought) built in this "
            "repository. If asked who or what you are, say that, and do not claim any other name or maker.")


def chat_system(model_name: str | None = None, *, long_answers: bool = False,
                instruction: str | None = None) -> str:
    """The chat system message for a base model of a given name (`CHAT_SYSTEM` is the generic one).
    ``long_answers`` is row A39's amendment: `CHAT_LONG_ANSWER_RULE` in place of `CHAT_ANSWER_RULE`.
    ``instruction`` is a toolbox's own sentence, after the rules (row A40 v2-requests: when to call
    ``ask_user``); None, the default, leaves the message byte for byte what it was."""
    answer = CHAT_LONG_ANSWER_RULE if long_answers else CHAT_ANSWER_RULE
    system = (f"{chat_identity(model_name)} You have a personal memory of what one person has told you about "
              "their life. The memories listed below are things that person told you, oldest first. "
              f"{CONFLICT_RULE} {CHAT_USE_RULE} {answer} {CHAT_HONESTY_RULE}")
    return f"{system} {instruction.strip()}" if instruction and instruction.strip() else system


def plain_chat_system(model_name: str | None = None, *, instruction: str | None = None) -> str:
    """The chat system message of a turn that recalled **nothing**, with `TextBridge.plain_when_empty`
    on (row A38 step 3, pre-registered 2026-10-01): the identity line alone (`chat_identity`).

    Step 2 measured the chat route 0.14 below plain Qwen3 on GSM8K, losing on reasoning, and the
    one thing the base arm does not get is this module's framing: a memory it was told about, the
    conflict, use, answer and honesty rules, and "Memories: none." With no entry in front of the
    model none of that has anything to act on, so step 3 asks whether it only costs. The identity
    line stays because of the 2026-09-20 session ("I am called Claude"). A toolbox's own sentence
    (``instruction``, row A40's "when to call ask_user") stays too: it belongs to the tool, which is
    still offered, and not to the memory."""
    who = chat_identity(model_name)
    return f"{who} {instruction.strip()}" if instruction and instruction.strip() else who


def tool_centric_system(model_name: str | None = None, *, long_answers: bool = False) -> str:
    """Row A45's tool-centric arm: the identity line, `TOOL_CENTRIC_RULE` and the answer rule, and none
    of `chat_system`'s memory framing. The arm tests whether that framing ("the memories listed below")
    is why the model does not call (`docs/research/25-agency.md`, section 8)."""
    answer = CHAT_LONG_ANSWER_RULE if long_answers else CHAT_ANSWER_RULE
    return f"{chat_identity(model_name)} {TOOL_CENTRIC_RULE} {answer}"


CHAT_SYSTEM = chat_system(None)
MEMORY_HEADER = "Memories, oldest first:"
NO_MEMORIES = "Memories: none. You were told nothing that bears on this."

# The fourth prompt (decision 20, 2026-09-20): a question, the reader's own answer to it, and one
# sentence out. There is **no memory in it at all** and no history -- everything this prompt is
# allowed to say is already in the two lines it is given, which is what makes the containment
# check afterwards a real check and not a formality. The rule says "word for word" because the
# thing being protected is the span: a phrasing that respells an invented surname loses exactly
# what the memory was asked for.
#
# Reworded 2026-09-28 (row A14, "the call-enabled assistant"). The old last clause, "add nothing
# that is not in it", is what Qwen3 obeyed literally: three of four phrasings came back as the
# bare span and the fourth echoed the question (`phrasing_did_something`). A sentence *needs*
# the question's words -- "Your brother lives in Karsholm." is the span plus "brother lives" --
# so they are now allowed by name, with the one pronoun turn a person makes ("my" to "your"), and
# what stays forbidden is a new fact. One worked example rides in front of the real question
# (`PHRASE_EXAMPLE`), because a 1.7B model follows a shown sentence more reliably than a
# described one. The check afterwards is unchanged: containment of the span, and not the span or
# the question handed back.
PHRASE_RULE = ("You are given a question someone asked and the short answer to it. Write one short sentence "
               "answering the question, addressed to them. Use the answer word for word. You may reuse the "
               "question's words, turning my into your; add no other fact. Reply with the sentence and nothing "
               "else.")
PHRASE_SYSTEM = PHRASE_RULE
# ``(question, span, sentence)``: the worked example `build_phrase_messages` shows before the real
# question. Its sentence passes the very checks a phrasing is kept by (`contains`,
# `phrasing_did_something`) -- pinned by a test, since an example that fails them would teach the
# model the shape the check throws away. Karsholm is in no transcript script (`configs/a14b-turns.txt`,
# `configs/a14j-twohop-turns.txt`), so the example cannot hand a real turn its answer.
PHRASE_EXAMPLE = ("Where does my brother live?", "Karsholm", "Your brother lives in Karsholm.")
# The refusal itself, taken out of the instruction rather than written a second time: a replaced
# answer has to be *the* phrase the model was told to use, or the transcript would hold two
# spellings of "it does not know" and `is_abstention` would recognise one of them.
ABSTAIN_TEXT = ABSTAIN_INSTRUCTION.split('"')[1]

# Row A34 (pre-registered 2026-09-30): a tell turn acknowledged by the model and not by a fixed
# string. The model is given what the memory *already did* -- it decides nothing, and every word it
# may say about the memory is on the lines in front of it. 32 new tokens under the bridge's clock;
# a reply the budget or the clock cut is thrown away for the fixed string (`TextBridge.ack_many`).
ACK_MAX_NEW_TOKENS = 32
ACK_RULE = ("The user has just told you something and your memory has already dealt with it; the line "
            "under their words says what it did. Reply in one short, natural sentence that acknowledges "
            "what they said and says truthfully what your memory did: kept it, updated an older fact "
            "(name the old value only if it is given), already knew it, or did not keep it. Do not ask a "
            "question, add nothing they did not say, and never claim a change the line does not report.")
ACK_SYSTEM = ACK_RULE
# What each outcome is called in the prompt. Plain words and not the labels: the model reads them.
ACK_NOTE = {"stored": "Memory: kept this as a new fact.",
            "updated": "Memory: updated an older fact on the same subject.",
            "repeat": "Memory: already knew this; nothing changed.",
            "refused": "Memory: did not keep this; it is not a fact worth storing."}
ACK_OLD_NOTE = 'Memory: updated an older fact; before this it held: "{old}"'
# ``(told, outcome, old, reply)``: the one worked exchange in front of the real turn, as
# `PHRASE_EXAMPLE` is for the phrasing. Olek, Brisk and Tarnby are in no transcript script.
ACK_EXAMPLE = ("My brother Olek has moved to Tarnby.", "updated", "My brother Olek lives in Brisk.",
               "Got it, I've updated that: Olek lives in Tarnby now, not Brisk.")
# Words that claim the memory changed something. An acknowledgement carrying one when no write
# was an update is replaced by the fixed string (the pre-registration's "it never claims an
# update the memory did not make"); a word the user's own sentence used is an echo and not a claim.
_UPDATE_CUE = re.compile(r"\b(updat\w*|replac\w*|chang\w*|overwr\w*|correct\w*|no longer|instead of|"
                         r"used to|previously|any ?more)\b")
_REPEAT_CUE = re.compile(r"\b(already|again|knew|i know|still have|same as before)\b")
_REFUSE_CUE = re.compile(r"\b(not keep\w*|didn ?t keep|did not keep|won ?t keep|will not keep|not (?:going to )?"
                         r"(?:save|store|note|remember|record)\w*|nothing to (?:save|store|note|keep)|skip\w*|"
                         r"won ?t (?:save|store|note|remember)|wasn ?t (?:kept|saved|stored)|not something i)\b")
_KEEP_CUE = re.compile(r"\b(noted|note of|got it|sav(?:e|ed)|stored|remember\w*|kept|keep that|added|recorded|"
                       r"i ll keep|will keep|understood)\b")


def _cue_text(text: str) -> str:
    """Lower case, apostrophes dropped and punctuation spaced, so a cue is matched on words."""
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", str(text).lower().replace("'", " ").replace("’", " ")).split())


def _cues(pattern: re.Pattern, reply: str, told: str = "") -> list[str]:
    """The cue words ``pattern`` finds in ``reply`` that ``told`` does not also contain."""
    said = _cue_text(told)
    return [m.group(0) for m in pattern.finditer(_cue_text(reply)) if m.group(0) not in said]


def claims_update(reply: str, told: str = "") -> bool:
    """Does ``reply`` say the memory changed something, beyond what the user's own words said?"""
    return bool(_cues(_UPDATE_CUE, reply, told))


def ack_consistent(reply: str, outcome: str, told: str = "") -> tuple[bool, str]:
    """Row A34's CPU keyword check: does an acknowledgement contradict what the write did?

    ``(consistent, reason)``. A check for **contradiction**, not for quality, which is the judge's:
    an update must be said to be one; a new fact must not be called a repeat, an update or a
    refusal; a repeat must not be called an update or a refusal; a refusal must not be called kept.
    Cue words the told sentence itself used are echoes and are skipped. The fixed strings pass
    every outcome but ``updated`` ("Noted." says nothing changed), which is why they are its floor.
    """
    upd, rep = _cues(_UPDATE_CUE, reply, told), _cues(_REPEAT_CUE, reply, told)
    ref, keep = _cues(_REFUSE_CUE, reply, told), _cues(_KEEP_CUE, reply, told)
    if outcome == "updated":
        if ref:
            return False, f"refusal cue {ref[0]!r} on an update"
        return (True, "update named") if upd else (False, "no update cue")
    if upd:
        return False, f"update cue {upd[0]!r} on {outcome}"
    if outcome == "stored":
        if ref:
            return False, f"refusal cue {ref[0]!r} on a new fact"
        return (False, f"repeat cue {rep[0]!r} on a new fact") if rep else (True, "no contradiction")
    if outcome == "repeat":
        return (False, f"refusal cue {ref[0]!r} on a repeat") if ref else (True, "no contradiction")
    if outcome == "refused":
        if keep and not ref:
            return False, f"keep cue {keep[0]!r} on a refusal"
        return (False, f"repeat cue {rep[0]!r} on a refusal") if rep and not ref else (True, "no contradiction")
    raise ValueError(f"no tell outcome {outcome!r}")


def ack_user_line(told: str, outcome: str, old: str | None = None) -> str:
    """One told unit as the acknowledgement prompt shows it: the words, then what was done."""
    if outcome not in ACK_NOTE:
        raise ValueError(f"no tell outcome {outcome!r}")
    note = (ACK_OLD_NOTE.format(old=str(old).strip()) if outcome == "updated" and old and str(old).strip()
            else ACK_NOTE[outcome])
    return f'You said: "{str(told).strip()}"\n{note}'


def build_ack_messages(items: Sequence[tuple[str, str, str | None]]) -> list[dict]:
    """The chat messages that acknowledge one tell turn (row A34): the rule, the worked example,
    then the turn -- each unit it wrote as its words and what the write did, with the old value an
    update replaced where one was read.

    ``items`` is ``(told, outcome, old)`` per unit written, ``outcome`` one of ``stored``,
    ``updated``, ``repeat``, ``refused``. No memories, no history: the acknowledgement is about
    this turn's writes, and everything it may say about them is in the last message. Pure, like
    every prompt in this module, so what is asked is a tested string.
    """
    items = list(items)
    if not items:
        raise ValueError("an acknowledgement needs at least one write")
    told_x, outcome_x, old_x, said_x = ACK_EXAMPLE
    return [{"role": "system", "content": ACK_SYSTEM},
            {"role": "user", "content": ack_user_line(told_x, outcome_x, old_x)},
            {"role": "assistant", "content": said_x},
            {"role": "user", "content": "\n".join(ack_user_line(t, o, old) for t, o, old in items)}]


@dataclass
class AckReply:
    """One acknowledgement: ``text`` to say, or None when the caller must say its fixed string,
    with ``reason`` saying why (``cut_tokens``, ``cut_time``, ``failed``, ``empty``, ``abstained``,
    ``claims_update``). ``raw`` is what the model wrote, kept for the transcript either way."""

    text: str | None
    reason: str | None
    raw: str

# Row A14's first transcript scored 25 of 30 and three of the five misses were one shape: nothing
# relevant was recalled and the instruct model answered from its own priors anyway -- "I am
# currently employed as a teacher at the local school" with only "I live in Porthlesem, in a flat
# above a launderette." in front of it, "Yes, you have a sister named Lina" with only the
# daughter's birthday (`docs/log/2026-09-19.md`, "A14 transcript, first run"). The bridge may only
# say what the memory said, and the grounding check makes that so **lexically**: a non-refusal
# whose content words are mostly not in the words it was shown is replaced by the refusal, which
# is what the rubric would have wanted there and which also triggers the second look.
#
# The price is real and is stated here rather than discovered later: a correct answer phrased in
# words the memory did not use ("you typically cook..." for "When people come over I cook...") is
# refused too. It is measurable because `BridgeAnswer.raw_text` keeps what the model actually
# said and ``replaced`` says it was dropped, so a transcript can count the right answers this
# rule threw away beside the fabrications it caught.
DEFAULT_GROUNDING = 0.5

# A token is a run of letters and digits; a hyphen *inside* one keeps it whole, so the shed code
# "Brandleth-4412" and a compound like "smoke-grey" are matched as single words and cannot be
# half-invented. An apostrophe splits, which is what makes "daughter's" match the memory's
# "daughter" and leaves an "s" behind for the stopword list.
_TOKEN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")

# Words that carry no fact: determiners, pronouns, prepositions, conjunctions, auxiliaries, the
# two answer-shape words ("yes", "no") and the fragments an apostrophe leaves behind ("don't" ->
# "don", "t"). Deliberately short. Every word dropped here is a word a fabrication may invent for
# free, so nothing that could be an answer is on it -- not "one", not a weekday, not a number.
STOPWORDS = frozenset("""
a about after also am an and any are as at
be because been before being both but by
can could
d did do does doing
each every
for from
had has have having he her hers him his how
i if in into is it its itself
just
ll m me mine my myself
no nor not now
of on or our ours out over own
re s shall she should since so some such
t than that the their theirs them then there these they this those through to too
under until up us
ve was we were what when where whether which while who whom whose why will with within without
would yes yet you your yours
may might must
ain aren cant couldn didn doesn don hadn hasn haven isn mustn shan shouldn wasn weren won wouldn
""".split())


def tokens(text: str) -> list[str]:
    """``text`` as lower-cased word tokens, in order (see ``_TOKEN`` for what counts as one)."""
    return _TOKEN.findall(str(text).lower())


def content_words(text: str) -> list[str]:
    """``tokens`` without the words that carry no fact (``STOPWORDS``)."""
    return [t for t in tokens(text) if t not in STOPWORDS]


def grounding_score(answer: str, shown_texts: Sequence[str], question: str = "",
                    history: Sequence = ()) -> float:
    """The fraction of ``answer``'s content words that the model was actually given.

    "Given" is **every** token -- content word or not -- of the texts the bridge was shown, of
    the question, and of what the **user** said in the turns of history in front of it. The
    question counts because it names the subject the answer is entitled to repeat ("Do I have a
    sister?" gives "sister"), and the user's earlier turns count because a follow-up may
    legitimately reuse the words of the exchange it follows. The bridge's *own* earlier replies
    do not count: they are not evidence, and crediting them let a fabrication stand on an
    earlier reply's wording (the first transcript's turn 25 reached 2/3 through "named" in the
    landlady answer two turns before). A follow-up that repeats what the bridge said earlier is
    grounded by the memory that said it first, or it is not grounded.

    A pure function of its arguments and of nothing else, so the rule that decides whether an
    answer survives can be read, tested and argued with without loading a model. An answer with
    no content words left ("Yes." after a yes/no question) scores 1.0: it asserts nothing the
    memory could have failed to supply.
    """
    given: set[str] = set()
    for text in shown_texts or ():
        given.update(tokens(text))
    given.update(tokens(question))
    for turn in history or ():
        given.update(tokens(turn if isinstance(turn, str) else tuple(turn)[0]))
    words = content_words(answer)
    if not words:
        return 1.0
    return sum(1 for word in words if word in given) / len(words)


@dataclass
class BridgeAnswer:
    """One answer from the bridge, and what it cost.

    ``abstained`` is the system's own rule (`jepa.mind.system.is_abstention`) read over this
    model's words, so a refusal counts the same here as it does for the reader.

    ``prompt_tokens`` and ``new_tokens`` are **0 when no tokenizer is attached** -- a bridge
    driven by an injected ``generate_fn`` in a test, or by one with no ``count_tokens`` -- and
    are the real counts on a loaded model. Zero is said rather than guessed: a fabricated token
    count in an artefact is worse than a missing one. ``seconds`` is the wall time of the call
    that produced it, divided by the batch when several were generated together, which is the
    convention `system.Answer.seconds` already uses.

    ``raw_text`` is what the model said and ``text`` is what the caller gets: they differ only
    when the grounding check replaced the answer with the refusal, and ``replaced`` says so.
    Keeping both is what makes the check's price countable -- a transcript can ask how many of
    the replaced answers were right. ``grounding_score`` and ``grounded`` are **None when the
    check did not run**: on a refusal (there is nothing in "I don't know." the memory could have
    failed to supply) and at ``grounding=0.0``. None rather than 1.0, because a number nothing
    computed is the shape of defect this project keeps paying for.

    ``memory_score`` and ``from_memory`` are the **chat** route's own pair (``chat_many``,
    decision 18) and are None everywhere else. They are not the grounding check and nothing is
    replaced by them: the score is the fraction of the reply's content words that came out of the
    *entries alone* -- not the question, not the history, which is what the check credits -- and
    the flag is that score against the same floor. A chat turn is allowed to answer out of the
    model's own knowledge, so the flag is a *label* on the reply and never a veto: "you asked for
    three names for a grey cat and here they are" is a good answer that used no memory, and a
    transcript that could not tell it from "your cat is called Widdop" would be reading two
    different things as one.

    ``tool_calls`` is row A17's record: one dict per call the model made, in the order it made
    them, each holding the tool's name, the arguments it sent, what it was shown back, any error
    and whether the call was run (`tools.ToolBox.run`). It is **None when no toolbox was
    attached** and ``[]`` when one was and the model called nothing -- a distinction the row needs,
    because "it had tools and used none" and "it had none" are different turns. Every entry is
    built from what `tools.parse_tool_calls` read out of the model's own output, so a call that is
    not here is a call that was not made.
    """

    text: str
    abstained: bool = False
    prompt_tokens: int = 0
    new_tokens: int = 0
    seconds: float = 0.0
    raw_text: str = ""
    grounding_score: float | None = None
    grounded: bool | None = None
    replaced: bool = False
    memory_score: float | None = None
    from_memory: bool | None = None
    tool_calls: list[dict] | None = None
    # 2026-09-28: why the generation ended (`cut_reason`, or `CUT_LOOP` for row A39 v2's loop stop;
    # None where nothing could tell, as on an injected generator with no token counter), and
    # whether ``text`` was cut back to its last complete sentence because of it
    # (`trim_to_sentence`, chat route only). ``raw_text`` keeps what the model said before the trim.
    cut: str | None = None
    trimmed: bool = False
    # Row A38 step 4: with `TextBridge.think` on, the reasoning the model wrote before its answer
    # (`split_thinking`). ``text`` is the answer alone and ``raw_text`` what the model wrote, think
    # block included. None with thinking off, and on a reply that held no block.
    thinking: str | None = None
    # Row A38 step 6: whether the thinking budget (`TextBridge.think_budget`) closed this reply's think
    # block, in which case ``raw_text`` holds `THINK_EARLY_STOP` where the model was made to stop. None
    # when no budget was in force.
    think_forced: bool | None = None

    @property
    def hit_time(self) -> bool:
        """The clock (``TextBridge.max_seconds``) and not the reply ended this generation."""
        return self.cut == CUT_TIME

    def __post_init__(self) -> None:
        # On an answer nothing replaced the two are the same string, so a caller that builds a
        # `BridgeAnswer` by hand does not have to say it twice.
        if not self.raw_text:
            self.raw_text = self.text


def entries_with_ranks(entries: Sequence) -> list[tuple[str, int]]:
    """``(text, age_rank)`` for each non-empty recalled entry, in the order given.

    An entry is ``(text, age_rank)`` -- the rank is the number it is printed under, so the
    ordering the reader was given is the ordering the model sees and can count on when the last
    of two conflicting memories is the current one. A bare string is accepted and numbered by
    its position, which is what A14's ceiling arm hands over: gold told lines, in the order they
    were said, with no reconstruction between them and the model.
    """
    out: list[tuple[str, int]] = []
    for i, entry in enumerate(entries or [], start=1):
        if isinstance(entry, str):
            text, rank = entry, i
        else:
            text, rank = entry[0], entry[1]
        text = str(text).strip()
        if text:
            out.append((text, int(rank)))
    return out


def entry_texts(entries: Sequence) -> list[str]:
    """Just the words of each recalled entry, without the numbering `render_memories` adds.

    This and not the rendered block is what the grounding check compares against: the header and
    the list numbers are this module's words, not the memory's, and counting them as given would
    let an answer be grounded in "memories", "oldest" or "none".
    """
    return [text for text, _ in entries_with_ranks(entries)]


def render_memories(entries: Sequence) -> str:
    """The recalled entries as a numbered list, oldest first (`entries_with_ranks`)."""
    lines = [f"{rank}. {text}" for text, rank in entries_with_ranks(entries)]
    return "\n".join([MEMORY_HEADER] + lines) if lines else NO_MEMORIES


def stop_ids(tokenizer) -> list[int]:
    """Where a generated turn ends: end of text, and end of **turn** where the vocabulary has one.

    An instruct model that runs past ``<|im_end|>`` writes the next turn of the conversation
    itself. A name is added only when the vocabulary really holds it, because
    ``convert_tokens_to_ids`` answers with the unknown id otherwise and a wrong stop id truncates
    real answers. One implementation for the loaded bridge and for the reader's own model
    (`TextBridge.load`, `TextBridge.from_reader`), which share a tokenizer family and must share
    the stop.
    """
    stops = {tokenizer.eos_token_id}
    vocab = tokenizer.get_vocab()
    for name in ("<|im_end|>", "<|end|>", "<|eot_id|>"):
        if name in vocab:
            stops.add(int(vocab[name]))
    return sorted(i for i in stops if isinstance(i, int) and i >= 0)


def kept_turns(history: Sequence, max_history: int = DEFAULT_HISTORY, *, max_tokens: int | None = None,
               count: Callable[[str], int] | None = None) -> list[tuple[str, str]]:
    """The turns that actually reach the model, oldest first.

    The last ``max_history`` pairs, with a pair that has an empty half dropped: a turn with no
    reply is a turn the model cannot learn anything from, and an empty message some chat
    templates refuse. Shared by `build_messages` and the grounding check, so the words an answer
    is allowed to reuse are exactly the words the model was shown and never a turn that fell off
    the front of the window.

    ``max_tokens`` is row A39's budget (None, the default, is the turn count alone): of those
    pairs, whole turns are kept **newest first** while the user's and the assistant's words,
    counted by ``count``, fit in it, and the first turn that does not fit ends the window -- a
    window with a hole in it would put a follow-up next to the wrong exchange. A turn is never
    cut in half, and ``max_history`` stays the ceiling on the number of turns.
    """
    kept = list(history or ())
    kept = kept[-int(max_history):] if int(max_history) > 0 else []
    out: list[tuple[str, str]] = []
    for pair in kept:
        user, assistant = str(pair[0]).strip(), str(pair[1]).strip()
        if user and assistant:
            out.append((user, assistant))
    if max_tokens is None:
        return out
    if count is None:
        raise ValueError("a token budget for the history needs something to count tokens with")
    fit: list[tuple[str, str]] = []
    used = 0
    for user, assistant in reversed(out):
        used += int(count(user)) + int(count(assistant))
        if used > int(max_tokens):
            break
        fit.append((user, assistant))
    return fit[::-1]


class _StreamTrim:
    """A stream sink as the caller sees it: the text a buffered reply would have been, in pieces.

    A buffered reply is stripped (`TextBridge._generate`), so the stream drops the whitespace in
    front of the first word and holds back trailing whitespace until more text follows it. What
    reached the sink, joined, is then exactly the stripped reply, which is what lets `chat.py`
    print a streamed turn once and never twice.
    """

    def __init__(self, sink: Callable[[str], None]) -> None:
        self.sink, self.started, self.pending, self.said = sink, False, "", []

    def __call__(self, chunk: str) -> None:
        text = self.pending + str(chunk or "")
        if not self.started:
            text = text.lstrip()
            if not text:
                self.pending = ""
                return
            self.started = True
        body = text.rstrip()
        self.pending = text[len(body):]
        if body:
            self.said.append(body)
            self.sink(body)

    @property
    def text(self) -> str:
        return "".join(self.said)


def split_thinking(text: str) -> tuple[str | None, str, bool]:
    """A thinking reply as ``(thinking, answer, closed)``: what the model reasoned, what it
    concluded, and whether every think block it opened was closed (row A38 step 4).

    The answer is `scripts/bench_product.py`'s ``strip_thinking_all`` rule exactly, so the product
    keeps the words A38 step 4's benchmark half scored (tested against it): every block removed; an
    unclosed block removes everything after it, because the budget ran out mid-thought and nothing
    was concluded; a close with no open before it is a block the template opened in the prompt, and
    what precedes it is reasoning too. ``thinking`` is the blocks' contents joined, or None when the
    reply holds no block at all; ``closed`` is False exactly when ``think_unclosed`` there is True.
    """
    s = str(text)
    thought: list[str] = []
    first_close, first_open = s.find(THINK_CLOSE), s.find(THINK_OPEN)
    if first_close >= 0 and (first_open < 0 or first_close < first_open):
        thought.append(s[:first_close])
        s = s[first_close + len(THINK_CLOSE):]
    out, pos, closed = [], 0, True
    while True:
        start = s.find(THINK_OPEN, pos)
        if start < 0:
            out.append(s[pos:])
            break
        out.append(s[pos:start])
        end = s.find(THINK_CLOSE, start)
        if end < 0:
            thought.append(s[start + len(THINK_OPEN):])
            closed = False
            break
        thought.append(s[start + len(THINK_OPEN):end])
        pos = end + len(THINK_CLOSE)
    thinking = "\n".join(t.strip() for t in thought) if thought else None
    return thinking, "".join(out).strip(), closed


def _tag_tail(text: str) -> int:
    """How many characters at the end of ``text`` could be the start of a think tag."""
    for n in range(max(len(THINK_OPEN), len(THINK_CLOSE)) - 1, 0, -1):
        tail = text[-n:]
        if len(tail) == n and any(tag.startswith(tail) and tag != tail for tag in THINK_SHOWN):
            return n
    return 0


class _ThinkShown:
    """Row A38 step 4: a thinking reply's stream as the user sees it, each think tag replaced by its
    mark (`THINK_SHOWN`). It sits behind `_StreamTrim`, so what the bridge keeps is the model's own
    text, tags and all, and only the screen sees the marks. A piece that ends in part of a tag is
    held until the tag is whole, so a mark is never shown in halves; `close` sends what is held."""

    def __init__(self, sink: Callable[[str], None]) -> None:
        self.sink, self.held = sink, ""

    def __call__(self, chunk: str) -> None:
        text = self.held + str(chunk or "")
        keep = _tag_tail(text)
        text, self.held = (text[:-keep], text[-keep:]) if keep else (text, "")
        for tag, mark in THINK_SHOWN.items():
            text = text.replace(tag, mark)
        if text:
            self.sink(text)

    def close(self) -> None:
        held, self.held = self.held, ""
        if held:
            self.sink(held)


def _partial_tail(text: str, tag: str) -> int:
    """How many characters at the end of ``text`` could be the start of ``tag``."""
    for n in range(len(tag) - 1, 0, -1):
        if text.endswith(tag[:n]):
            return n
    return 0


class _CallHidden:
    """Row A45: a tool loop's stream as the user sees it, every ``<tool_call>...</tool_call>`` block
    replaced by `TOOL_SHOWN`. It sits behind `_ThinkShown` (or straight behind `_StreamTrim` with thinking
    off), so what the bridge keeps is the model's own text and only the screen loses the calls. Text that
    may be the start of a tag is held until it is known; `close` sends what is held, unless it is inside
    a call that never closed (the turn's budget, or a cut), which the user is not shown either.

    The reasoning, between the thinking marks (`THINK_SHOWN`), passes through untouched: a call is read
    from the answer after the think block only (`TextBridge._chat_with_tools_a45`), so a tag the model
    writes while it thinks is no call, and one it never closed must not hide the answer that follows
    (amended 2026-10-04). With ``think`` off there are no marks, and none is looked for."""

    def __init__(self, sink: Callable[[str], None], *, think: bool = True) -> None:
        self.sink, self.held, self.inside, self.thinking = sink, "", False, False
        self.think = bool(think)

    def mark(self) -> None:
        """A call the user did not see the model write (the oracle's injected one), shown as one."""
        self.sink(TOOL_SHOWN + "\n")

    def __call__(self, chunk: str) -> None:
        text, self.held, out = self.held + str(chunk or ""), "", []
        opened, closed = THINK_SHOWN[THINK_OPEN], THINK_SHOWN[THINK_CLOSE]
        while text:
            if self.thinking:
                end = text.find(closed)
                if end < 0:
                    keep = _partial_tail(text, closed)
                    out.append(text[:len(text) - keep])
                    self.held, text = (text[-keep:] if keep else ""), ""
                    continue
                out.append(text[:end + len(closed)])
                text, self.thinking = text[end + len(closed):], False
                continue
            if self.inside:
                end = text.find(CALL_CLOSE)
                if end < 0:
                    keep = _partial_tail(text, CALL_CLOSE)
                    self.held, text = (text[-keep:] if keep else ""), ""
                    continue
                text, self.inside = text[end + len(CALL_CLOSE):], False
                continue
            start, think = text.find(CALL_OPEN), text.find(opened) if self.think else -1
            if think >= 0 and (start < 0 or think < start):
                out.append(text[:think + len(opened)])
                text, self.thinking = text[think + len(opened):], True
                continue
            if start < 0:
                keep = max(_partial_tail(text, CALL_OPEN), _partial_tail(text, opened) if self.think else 0)
                out.append(text[:len(text) - keep])
                self.held, text = (text[-keep:] if keep else ""), ""
                continue
            out.append(text[:start] + TOOL_SHOWN + "\n")
            text, self.inside = text[start + len(CALL_OPEN):], True
        said = "".join(out)
        if said:
            self.sink(said)

    def close(self) -> None:
        held, self.held = self.held, ""
        if held and not self.inside:
            self.sink(held)
        self.inside = self.thinking = False


def without_refusals(turns: Sequence[tuple[str, str]]) -> list[tuple[str, str]]:
    """``turns`` less every pair whose reply is a refusal (`system.is_abstention`), in order.

    The chat route's window only (row A14, M1, pre-registered 2026-09-28). The ask route's
    "I don't know." sits in the last six turns and Qwen3, asked "hmm, we will see" or "thanks"
    on the chat route, copies it (a14k K1 turns 27 and 30, windows holding two refusals each) --
    the shape "Noted." had before tell-only turns left the window. Applied **after** `kept_turns`
    has cut the window, so the fix only removes turns and never pulls an older one in: a window
    without a refusal is the prompt it always was. The answering prompt keeps them: there a
    refusal is part of the conversation a follow-up may be about.
    """
    return [(u, a) for u, a in turns if not is_abstention(a)]


def build_messages(question: str, entries: Sequence, history: Sequence = (), *,
                   max_history: int = DEFAULT_HISTORY) -> list[dict]:
    """The chat messages for one question: the rules and the memories, then the recent turns,
    then the question.

    A pure function of its arguments, so the prompt can be read and tested without a model.
    The memories ride in the system message because they must stand *before* the conversation:
    a follow-up ("and where is that?") is only answerable against the list, and a model that
    met the list after the follow-up would answer the follow-up from the follow-up.

    ``history`` is ``(user, assistant)`` pairs, oldest first; `kept_turns` says which of them
    survive.
    """
    return _messages(SYSTEM, question, entries, history, max_history)


def build_chat_messages(text: str, entries: Sequence, history: Sequence = (), *,
                        max_history: int = DEFAULT_HISTORY, model_name: str | None = None,
                        long_answers: bool = False, instruction: str | None = None,
                        plain_when_empty: bool = False, no_system_when_empty: bool = False) -> list[dict]:
    """The chat messages for a turn that is **not** a question about what the user told it: a
    greeting, a request, a task (decision 18 of `docs/plan/endgame.md`, 2026-09-20).

    The same shape as `build_messages` -- the rules and the memories in the system message, then
    the recent turns, then the turn itself -- with `CHAT_SYSTEM` in place of `SYSTEM`. The
    memories ride in front for the same reason: "write two sentences about my cat" is only doable
    against the list, and a model that met the list after the request would write about a cat it
    invented.

    ``plain_when_empty`` is row A38 step 3's arm: when ``entries`` holds nothing to show (what
    `render_memories` would print as `NO_MEMORIES`), the system message is `plain_chat_system`
    and there is no memory block. With an entry to show it changes nothing, byte for byte, and
    off it changes nothing at all.

    ``no_system_when_empty`` is row A38 step 8's (pre-registered 2026-10-04): when ``entries`` holds
    nothing to show there is **no system message at all**, only the kept turns and the turn itself,
    which is the reference arm's prompt (`scripts/bench_product.py`, ``base_chat_text``): any system
    message, the identity line alone included, takes Qwen3-1.7B out of the thinking it does on a bare
    user turn (A38 step 7's diagnosis). It wins over ``plain_when_empty``. With an entry to show it
    changes nothing, byte for byte; `system.Mind` asks it of a task turn only (`system.task_turn`).

    Also a pure function, so the second prompt this repository puts in front of a model is
    readable and testable without one, exactly as the first is.
    """
    if no_system_when_empty and not entries_with_ranks(entries):
        return _messages(None, text, (), history, max_history, memories=False)
    if plain_when_empty and not entries_with_ranks(entries):
        return _messages(plain_chat_system(model_name, instruction=instruction), text, (), history, max_history,
                         memories=False)
    return _messages(chat_system(model_name, long_answers=long_answers, instruction=instruction), text, entries,
                     history, max_history)


def build_tool_centric_messages(text: str, history: Sequence = (), *, max_history: int = DEFAULT_HISTORY,
                                model_name: str | None = None, long_answers: bool = False) -> list[dict]:
    """Row A45's tool-centric arm: `tool_centric_system`, the kept turns, the turn, and no memory block --
    the recalled entries are not shown, so whatever the memory holds reaches the model through a call."""
    return _messages(tool_centric_system(model_name, long_answers=long_answers), text, (), history, max_history,
                     memories=False)


def build_phrase_messages(question: str, span: str) -> list[dict]:
    """The chat messages that turn one span into one sentence (decision 20, 2026-09-20).

    The question and the span, and **nothing else**: no memories, no history, no rules about
    recency or refusal. The model is not being asked what the answer is -- the reader has already
    said -- only to write it as English, and everything it is entitled to say is on the two lines
    in front of it. A pure function, like the other two prompts, so what is asked is a tested
    string.

    Since 2026-09-28 one worked exchange (`PHRASE_EXAMPLE`) stands between the rule and the real
    question, as a user turn and the assistant's reply to it. The real question is still the
    **last** message, so everything that reads ``messages[-1]`` reads what it always did.
    """
    ask, span_x, said_x = PHRASE_EXAMPLE
    return [{"role": "system", "content": PHRASE_SYSTEM},
            {"role": "user", "content": f"Question: {ask}\nAnswer: {span_x}"},
            {"role": "assistant", "content": said_x},
            {"role": "user", "content": f"Question: {str(question).strip()}\nAnswer: {str(span).strip()}"}]


def template_kwargs(tools: Sequence[dict] | None) -> dict:
    """What `apply_chat_template` is given besides the messages, for a turn with tools and for one
    without (row A17).

    One line, and a function, because it is the whole of the plumbing between a `tools.ToolBox`
    and the model: the installed Qwen2.5 template branches on a ``tools`` argument and writes each
    schema into the system message itself (`jepa.mind.tools`, module docstring). Pure, so the
    plumbing is pinned by a test with no tokenizer in it.

    **``enable_thinking`` is always False, since 2026-09-22.** Qwen3 and the families that
    followed it put a reasoning monologue in the chat template and default it **on**; Qwen2.5,
    SmolLM2 and Llama have no such variable and their templates ignore it, so passing it is a
    no-op everywhere it is not wanted and every number produced before this date is unmoved. That
    asymmetry is why it was missed: nothing failed until a thinking model was the reader. On the
    first thirty-turn transcript with the Qwen3 reader, **fifteen of sixteen speaking turns opened
    ``<think>`` and one closed it** — the other fourteen ran into ``bridge_max_new_tokens`` mid-
    word and delivered no reply at all, scoring 15 of 30 against the incumbent's 27 while the
    reader underneath was reconstructing rare names *better* than the incumbent
    (`docs/log/a14g-transcript-qwen3.md`). The monologue also caused the run's 3 s breaches, which
    were first, wrongly, blamed here on wider memory entries.

    The one place it is turned on is `TextBridge._template_kwargs`, inside a chat call with
    ``TextBridge.think`` set (row A38 step 4), where the budget is the chat route's own and the
    block is split off the reply (`split_thinking`). This function stays what it was.
    """
    base = {"enable_thinking": False}
    return {**base, "tools": list(tools)} if tools else base


def generate_kwargs(max_new_tokens: int, max_seconds: float | None = None) -> dict:
    """What ``model.generate`` is given besides the batch and the stop ids: greedy, a token budget,
    and a **wall-clock budget only when one is set** (2026-09-28).

    ``max_time`` is transformers' own stopping criterion: every row of the batch stops once the
    call has run that long, whatever it was in the middle of. It exists here because A14's bound is
    seconds per turn and the token budget is only a proxy for it -- the 3.03 s breach of a14i was a
    64-token reply on a model that decoded slower than the one the budget was set on. None leaves
    the key out entirely, so every run that does not ask for it generates exactly as before. Pure,
    so the plumbing is pinned by a test with no model in it, the way `template_kwargs` is.
    """
    if int(max_new_tokens) < 1:
        raise ValueError(f"max_new_tokens must be at least 1, got {max_new_tokens}")
    out = {"max_new_tokens": int(max_new_tokens), "do_sample": False}
    if max_seconds is not None:
        if not float(max_seconds) > 0.0:
            raise ValueError(f"max_seconds must be above 0 or None, got {max_seconds}")
        out["max_time"] = float(max_seconds)
    return out


# Why a generated row ended (`cut_reason`): its own end of turn, the token budget, or the clock.
CUT_STOP, CUT_TOKENS, CUT_TIME = "stop", "tokens", "time"


def cut_reason(row: Sequence[int], stops, max_new_tokens: int) -> str:
    """Why one generated row ended: ``"stop"`` when it holds an end-of-turn or padding id,
    ``"tokens"`` when it ran to ``max_new_tokens`` without one, and ``"time"`` when it has neither
    -- which on a batched greedy decode can only be ``max_time`` stopping the whole batch early.

    Read off the ids and not off the wall clock, because a row that finished its sentence in the
    same step the clock ran out was not cut by the clock. Pure, for the same reason as
    `generate_kwargs`.
    """
    ids = [int(t) for t in row]
    ended = set(int(s) for s in stops)
    if any(t in ended for t in ids):
        return CUT_STOP
    return CUT_TOKENS if len(ids) >= int(max_new_tokens) else CUT_TIME


# Row A39 v2: the fourth reason, the loop stop (`LoopCheck`). It is not read off the ids as the
# other three are: a stopped row is padded like a finished one, so the check says which rows it
# stopped.
CUT_LOOP = "loop"


class LoopCheck:
    """Row A39 v2's loop stop over one reply, fed an item at a time (`push`): token ids on a loaded
    model, whitespace words on an injected generator (`_until_loop`).

    It fires once the last ``ngram`` items have occurred ``repeats`` times **without overlapping**.
    An occurrence counts only if it starts at least ``ngram`` items after the last one counted. That
    rule keeps a short run from reading as a loop. "0, 0, 0, ..." matches its own tail every two
    tokens, so counted with overlaps it would fire inside a twenty-zero list. A real loop still gets
    there whatever its period: after about ``ngram * repeats`` items of repetition, or after
    ``repeats`` cycles when the period is longer than ``ngram``. A loop whose lines differ only in a
    counter (v1's DNS answer) is caught when ``ngram`` items between two counters agree.

    Items are compared exactly. ``peak`` is the most times any n-gram has occurred so far, so a reply
    that was not stopped can say how close it came. Pure and stdlib-only, so the rule is tested
    without a model.
    """

    def __init__(self, ngram: int = LOOP_NGRAM, repeats: int = LOOP_REPEATS) -> None:
        if int(ngram) < 1 or int(repeats) < 2:
            raise ValueError(f"a loop needs an n-gram of at least 1 item seen at least twice, got {ngram} and "
                             f"{repeats}")
        self.ngram, self.repeats = int(ngram), int(repeats)
        self.n = 0
        self.peak = 0
        self.fired_at: int | None = None
        self._items: list = []
        # n-gram -> (occurrences counted, where the last counted one started)
        self._seen: dict[tuple, tuple[int, int]] = {}

    def push(self, item) -> bool:
        """Take the next item. True once the reply is a loop, and on every call after that."""
        if self.fired_at is not None:
            return True
        self._items.append(item)
        self.n += 1
        start = self.n - self.ngram
        if start < 0:
            return False
        key = tuple(self._items[start:])
        count, last = self._seen.get(key, (0, -self.ngram))
        if start - last >= self.ngram:
            count += 1
            self._seen[key] = (count, start)
            self.peak = max(self.peak, count)
            if count >= self.repeats:
                self.fired_at = self.n
                return True
        return False


def loop_at(items, ngram: int = LOOP_NGRAM, repeats: int = LOOP_REPEATS) -> int | None:
    """How many of ``items`` the loop stop lets through before it fires (`LoopCheck`), or None."""
    check = LoopCheck(ngram, repeats)
    for i, item in enumerate(items, start=1):
        if check.push(item):
            return i
    return None


_WORD = re.compile(r"\S+")


def _until_loop(pieces, check: LoopCheck, sink: Callable[[str], None] | None = None) -> tuple[str, bool]:
    """``(text, looped)``: the text of ``pieces`` up to and including the word on which ``check``
    fired, or all of it. This is the loop stop on an injected generator, whose items are its
    whitespace words.

    Pieces are read one at a time, and none after the stop, as a loaded model stops generating.
    With a ``sink`` each piece is passed on as it arrives and cut at the stop, so the sink gets
    exactly the text returned. A word is pushed only once whitespace or the end of the reply closes
    it, because the next piece may still add to it.
    """
    text, pos, sent = "", 0, 0
    for piece in pieces:
        text += str(piece or "")
        for m in _WORD.finditer(text, pos):
            if m.end() == len(text):
                break
            pos = m.end()
            if check.push(m.group()):
                if sink is not None:
                    sink(text[sent:pos])
                return text[:pos], True
        if sink is not None and len(text) > sent:
            sink(text[sent:])
            sent = len(text)
    for m in _WORD.finditer(text, pos):
        if check.push(m.group()):
            return text[:m.end()], True
    return text, False


def _loop_criteria(width: int, ends: set[int]):
    """``(criterion, list)``: a `LoopCheck` per row as a transformers stopping criterion for one
    ``generate`` call, and the ``StoppingCriteriaList`` to pass. ``criterion.fired`` holds the rows
    it stopped.

    Each call reads only the tokens generated since the last one. A row is read only until it
    ends, on a stop id or on the padding ``generate`` writes after one, so the padding of a
    finished row is never read as a run. The flags stay on the model's device and change only when
    a row fires. Imported here, because this module imports neither torch nor transformers.
    """
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList

    class LoopCriteria(StoppingCriteria):
        def __init__(self) -> None:
            self.checks: list[LoopCheck] = []
            self.ended: list[bool] = []
            self.fired: set[int] = set()
            self.read = 0
            self.flags = None

        def __call__(self, input_ids, scores, **kwargs):
            if self.flags is None:
                rows = int(input_ids.shape[0])
                self.checks, self.ended = [LoopCheck() for _ in range(rows)], [False] * rows
                self.flags = torch.zeros(rows, dtype=torch.bool, device=input_ids.device)
            new = input_ids[:, width + self.read:].tolist()
            self.read = int(input_ids.shape[1]) - width
            for r, ids in enumerate(new):
                for t in ids:
                    if self.ended[r]:
                        break
                    if t in ends:
                        self.ended[r] = True
                    elif self.checks[r].push(t):
                        self.ended[r] = True
                        self.fired.add(r)
                        self.flags[r] = True
            return self.flags

    criterion = LoopCriteria()
    return criterion, StoppingCriteriaList([criterion])


def think_budget_ids(tok) -> tuple[int, int, list[int]]:
    """``(open_id, close_id, early_ids)``: `THINK_OPEN`'s and `THINK_CLOSE`'s token ids in ``tok``, and
    the ids the thinking budget writes, `THINK_EARLY_STOP`'s (row A38 step 6).

    Refused rather than approximated where the budget could not do what it says: a tokenizer that
    writes either tag as several ids (a model that does not think has no such tokens, and "did a block
    open, and has it closed?" is then not a question about one id each), and one whose ids for the
    text do not decode back to it exactly, as the reply decodes them, since the text is fixed verbatim
    by the pre-registration.
    """
    tags = []
    for tag in (THINK_OPEN, THINK_CLOSE):
        ids = [int(t) for t in tok(tag, add_special_tokens=False)["input_ids"]]
        if len(ids) != 1:
            raise ValueError(f"the thinking budget needs {tag!r} as one token id, and this tokenizer writes it as "
                             f"{len(ids)}: it is not a thinking model's")
        tags.append(ids[0])
    early = [int(t) for t in tok(THINK_EARLY_STOP, add_special_tokens=False)["input_ids"]]
    said = tok.decode(early, skip_special_tokens=True)
    if said != THINK_EARLY_STOP or tags[1] not in early:
        raise ValueError(f"this tokenizer's ids for the early-stop text decode to {said!r}, not to the text itself")
    return tags[0], tags[1], early


def _think_budget_processor(width: int, budget: int, open_id: int, close_id: int, early: Sequence[int],
                            ends: set[int], prompt_opened: Sequence[bool] | None = None, repeat_stop=None,
                            repeat_every: int = 16):
    """``(processor, list)``: row A38 step 6's thinking budget as a transformers logits processor for
    one ``generate`` call, and the ``LogitsProcessorList`` to pass. ``processor.forced`` maps each row it
    closed to the step its early-stop text began at.

    ``repeat_stop`` (2026-11-04, the repeat-stop attempt after jepa-r4's loop scan: 313 of MiniCPM5's 509
    budget-forced blocks end in a repetition loop, and the looped ones pass 0.80, so the answer was
    already formed) is a callable over a row's generated ids that says the block has fallen into a
    repetition loop; every ``repeat_every`` steps before the budget each still-open row is read, and a
    row that loops is closed the same way the budget closes one, from that step. ``processor.repeat_stopped``
    maps those rows to their step. None, the default, reads nothing before the budget: the behaviour as
    it was, token for token.

    ``prompt_opened``, one flag a row, says the row's PROMPT already opened a block: a template that
    prefills ``<think>`` when thinking is on (Qwen3.5, MiniCPM5 and Granite 4.2 do; decision 90's
    thinking rows, 2026-10-30), so no open id is ever generated and the budget would otherwise never
    read the row as open. None, the default, is every template that leaves the model to write its
    own tag (Qwen3's), and the behaviour before the flag existed.

    Until ``budget`` tokens have been generated nothing is read and the scores come back as the very
    tensor that came in, so greedy decoding picks what it would have picked with no budget: a block
    that closes in time is decoded token for token as it would have been, and only the call's limit
    differs (`TextBridge._think_budget_setup`). At the budget each row is read once, and it is closed
    when it opened a block (``open_id``), has not closed it (``close_id``) and has not ended (a stop id,
    or the padding ``generate`` writes after one). A reply that never opened a block is left alone, so
    the text is never written into an answer. From then on, one step at a time, every score of a
    closed row but the next of ``early`` is set to -inf, so the row writes `THINK_EARLY_STOP` whole, and
    after it the model answers freely -- in the same call, because a second call would prefill the
    prompt and the thinking again, and a different prefill's rounding can flip a greedy choice the
    first one made. Imported here, because this module imports neither torch nor transformers.
    """
    from transformers import LogitsProcessor, LogitsProcessorList

    early = [int(t) for t in early]

    class ThinkBudget(LogitsProcessor):
        def __init__(self) -> None:
            self.forced: dict[int, int] = {}
            self.repeat_stopped: dict[int, int] = {}
            self.read = False

        def still_open(self, r: int, row: list[int]) -> bool:
            opened = open_id in row or bool(prompt_opened is not None and prompt_opened[r])
            return opened and close_id not in row and not any(t in ends for t in row)

        def __call__(self, input_ids, scores):
            step = int(input_ids.shape[1]) - width
            if step < budget:
                if repeat_stop is not None and step and step % repeat_every == 0:
                    for r, row in enumerate(input_ids[:, width:].tolist()):
                        if r not in self.forced and self.still_open(r, row) and repeat_stop(row):
                            self.forced[r] = self.repeat_stopped[r] = step
                if not self.forced:                      # nothing closed early: the scores as they came in
                    return scores
            elif not self.read:
                self.read = True
                for r, row in enumerate(input_ids[:, width:].tolist()):
                    if r not in self.forced and self.still_open(r, row):
                        self.forced[r] = step
            for r, start in self.forced.items():
                if step - start < len(early):
                    scores[r, :] = float("-inf")
                    scores[r, early[step - start]] = 0.0
            return scores

    processor = ThinkBudget()
    return processor, LogitsProcessorList([processor])


def tool_token_table(tok) -> tuple[list[str], set[int]]:
    """Row A45: every id's decoded text in ``tok`` and the ids that are never text inside a call body (its
    special and added tokens: the template's tags, ``<think>``, ``<tool_call>`` and the like)."""
    n = len(tok)
    texts = tok.batch_decode([[i] for i in range(n)], skip_special_tokens=False, clean_up_tokenization_spaces=False)
    specials = {int(i) for i in (getattr(tok, "all_special_ids", None) or ())}
    specials |= {int(i) for i in (getattr(tok, "added_tokens_decoder", None) or {})}
    return [str(t) for t in texts], specials


def tool_call_ids(tok) -> tuple[int, int]:
    """`CALL_OPEN`'s and `CALL_CLOSE`'s ids, refused unless each is one token: the grammar starts and stops
    on them, and a tokenizer that spells a tag in pieces is not one whose calls it was written for."""
    out = []
    for tag in (CALL_OPEN, CALL_CLOSE):
        ids = [int(t) for t in tok(tag, add_special_tokens=False)["input_ids"]]
        if len(ids) != 1:
            raise ValueError(f"row A45's call grammar needs {tag!r} as one token id, and this tokenizer writes it as "
                             f"{len(ids)}")
        out.append(ids[0])
    return out[0], out[1]


def _tool_call_processor(width: int, *, masker: TokenMasker | None, prefill: Sequence[int], think: bool,
                         open_id: int | None, close_id: int | None, call_open_id: int, call_close_id: int,
                         ends: set[int], texts: Sequence[str]):
    """``(processor, list)``: row A45's call shaping as a transformers logits processor for one ``generate``
    call, and the ``LogitsProcessorList`` it would be alone. ``processor.rows`` says, per row, what it did.

    Two things, and nothing anywhere else:

    * **the prefill** (``prefill``, a fired tool-necessity head): once the answer has begun -- after the
      think block's close with thinking on, at the first token with it off -- the ids of ``prefill``
      (``"\\n\\n"`` and ``<tool_call>`` on the thinking line) are forced one at a time, and the model then
      chooses the tool and its arguments. A row that opened no think block on the thinking line is left
      alone and marked ``skipped``; a forced id the thinking budget has already ruled out is not forced.
    * **the grammar** (``masker``): from the step after the model has written ``<tool_call>`` outside a
      think block until the call is closed, every id the call grammar cannot take next is -inf
      (`tools.TokenMasker`). The think block is never read for a call and never masked, nor is any prose.

    Rows are read only up to their end (a stop id, or the padding after one). Imported here, because this
    module imports neither torch nor transformers."""
    import torch
    from transformers import LogitsProcessor, LogitsProcessorList

    prefill = [int(t) for t in prefill]
    plain = torch.tensor(masker.plain if masker is not None else [], dtype=torch.long)
    plain_len = torch.tensor([len(texts[i]) for i in (masker.plain if masker is not None else [])], dtype=torch.long)

    class ToolCallShaper(LogitsProcessor):
        def __init__(self) -> None:
            self.rows: list[dict] = []
            self.read = 0
            self._dev = None

        def _new_row(self) -> dict:
            return {"think": None if think else False, "answer": not think, "ended": False, "since": [],
                    "prefilled": False, "skipped": False, "grammar": None, "calls": 0, "broken": 0,
                    "constrained_steps": 0}

        def _take(self, row: dict, t: int) -> None:
            if row["ended"]:
                return
            if t in ends:
                row["ended"] = True
                return
            if row["think"] is None:
                if t == open_id:
                    row["think"] = True
                    return
                row["think"], row["answer"] = False, True
                row["skipped"] = bool(prefill)
            elif row["think"]:
                if t == close_id:
                    row["think"], row["answer"] = False, True
                return
            if row["grammar"] is not None:
                text = CALL_CLOSE if t == call_close_id else texts[t] if t < len(texts) else ""
                state = masker.grammar.feed(row["grammar"], text)
                if state is None:
                    row["broken"] += 1
                    row["grammar"] = None
                elif masker.grammar.closed(state):
                    row["calls"] += 1
                    row["grammar"] = None
                else:
                    row["grammar"] = state
                return
            if prefill and not row["prefilled"] and not row["skipped"]:
                row["since"].append(t)
                n = len(row["since"])
                if row["since"] != prefill[:n]:
                    row["skipped"] = True
                elif n == len(prefill):
                    row["prefilled"] = True
            if t == call_open_id and masker is not None:
                row["grammar"] = masker.grammar.start()

        def __call__(self, input_ids, scores):
            if not self.rows:
                self.rows = [self._new_row() for _ in range(int(input_ids.shape[0]))]
            for r, ids in enumerate(input_ids[:, width + self.read:].tolist()):
                for t in ids:
                    self._take(self.rows[r], int(t))
            self.read = int(input_ids.shape[1]) - width
            if self._dev != scores.device:
                self._dev = scores.device
                self._plain, self._plain_len = plain.to(scores.device), plain_len.to(scores.device)
            for r, row in enumerate(self.rows):
                if row["ended"]:
                    continue
                if (prefill and row["answer"] and not row["prefilled"] and not row["skipped"]
                        and row["grammar"] is None):
                    want = prefill[len(row["since"])]
                    if bool(torch.isfinite(scores[r, want])):
                        keep = scores[r, want].clone()
                        scores[r, :] = float("-inf")
                        scores[r, want] = keep
                    continue
                if row["grammar"] is not None:
                    room, ids = masker.allowed(row["grammar"])
                    blocked = torch.ones(scores.shape[1], dtype=torch.bool, device=scores.device)
                    if room is not None and len(self._plain):
                        blocked[self._plain[self._plain_len <= room]] = False
                    if ids:
                        blocked[torch.tensor(ids, dtype=torch.long, device=scores.device)] = False
                    scores[r, blocked] = float("-inf")
                    row["constrained_steps"] += 1
            return scores

    processor = ToolCallShaper()
    return processor, LogitsProcessorList([processor])


# A sentence ends at ".", "!" or "?", possibly inside a closing quote, bracket or markdown
# emphasis ("**Grindlow.**"), and followed by a space or the end of the text -- so "3.5" and
# "Wellamy-9071.5" do not end one.
_SENTENCE_END = re.compile(r"[.!?][\"'”’)\]*_]*(?=\s|$)")
# Abbreviations whose full stop is not a sentence end. A small fixed list of the common English
# ones, not a tokenizer: "Mrs. Widdop" cut after "Mrs." is the failure this guards (2026-09-28
# audit, F3), and a list any longer would be guessing at what the model writes.
_ABBREVIATIONS = frozenset({"mr.", "mrs.", "ms.", "dr.", "st.", "e.g.", "i.e.", "etc."})
_BARE_NUMBER = re.compile(r"\d+")


def _is_list_marker(line: str, word: str, rest: str) -> bool:
    """Whether the bare number ``word`` (its "." already removed), the last word of ``line``, is
    a list marker rather than a number that ends a sentence ("I am 30.").

    A marker opens the line, follows a colon ("names: 1. Grindlow"), or is one step of a count
    on the same line -- the number before it earlier (``line``) or the number after it later
    (``rest``, the line past the "."): "Try 1. Grindlow 2.". A number that does none of these
    ends its sentence."""
    before = line[:len(line) - len(word)].rstrip()
    if not before or before.endswith(":"):
        return True
    n = int(word)
    step = r"(?:^|\s|\*){}\.(?=\s|$)"
    return ((n > 1 and re.search(step.format(n - 1), before) is not None)
            or re.search(step.format(n + 1), rest) is not None)


def _ends_a_sentence(text: str, m: re.Match) -> bool:
    """Whether the match ``m`` of `_SENTENCE_END` is a real sentence end in ``text``."""
    line = text[text.rfind("\n", 0, m.start()) + 1:m.start()]
    newline = text.find("\n", m.end())
    rest = text[m.end():] if newline < 0 else text[m.end():newline]
    word = line.split()[-1] if line.split() else ""
    word = word.lstrip("\"'“‘([*_")
    if text[m.start()] == "." and (word + ".").lower() in _ABBREVIATIONS:
        return False
    return not (_BARE_NUMBER.fullmatch(word) and _is_list_marker(line, word, rest))


def trim_to_sentence(text: str) -> str:
    """``text`` cut back to its last complete sentence (2026-09-28, row A14).

    Applied by `TextBridge.chat_many` only to a reply that was **cut** -- by the token budget or
    the clock -- because a14i's chat replies ran into the 64-token budget mid-word ("1. **Grindlow**
    2.") and a sentence that stops half way is worse than one sentence fewer. A text with no
    complete sentence in it comes back whole, stripped: something said is better than nothing, and
    the truncation is recorded on the answer either way (``BridgeAnswer.trimmed``).
    """
    text = str(text).strip()
    # A list marker ("1." at the start of a line or inline, `_is_list_marker`) and a common
    # abbreviation ("Mrs.") are not the end of a sentence, or a reply cut inside a numbered list
    # would "end" on its last marker and "Mrs. Widdop" on "Mrs.".
    ends = [m.end() for m in _SENTENCE_END.finditer(text) if _ends_a_sentence(text, m)]
    if not ends or ends[-1] >= len(text):
        return text
    return text[:ends[-1]].strip()


def call_messages(said: str, calls: Sequence, results: Sequence[str]) -> list[dict]:
    """The assistant turn that made these calls, and one message per result, as the template reads
    them (`jepa.mind.tools`, module docstring).

    ``calls`` are `tools.ParsedCall`s -- what the model itself asked for -- and ``results`` are in
    the same order. The assistant message keeps whatever prose came with the calls and drops the
    ``<tool_call>`` blocks themselves, because the template writes those back from ``tool_calls``
    and a message holding both would show the model its own call twice.
    """
    if len(calls) != len(results):
        raise ValueError(f"{len(calls)} calls and {len(results)} results")
    made = [{"type": "function", "function": {"name": c.name, "arguments": dict(c.arguments)}} for c in calls]
    out = [{"role": "assistant", "content": strip_tool_calls(said), "tool_calls": made}]
    out += [{"role": "tool", "content": str(result)} for result in results]
    return out


def call_messages_a45(prose: str, calls: Sequence, results: Sequence[str], *,
                      reasoning: str | None = None) -> list[dict]:
    """Row A45's `call_messages`: the assistant turn that made these calls -- its prose with the calls
    already taken out, and on the thinking line its reasoning as ``reasoning_content``, which Qwen3's
    template writes back inside the turn's own tool loop so the next generation continues from what the
    model thought -- and one message per result."""
    if len(calls) != len(results):
        raise ValueError(f"{len(calls)} calls and {len(results)} results")
    made = [{"type": "function", "function": {"name": c.name, "arguments": dict(c.arguments)}} for c in calls]
    turn = {"role": "assistant", "content": str(prose).strip(), "tool_calls": made}
    if reasoning:
        turn["reasoning_content"] = str(reasoning).strip()
    return [turn] + [{"role": "tool", "content": str(result)} for result in results]


def _messages(system: str | None, text: str, entries: Sequence, history: Sequence,
              max_history: int, *, memories: bool = True) -> list[dict]:
    """The assembly both prompts share: rules and memories, the kept turns, then what was said.

    One implementation, because the two prompts differ by their *rules* and by nothing else, and
    a second copy of "where the memories go" is how the two would drift into being two
    experiments. ``memories`` False leaves the memory block out (row A38 step 3's plain chat
    prompt, `build_chat_messages`); the turns and the text are assembled as for every prompt.
    ``system`` None leaves the system message out altogether (row A38 step 8's task turn).
    """
    if system is None:
        messages: list[dict] = []
    else:
        messages = [{"role": "system", "content": f"{system}\n\n{render_memories(entries)}" if memories else system}]
    for user, assistant in kept_turns(history, max_history):
        messages.append({"role": "user", "content": user})
        messages.append({"role": "assistant", "content": assistant})
    messages.append({"role": "user", "content": str(text).strip()})
    return messages


def phrasing_did_something(text: str, span: str, question: str) -> bool:
    """Whether a phrasing is a *sentence* rather than the span handed back, or the question echoed.

    `TextBridge.phrase_many`'s containment check asks whether the phrasing still holds the span,
    which catches a rewrite that lost it. It cannot catch the two ways the step does **nothing**,
    because both of them contain the span trivially:

    * the model returns the span itself — ``"Nantwold"`` for ``"Nantwold"``;
    * the model returns the question with the span stuck on the end —
      ``"What is my sister called? Ferrabytol"``.

    Both passed, and `n_phrase_kept` counted them as successes. That is a control that cannot
    fail, which `docs/plan/failure-points.md` calls shape 1 and this project's most common defect.
    Found 2026-09-22 on the Qwen3 reader, where **three of four** phrasings were the span verbatim
    and the fourth was the question echoed back, while the metrics read ``4 phrased, 4 kept, 0
    dropped`` and looked like an improvement on the incumbent's 4 / 3 / 1.

    Why this model and not the previous one: `PHRASE_RULE` said, until 2026-09-28, "Use the answer
    exactly as it is written, word for word, and add nothing that is not in it", and Qwen3-1.7B
    with thinking off obeyed the second clause literally. Qwen2.5 did not. The rule now allows the
    question's words and shows one example; this check stays exactly as it was. So the prompt was always able to produce
    this and only one model ever took it up — which is the argument for checking the output rather
    than trusting the instruction.

    Both tests are on `normalize_answer`'s forms, so punctuation and case cannot smuggle an
    identity phrasing past as a different string. The echo test is also blind to the pronoun turn
    (`_turn_pronouns`): the rule invites "turning my into your", so "What is your sister called?
    Ferrabytol" is the question echoed as surely as the verbatim echo is (2026-09-28 audit, F1),
    while "Your sister is called Ferrabytol." does not hold the question and is kept.
    """
    said, only = normalize_answer(text), normalize_answer(span)
    if not said or said == only:
        return False
    asked = _turn_pronouns(normalize_answer(question))
    return not (asked and f" {asked} " in f" {_turn_pronouns(said)} ")


# The pronoun turn a reply makes when it answers a person (my/your, me/you, mine/yours, I/you),
# folded to one form per pair so that a question and its echo compare equal whichever way the turn
# went. Lower-case and punctuation-free, because it runs on `normalize_answer`'s output.
_PRONOUN_FOLD = {"my": "your", "your": "your", "mine": "yours", "yours": "yours",
                 "i": "you", "me": "you", "you": "you"}


def _turn_pronouns(normalized: str) -> str:
    """``normalized`` with each first- and second-person pronoun folded (`_PRONOUN_FOLD`)."""
    return " ".join(_PRONOUN_FOLD.get(w, w) for w in normalized.split())


class TextBridge:
    """An instruct model that answers from the words the reader made out of recalled vectors.

    Built either by `TextBridge.load` (a real causal LM and its chat template) or with an
    injected ``generate_fn`` -- a callable from one message list to the answer text -- which is
    how the prompt, the abstention rule and `Mind`'s use of all this are tested without
    downloading anything. ``generate_batch_fn`` is the same thing over a list of message lists,
    for a caller that can batch.

    Decoding is greedy and stops at the end of the turn, because A14 compares two answerers on
    one memory and a sampled answer would put the difference between them inside the noise of
    one of them.

    ``grounding`` is the floor a non-refusal's `grounding_score` must reach to be said; below it
    the answer becomes the refusal and ``BridgeAnswer.replaced`` is True. 0.0 turns the check
    off, which is the arm that measures what it is worth.
    """

    def __init__(self, *, model_id: str = DEFAULT_MODEL,
                 generate_fn: Callable[[list[dict]], str] | None = None,
                 generate_batch_fn: Callable[[list[list[dict]]], Sequence[str]] | None = None,
                 max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS, max_history: int = DEFAULT_HISTORY,
                 batch_size: int = DEFAULT_BATCH, device: str = "cpu", dtype: str | None = None,
                 count_tokens: Callable[[str], int] | None = None,
                 grounding: float = DEFAULT_GROUNDING, max_seconds: float | None = None,
                 drop_refusals: bool = False) -> None:
        if generate_fn is None and generate_batch_fn is None:
            raise ValueError("a TextBridge needs a generate_fn, a generate_batch_fn or TextBridge.load: "
                             "a bridge that cannot generate would abstain on every question and read as a model "
                             "that knows nothing")
        if max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be at least 1, got {max_new_tokens}")
        if max_history < 0:
            raise ValueError(f"max_history must be 0 or more, got {max_history}")
        if batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, got {batch_size}")
        self.model_id = str(model_id)
        self.generate_fn = generate_fn
        self.generate_batch_fn = generate_batch_fn
        self.max_new_tokens = int(max_new_tokens)
        self.max_history = int(max_history)
        self.batch_size = int(batch_size)
        self.device = str(device)
        self.dtype = dtype
        self.count_tokens = count_tokens
        self.grounding = grounding  # through the setter, which is where the range is checked
        # The wall-clock budget of one generation call (`generate_kwargs`), None for none. Like
        # ``grounding`` it is `scripts/chat.py`'s to set after `Mind.load` has built the bridge.
        self.max_seconds = max_seconds
        # Whether `chat_many` drops refusal pairs from its window (`without_refusals`, row A14 M1,
        # 2026-09-28). On by default; off is the arm `scripts/probe_chat_window.py` measures the
        # fix against, and every chat number measured before that date.
        self.drop_refusals = bool(drop_refusals)
        # Row A39, both None (off) unless `scripts/chat.py` sets them after the load: the chat
        # route's own token budget (None is ``max_new_tokens``, the route-blind cap every run
        # before the row used) and its history budget in tokens (None is the turn count alone).
        self.chat_max_new_tokens = None
        self.history_tokens = None
        # Row A39 v2's loop stop (`LoopCheck`), False (off) unless `scripts/chat.py` sets it. It is
        # the chat route's alone: ``_loop_now`` is True only inside a `chat_many` call with it on.
        # ``n_hit_loop`` counts the generations it stopped.
        self.loop_stop = False
        self._loop_now = False
        self.n_hit_loop = 0
        # Row A38 step 3: a chat turn that recalled nothing is asked with the identity line alone
        # (`plain_chat_system`). False (off) unless `scripts/chat.py --plain-when-empty` sets it;
        # ``n_plain`` counts the chat prompts built that way, so a run can show the arm did anything.
        self.plain_when_empty = False
        self.n_plain = 0
        # Row A38 step 8: chat prompts built with no system message at all (`chat_many`'s ``no_system_when_empty``,
        # which `system.Mind` asks of a task turn that recalls nothing), counted so a run can show the arm did anything.
        self.n_no_system = 0
        # Row A38 step 4: Qwen3's thinking on the chat route, False (off) unless `scripts/chat.py
        # --think` sets it. Like the loop stop it is the chat route's alone: ``_think_now`` is True
        # only inside a `chat_many` call with it on. It runs **without** the loop stop (step 3's
        # amendment: a reasoning trace repeats itself legitimately, and the stop cut 5 of step 2's 7
        # unclosed blocks), so a chat call with both set is refused. ``n_think`` counts the replies
        # generated thinking, ``n_think_open`` those whose block the budget cut (no answer), and
        # ``thoughts`` keeps each one's reasoning, in order, for the caller's records.
        self.think = False
        self._think_now = False
        self.n_think = 0
        self.n_think_open = 0
        self.thoughts: list[str] = []
        # Row A38 step 6: Qwen3's own thinking budget in new tokens, None (off) unless `scripts/chat.py
        # --think-budget` sets it. It needs ``think`` and acts where thinking does, through
        # ``_think_budget_now`` inside a thinking `chat_many` call; ``n_think_forced`` counts the blocks it
        # closed, and ``_last_forced`` says per row of the last `_generate` call whether it closed one.
        self.think_budget = None
        self._think_budget_now: int | None = None
        self.n_think_forced = 0
        self._last_forced: list[bool | None] = []
        # Row A45: the call shaping of one generation inside the A45 tool loop (`_tool_call_setup`: the
        # grammar, the prefill), None everywhere else; what the shaping did per row of the last `_generate`
        # call (None per row without it); and the tokenizer's texts, read once on first use.
        self._tool_now: dict | None = None
        self._last_tool_info: list[dict | None] = []
        self._tool_tokens: tuple | None = None
        self._shaped: list | None = None
        # New tokens generated over every call, as counted (0 where nothing can count): read
        # before and after a turn, the difference is that turn's reply length (row A39's M1 check
        # needs the ceiling's replies to be longer than the mutant's cap).
        self.n_new_tokens = 0
        # Generated rows the clock cut, the token budget cut, and chat replies trimmed back to a
        # whole sentence for it (2026-09-28): the price of both budgets, counted.
        self.n_hit_time = 0
        self.n_hit_tokens = 0
        self.n_trimmed = 0
        # Row A34: acknowledgements asked for, how many fell back to the fixed string, and how
        # many of those because the call itself failed.
        self.n_acked = 0
        self.n_ack_fallback = 0
        self.n_ack_failed = 0
        # Why each row of the last `_generate` call ended, in the order asked (`cut_reason`).
        self._last_cuts: list[str | None] = []
        self.n_calls = 0
        self.n_answers = 0
        self.n_replaced = 0
        # Spans written as sentences, and the ones thrown away for losing the span
        # (``phrase_many``). Counted because the check's price is the phrasings it refuses, and a
        # price nobody can count is a price nobody pays attention to -- the rule ``n_replaced``
        # is here for.
        self.n_phrased = 0
        self.n_phrase_dropped = 0
        # Prompts generated for a caller that owns its own prompt and its own check
        # (``rewrite_many``, row A19's correction pass). Counted for the reason the two above
        # are: a pass that costs a forward call per answer has to be visible in the artefact.
        self.n_rewritten = 0
        # True when this bridge *is* the reader (``from_reader``): one set of weights for all
        # three routes, the adapters switched off for this one.
        self.is_reader_lm = False
        # Set by ``load``; None means the generation comes from an injected callable.
        self._model = None
        self._tokenizer = None
        self._stops: list[int] = []
        # What a generation call runs inside. ``from_reader`` makes it the reader's
        # ``adapters_off``; everywhere else there is nothing to switch.
        self._context = contextlib.nullcontext

    @property
    def grounding(self) -> float:
        """The floor a non-refusal's grounding score must reach; 0.0 turns the check off."""
        return self._grounding

    @grounding.setter
    def grounding(self, value: float) -> None:
        # A property and not a plain attribute because `scripts/chat.py` sets it after
        # `Mind.load` has built the bridge, and a floor of 5.0 (silently refusing everything) or
        # of -1.0 (silently refusing nothing) must not be reachable by assignment either.
        value = float(value)
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"grounding must be between 0.0 and 1.0, got {value}")
        self._grounding = value

    @property
    def max_seconds(self) -> float | None:
        """The wall-clock budget of one generation call, or None for none (`generate_kwargs`)."""
        return self._max_seconds

    @max_seconds.setter
    def max_seconds(self, value: float | None) -> None:
        # Validated where it is assigned, for the reason ``grounding`` is: chat.py sets it after
        # the load, and a budget of 0 would silently cut every reply to nothing.
        if value is not None and not float(value) > 0.0:
            raise ValueError(f"max_seconds must be above 0 or None, got {value}")
        self._max_seconds = None if value is None else float(value)

    @property
    def chat_max_new_tokens(self) -> int | None:
        """The chat route's token budget (row A39), or None for ``max_new_tokens``."""
        return self._chat_max_new_tokens

    @chat_max_new_tokens.setter
    def chat_max_new_tokens(self, value: int | None) -> None:
        if value is not None and int(value) < 1:
            raise ValueError(f"chat_max_new_tokens must be at least 1 or None, got {value}")
        self._chat_max_new_tokens = None if value is None else int(value)

    @property
    def think_budget(self) -> int | None:
        """Row A38 step 6's thinking budget in new tokens (`_think_budget_processor`), or None for none."""
        return self._think_budget

    @think_budget.setter
    def think_budget(self, value: int | None) -> None:
        # Validated where it is assigned, as ``chat_max_new_tokens`` is: a budget of 0 would close
        # every block before its first token.
        if value is not None and int(value) < 1:
            raise ValueError(f"think_budget must be at least 1 or None, got {value}")
        self._think_budget = None if value is None else int(value)

    @property
    def history_tokens(self) -> int | None:
        """The chat route's history budget in tokens (row A39, `kept_turns`), or None for none."""
        return self._history_tokens

    @history_tokens.setter
    def history_tokens(self, value: int | None) -> None:
        if value is not None and int(value) < 0:
            raise ValueError(f"history_tokens must be 0 or more, or None, got {value}")
        self._history_tokens = None if value is None else int(value)

    def count_history(self, text: str) -> int:
        """Tokens in ``text`` as the history budget counts them: the loaded tokenizer, else the
        injected ``count_tokens``. A budget with neither is refused rather than read as zero,
        because a zero count would keep every turn and look like a budget that holds."""
        if self._tokenizer is not None:
            return len(self._tokenizer(str(text), add_special_tokens=False)["input_ids"])
        if self.count_tokens is not None:
            return int(self.count_tokens(str(text)))
        raise ValueError("history_tokens needs a tokenizer or a count_tokens to count with")

    # ----- construction ------------------------------------------------------------------------

    @classmethod
    def load(cls, model_id: str = DEFAULT_MODEL, device: str = "cpu", dtype: str | None = None, *,
             max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS, max_history: int = DEFAULT_HISTORY,
             batch_size: int = DEFAULT_BATCH, grounding: float = DEFAULT_GROUNDING) -> "TextBridge":
        """The real thing: a causal LM, its tokenizer and its chat template.

        fp16 on a GPU and float32 on a CPU, which is the dtype rule the encoder and the reader
        already follow (`jepa.mind.encoder.from_pretrained`, reused here so the transformers 4/5
        spelling of the argument has one implementation). ``dtype`` overrides it by name.
        """
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from .encoder import from_pretrained

        dev = torch.device(device)
        want = (torch.float16 if dev.type == "cuda" else torch.float32) if dtype is None else getattr(torch, str(dtype))
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        # Decoder-only generation over a batch needs the padding on the left, or the shortest
        # prompt in the batch is continued from its padding.
        tokenizer.padding_side = "left"
        model = from_pretrained(AutoModelForCausalLM, model_id, want).to(dev).eval()
        bridge = cls(model_id=model_id, generate_fn=lambda messages: "", max_new_tokens=max_new_tokens,
                     max_history=max_history, batch_size=batch_size, device=str(dev), dtype=str(want).split(".")[-1],
                     grounding=grounding)
        bridge.generate_fn = None
        bridge._model, bridge._tokenizer = model, tokenizer
        bridge._stops = stop_ids(tokenizer)
        return bridge

    @classmethod
    def from_reader(cls, reader, *, max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
                    max_history: int = DEFAULT_HISTORY, batch_size: int = DEFAULT_BATCH,
                    grounding: float = DEFAULT_GROUNDING) -> "TextBridge":
        """The reader's **own** language model as the bridge, with its adapters off
        (``--bridge-lm self``, decision 20 of `docs/plan/endgame.md`, 2026-09-20).

        ``reader` is a `reader.MindReader` or the `reader.ReaderModel` under it. No model is
        loaded and no weight is copied: generation runs inside
        `reader.ReaderModel.adapters_off`, under which every LoRA delta contributes nothing and
        no memory is assembled, so the model answering a chat turn is the instruct model the
        reader was built on -- the one `load` would otherwise have fetched a second copy of, and
        the second copy is what does not fit a 6 GB card beside a 1.5B reader.

        Everything downstream is the same code as a loaded bridge: the same chat template, the
        same left padding, the same greedy decoding, the same stop ids, the same grounding check.
        ``model_id`` is ``self:<lm>``, so ``Mind.stats`` and every artefact under it say which of
        the two arrangements produced an answer.

        Two properties of the *reader's* tokenizer are set here, and neither touches the reader:
        a pad token where it has none and left padding, which decoder-only batched generation
        needs. The reader pads embeddings itself (`reader.ReaderModel.assemble`) and never asks
        the tokenizer to pad, so this is a setting only this path reads.
        """
        model = getattr(reader, "model", reader)
        lm, tokenizer = getattr(model, "lm", None), getattr(model, "tok", None)
        if lm is None or tokenizer is None or not hasattr(model, "adapters_off"):
            raise TypeError(f"from_reader takes a MindReader or a ReaderModel, got {type(reader).__name__}")
        if getattr(model, "lora_merged", False):
            raise ValueError(
                "this reader's read adapter has been merged into its base weights, so the base is no longer the "
                "published instruct model and switching the adapters off would not give one back. A gist reader is "
                "never merged (reader.merge_lora refuses it); load with merge=False, or name a model for the bridge.")
        if not getattr(tokenizer, "chat_template", None):
            raise ValueError(f"{getattr(model.cfg, 'lm', 'this reader')}'s tokenizer has no chat template, so it "
                             "cannot be asked as an assistant. --bridge-lm self needs an instruct model.")
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"
        dtype = None
        for p in lm.parameters():
            dtype = str(p.dtype).split(".")[-1]
            break
        bridge = cls(model_id=f"{SELF_LM}:{model.cfg.lm}", generate_fn=lambda messages: "",
                     max_new_tokens=max_new_tokens, max_history=max_history, batch_size=batch_size,
                     device=str(getattr(model, "device", "cpu")), dtype=dtype, grounding=grounding)
        bridge.generate_fn = None
        bridge._model, bridge._tokenizer = lm, tokenizer
        bridge._stops = stop_ids(tokenizer)
        bridge._context = model.adapters_off
        bridge.is_reader_lm = True
        return bridge

    @property
    def info(self) -> dict:
        """What produced an answer, for `Mind.stats` and every artefact under it."""
        return {"model_id": self.model_id, "device": self.device, "dtype": self.dtype,
                "max_new_tokens": self.max_new_tokens, "max_history": self.max_history,
                "batch_size": self.batch_size, "loaded": self._model is not None,
                # Whether this is a second model or the reader's own with the adapters off
                # (decision 20): two arrangements that answer the same way and cost very
                # differently, and an artefact has to say which one it was.
                "reader_lm": self.is_reader_lm,
                "grounding": self.grounding, "n_calls": self.n_calls, "n_answers": self.n_answers,
                "n_replaced": self.n_replaced, "n_phrased": self.n_phrased,
                "n_phrase_dropped": self.n_phrase_dropped, "n_rewritten": self.n_rewritten,
                "drop_refusals": self.drop_refusals,
                "max_seconds": self.max_seconds, "n_hit_time": self.n_hit_time,
                "n_hit_tokens": self.n_hit_tokens, "n_trimmed": self.n_trimmed,
                # Row A39, only when set, so an artefact of a run without it is what it was.
                **({"chat_max_new_tokens": self.chat_max_new_tokens}
                   if self.chat_max_new_tokens is not None else {}),
                **({"history_tokens": self.history_tokens} if self.history_tokens is not None else {}),
                # Row A39 v2, by the same rule.
                **({"loop_stop": True, "n_hit_loop": self.n_hit_loop} if self.loop_stop else {}),
                # Row A38 step 3, by the same rule.
                **({"plain_when_empty": True, "n_plain": self.n_plain} if self.plain_when_empty else {}),
                # Row A38 step 4, by the same rule.
                **({"think": True, "n_think": self.n_think, "n_think_open": self.n_think_open}
                   if self.think else {}),
                # Row A38 step 6, by the same rule.
                **({"think_budget": self.think_budget, "n_think_forced": self.n_think_forced}
                   if self.think_budget is not None else {})}

    # ----- answering ---------------------------------------------------------------------------

    def answer(self, question: str, entries: Sequence, history: Sequence = ()) -> BridgeAnswer:
        """Answer one question from ``entries``, oldest first, with ``history`` as context.

        ``entries`` are ``(text, age_rank)`` pairs or bare strings (the ceiling arm's gold told
        lines). Nothing here knows whether the strings came out of the reader or off the page:
        that difference is the floor and the ceiling of row A14 and it lives in the caller.
        """
        return self.answer_many([question], [entries], [history])[0]

    def answer_many(self, questions: Sequence[str], entries: Sequence[Sequence],
                    histories: Sequence[Sequence] | None = None) -> list[BridgeAnswer]:
        """`answer` over a batch, in as few generation calls as ``batch_size`` allows.

        The batch is the whole point on a GPU: A14 asks a suite of several hundred questions and
        one call per question would spend the run in kernel launches rather than in the model.
        """
        questions = [str(q) for q in questions]
        if not questions:
            return []
        if len(entries) != len(questions):
            raise ValueError(f"{len(questions)} questions and {len(entries)} memory lists")
        if histories is not None and len(histories) != len(questions):
            raise ValueError(f"{len(questions)} questions and {len(histories)} histories")
        # What each answer will be checked against is what its prompt was built from, and both
        # are derived here from the same arguments: the entries' own words (not the numbered
        # block) and the turns that survive the history window.
        shown = [entry_texts(e) for e in entries]
        turns = [kept_turns(() if histories is None else (histories[i] or ()), self.max_history)
                 for i in range(len(questions))]
        messages = [build_messages(q, entries[i], turns[i], max_history=self.max_history)
                    for i, q in enumerate(questions)]
        t0 = time.perf_counter()
        texts, prompt_tokens, new_tokens = self._generate(messages)
        seconds = (time.perf_counter() - t0) / len(messages)
        self.n_answers += len(messages)
        return [self._judge(texts[i], shown[i], questions[i], turns[i],
                            prompt_tokens[i], new_tokens[i], seconds)
                for i in range(len(questions))]

    def chat(self, text: str, entries: Sequence, history: Sequence = (), *, toolbox=None,
             stream: Callable[[str], None] | None = None) -> BridgeAnswer:
        """`chat_many` for one turn."""
        return self.chat_many([text], [entries], [history], toolbox=toolbox, stream=stream)[0]

    def chat_many(self, texts: Sequence[str], entries: Sequence[Sequence],
                  histories: Sequence[Sequence] | None = None, *, toolbox=None,
                  stream: Callable[[str], None] | None = None,
                  plain_when_empty: bool = False, no_system_when_empty: bool = False) -> list[BridgeAnswer]:
        """Reply to turns that are neither facts nor memory questions, as a plain assistant.

        Decision 18 (`docs/plan/endgame.md`, 2026-09-20), from the user's first session: "hello"
        was routed as a fact and refused by the write gate, "can you help me?" as a memory
        question and refused by the reader in 0.34 s. Both are this: the same recall, the same
        reconstructions, `build_chat_messages` instead of `build_messages`, **and neither of the
        two rules that make an answer a memory claim** --

        * nothing is replaced. The grounding check exists because a model asked about a life it
          was shown nothing about will invent one; a model asked to name three grey cats is
          supposed to invent three, and a check that refused it would refuse the route's whole
          point. ``grounding_score``, ``grounded`` and ``replaced`` stay None/None/False, which
          is what they already mean everywhere the check did not run.
        * nothing is gated. The reader's refusal decides whether a *question about the memory*
          is answered (`system.Mind`, ``bridge_gate``); it has no opinion about a greeting.

        What is computed instead is the label: ``memory_score`` is the fraction of the reply's
        content words that came out of the entries alone, ``from_memory`` is that against
        ``grounding`` -- or `DEFAULT_GROUNDING` when the check is switched off, because the label
        is not the check and must not disappear with it. Both are None when the turn had no
        entries in front of it: there was no memory to use, and False would read as "it had one
        and ignored it".

        ``toolbox`` is row A17 (decision 25): a `tools.ToolBox`, whose six schemas go to the chat
        template and whose calls are run by ``_chat_with_tools``, one turn at a time. Without one
        this is exactly what it was -- one batched generation, no ``tools`` argument, and
        ``tool_calls`` None on every answer -- which is the row's floor arm and every chat number
        measured before today.

        A reply the token budget or the clock cut (``BridgeAnswer.cut``) is cut back to its last
        whole sentence (`trim_to_sentence`, 2026-09-28) and marked ``trimmed``; ``raw_text`` keeps
        what the model said. A reply that ended by itself is never touched.

        With ``drop_refusals`` the window loses every pair whose reply is a refusal before the
        prompt is built (`without_refusals`, row A14 M1). Off by default: the a14l probe did not
        take it (one filler refusal of 100 remained, and the shortened window made Qwen3 recite
        recalled values to "hmm" and leak its reasoning; `docs/log/a14l-probe.md`).

        Row A39, each part off unless set: ``chat_max_new_tokens`` is this route's own budget,
        ``history_tokens`` cuts the window to whole turns that fit in that many tokens
        (`kept_turns`), and ``stream`` is a sink that is handed the reply in pieces as it is
        decoded. A streamed turn is one turn (a batch of one), runs with **no clock** -- its bound
        is the first byte and not the whole turn -- and is never trimmed, because it has already
        been shown: a cut one ends with `CUT_MARK`, which is sent to the sink too, so what the sink
        received is exactly ``text``. With a toolbox the loop's final reply is sent whole.

        Row A39 v2's ``loop_stop`` (off unless set) stops this route's generations once they repeat
        themselves (`LoopCheck`). A stopped reply has ``cut`` `CUT_LOOP` and is treated like any cut
        one: marked when streamed, trimmed when buffered.

        Row A38 step 3's ``plain_when_empty`` (off unless set): a turn with no entry to show is
        asked with `plain_chat_system` and no memory block (`build_chat_messages`), counted in
        ``n_plain``; a turn with entries gets the full prompt, byte for byte. The keyword
        ``plain_when_empty`` (row A43 v2, False by default) asks the same of this one call whatever
        the setting, so a told turn's continuation can be asked plainly while every other chat turn
        keeps the bridge's own prompt; False leaves the call exactly as it was.

        Row A38 step 8's ``no_system_when_empty`` (False by default): a turn of this call with no entry
        to show is asked with no system message at all (`build_chat_messages`), counted in
        ``n_no_system``; it wins over the plain prompt, and a turn with entries gets the full prompt,
        byte for byte. `system.Mind` asks it of a task turn only. Refused with a toolbox, whose schemas
        the template writes into a system message: the two were never measured together. False
        leaves the call exactly as it was.

        Row A38 step 4's ``think`` (off unless set): the template is rendered with Qwen3's thinking
        on, for this route's generations only, and the reply is split (`split_thinking`). ``text``
        is the answer alone -- so the history and the self store never hold the reasoning -- and
        ``thinking`` the reasoning; a streamed turn shows both, the reasoning between the marks of
        `THINK_SHOWN`, so the sink received the marked reasoning and then exactly ``text``. A reply
        whose block never closed (the budget cut it, or the model stopped mid-thought) has no
        answer and is a cut: ``text`` is `CUT_MARK` streamed and empty buffered. Not with the loop
        stop (refused) and not with a toolbox (refused: a tool loop's replies were never measured
        thinking).

        Row A38 step 6's ``think_budget`` (off unless set, and refused without ``think``): a think
        block still open after that many new tokens is closed with `THINK_EARLY_STOP`, written by the
        model in the same generation (`_think_budget_processor`), and the answer after it keeps this
        route's whole budget, so a generation may run to the thinking budget, the text and the chat
        budget together. A forced block is closed, so its answer is read as any answer is; only an
        answer that then runs out is a cut. ``think_forced`` says which replies it closed, and
        ``n_think_forced`` counts them. A reply that opened no block is never touched. One whose block
        closes in time is decoded token for token as without the budget, but under the wider limit:
        where the chat budget alone would have cut it, it runs on.
        """
        texts = [str(t) for t in texts]
        if not texts:
            return []
        if len(entries) != len(texts):
            raise ValueError(f"{len(texts)} turns and {len(entries)} memory lists")
        if histories is not None and len(histories) != len(texts):
            raise ValueError(f"{len(texts)} turns and {len(histories)} histories")
        if stream is not None and len(texts) != 1:
            raise ValueError(f"a streamed reply is one turn, got {len(texts)}")
        think = bool(self.think)
        if think and self.loop_stop:
            raise ValueError("thinking runs without the loop stop (row A38 step 3's amendment: a reasoning trace "
                             "repeats itself legitimately); set one of TextBridge.think and TextBridge.loop_stop")
        # Row A45: a box with a `tools.ToolProtocol` runs in its own loop, which thinks; an A17 box does not.
        protocol = getattr(toolbox, "protocol", None) if toolbox is not None else None
        if think and toolbox is not None and protocol is None:
            raise ValueError("thinking with a toolbox was never measured (row A38 step 4 is the chat route without "
                             "tools); attach no tools, or leave TextBridge.think off, or give the box row A45's "
                             "tools.ToolProtocol")
        think_budget = self.think_budget
        if think_budget is not None and not think:
            raise ValueError("a thinking budget closes a think block, and with TextBridge.think off nothing opens one "
                             "(row A38 step 6); set TextBridge.think, or leave TextBridge.think_budget None")
        if no_system_when_empty and toolbox is not None:
            raise ValueError("a turn with tools carries their schemas in a system message, and row A38 step 8 asks a "
                             "task turn with none: the two were never measured together")
        shown = [entry_texts(e) for e in entries]
        budget = {} if self.history_tokens is None else {"max_tokens": self.history_tokens,
                                                          "count": self.count_history}
        turns = [kept_turns(() if histories is None else (histories[i] or ()), self.max_history, **budget)
                 for i in range(len(texts))]
        if self.drop_refusals:
            # The ask route's refusals out of the chat window (`without_refusals`, row A14 M1).
            turns = [without_refusals(t) for t in turns]
        # Row A39's amendment: a chat budget of its own lifts the three-sentence rule. The stream does
        # not, so streaming never changes what is said, only when it is shown.
        long_answers = self.chat_max_new_tokens is not None
        # Row A40 v2-requests: a toolbox may carry a sentence of its own for the system message (the
        # ask box's "when to call ask_user"). Row A17's carries none, so its prompt is what it was.
        instruction = getattr(toolbox, "instruction", None)
        # Row A38 step 8: which turns are asked with no system message at all, by the same reading of ``shown``.
        bare = [bool(no_system_when_empty) and not shown[i] for i in range(len(texts))]
        # Row A38 step 3: which turns are asked plainly. ``shown`` empty is exactly the turn
        # `render_memories` would print as "Memories: none.", so the two can never disagree.
        # Row A43 v2: the keyword asks it of this call alone. A turn asked with no system message is not.
        plain = [(bool(self.plain_when_empty) or bool(plain_when_empty)) and not shown[i] and not bare[i]
                 for i in range(len(texts))]
        if protocol is not None and protocol.prompt == PROMPT_TOOL_CENTRIC:
            # Row A45's tool-centric arm: no memory framing and no entries shown, so nothing is labelled as
            # coming from them either.
            plain = [False] * len(texts)
            shown = [[] for _ in texts]
            messages = [build_tool_centric_messages(t, turns[i], max_history=self.max_history,
                                                    model_name=self.model_id.removeprefix(f"{SELF_LM}:"),
                                                    long_answers=long_answers)
                        for i, t in enumerate(texts)]
        else:
            messages = [build_chat_messages(t, entries[i], turns[i], max_history=self.max_history,
                                            model_name=self.model_id.removeprefix(f"{SELF_LM}:"),
                                            long_answers=long_answers, instruction=instruction,
                                            plain_when_empty=plain[i], no_system_when_empty=bare[i])
                        for i, t in enumerate(texts)]
        self.n_plain += sum(plain)
        self.n_no_system += sum(bare)
        t0 = time.perf_counter()
        # Row A39: the route's budget, and no clock on a streamed turn, for this call only; row A39
        # v2's loop stop the same way.
        tokens, clock, loop, thinking = self.max_new_tokens, self._max_seconds, self._loop_now, self._think_now
        budgeted = self._think_budget_now
        if self.chat_max_new_tokens is not None:
            self.max_new_tokens = self.chat_max_new_tokens
        if stream is not None:
            self._max_seconds = None
        self._loop_now = bool(self.loop_stop)
        # Row A38 step 4, the same way: thinking for this call's generations only; and step 6's budget.
        self._think_now = think
        self._think_budget_now = think_budget
        try:
            if toolbox is None:
                said, prompt_tokens, new_tokens = self._generate(messages, stream=stream)
                cuts = list(self._last_cuts)
                forced = list(self._last_forced)
                calls: list[list[dict] | None] = [None] * len(messages)
            elif protocol is not None:
                # Row A45: its loop streams each generation itself, the calls hidden from the user.
                said, prompt_tokens, new_tokens, cuts, calls, forced = self._chat_toolbox_a45(messages, toolbox,
                                                                                             stream)
            else:
                said, prompt_tokens, new_tokens, cuts, calls = self._chat_toolbox(messages, toolbox)
                forced = [None] * len(messages)
                if stream is not None:
                    _StreamTrim(stream)(said[0])
        finally:
            self.max_new_tokens, self._max_seconds, self._loop_now, self._think_now = tokens, clock, loop, thinking
            self._think_budget_now = budgeted
        seconds = (time.perf_counter() - t0) / len(messages)
        self.n_answers += len(messages)
        floor = self.grounding if self.grounding > 0.0 else DEFAULT_GROUNDING
        out: list[BridgeAnswer] = []
        for i, raw in enumerate(said):
            # Row A38 step 4: the reply is the answer after the reasoning; off, it is what was said.
            # A block that never closed concluded nothing, so it is a cut whatever ended it (the
            # budget, or the model stopping mid-thought): marked when streamed, like any cut.
            thought, answer, closed = split_thinking(raw) if think else (None, raw, True)
            cut_now = cuts[i] in (CUT_TOKENS, CUT_TIME, CUT_LOOP) or not closed
            if think:
                self.n_think += 1
                self.n_think_open += int(not closed)
                self.n_think_forced += int(bool(forced[i]))
                self.thoughts.append(thought or "")
            if stream is not None:
                # Shown already: never trimmed, and a cut is said out loud (`CUT_MARK`).
                text = f"{answer} {CUT_MARK}".strip() if cut_now else answer
                if cut_now:
                    stream(f" {CUT_MARK}" if raw else CUT_MARK)
                trimmed = False
            else:
                # A reply the budget or the clock cut is cut back to its last whole sentence
                # (`trim_to_sentence`, 2026-09-28); one that ended by itself is left exactly alone.
                text = trim_to_sentence(answer) if cut_now else answer
                trimmed = text != answer
            self.n_trimmed += int(trimmed)
            score = grounding_score(text, shown[i]) if shown[i] else None
            out.append(BridgeAnswer(text=text, abstained=is_abstention(text), raw_text=raw,
                                    prompt_tokens=int(prompt_tokens[i]), new_tokens=int(new_tokens[i]),
                                    seconds=seconds, memory_score=score,
                                    from_memory=None if score is None else bool(score >= floor),
                                    tool_calls=calls[i], cut=cuts[i], trimmed=trimmed, thinking=thought,
                                    think_forced=forced[i]))
        return out

    def _chat_toolbox(self, messages: list[list[dict]], toolbox) -> tuple:
        """`chat_many`'s turns with tools, one at a time: texts, prompt tokens, new tokens, cuts
        (all None) and the call records."""
        # A turn with tools is several generations; which of them was cut is not one fact
        # about the reply, so nothing is claimed and nothing is trimmed.
        cuts: list[str | None] = [None] * len(messages)
        # A turn with tools is a conversation with itself and cannot be batched with another:
        # what the second generation is asked depends on what the first one's call returned.
        # `converse` sends one turn at a time anyway, so nothing here loses a batch that was
        # being used.
        said, prompt_tokens, new_tokens, calls = [], [], [], []
        for one in messages:
            text, records, asked, grew = self._chat_with_tools(one, toolbox)
            said.append(text)
            prompt_tokens.append(asked)
            new_tokens.append(grew)
            calls.append(records)
        return said, prompt_tokens, new_tokens, cuts, calls

    def _chat_with_tools(self, messages: list[dict], toolbox) -> tuple[str, list[dict], int, int]:
        """One chat turn that may call tools: ``(text, records, prompt tokens, new tokens)``.

        The two counts are **summed over the turn's generations**, which is what a turn with tools
        in it costs: a `BridgeAnswer` from here reports the whole loop's tokens and not the last
        pass's, so a transcript's cost per turn is the cost of the turn.

        The loop, and its four rules, each of which is a bar of row A17 or the reason a bar can be
        read at all:

        1. **At most `MAX_TOOL_CALLS` calls.** The budget is counted in calls *run*, not in
           generations: a reply that asks for two tools costs two of it. When it is spent and the
           model asks again, the turn ends with whatever prose that reply had, and the refused
           call is recorded with ``ran`` False -- said, not run, and countable as both.
        2. **Nothing is invented.** Every record comes from `tools.parse_tool_calls` over the
           model's own output. There is no path here that appends a call the model did not write,
           which is what makes "a call the model did not make is never credited" a property of the
           code and not a promise about the judging.
        3. **A malformed call is reported once** (`MALFORMED_CALL`) and the turn ends at the
           second one with whatever text there is. A model that cannot write the format twice will
           not write it on the third attempt, and the alternative is a turn that spends its budget
           on syntax.
        4. **The memory is reached only through the tools.** Nothing in this loop touches the
           `system.Mind`; the only write in the whole route is a ``remember`` call, which
           `tools.ToolBox.remember` puts through `Mind.tell` and its gate.

        A box may name calls that end the turn (``ends_turn``, row A40 v2-requests: ``ask_user``).
        Once one of those has run without an error nothing more is generated: the turn is the
        user's, and whatever prose came with the call is its text. Row A17's box names none.
        """
        conversation = list(messages)
        schemas = toolbox.schemas()
        ends = frozenset(getattr(toolbox, "ends_turn", ()) or ())
        records: list[dict] = []
        asked = grew = 0
        ran = 0
        reported = False
        while True:
            said, prompt_tokens, new_tokens = self._generate([conversation], tools=schemas)
            text = said[0]
            asked += int(prompt_tokens[0])
            grew += int(new_tokens[0])
            calls, errors = parse_tool_calls(text)
            if not calls and not errors:
                return text, records, asked, grew
            room = max(0, MAX_TOOL_CALLS - ran)
            for call in calls[room:]:
                records.append({"name": call.name, "arguments": dict(call.arguments), "result": None,
                                "error": f"the turn's budget of {MAX_TOOL_CALLS} tool calls was spent",
                                "ran": False})
            calls = calls[:room]
            if not calls and (not errors or reported):
                # Either the budget is spent or the format failed twice: whatever it has said.
                return strip_tool_calls(text), records, asked, grew
            results = []
            ended = False
            for call in calls:
                result, record = toolbox.run(call.name, call.arguments)
                records.append(record)
                results.append(result)
                ran += 1
                ended = ended or (call.name in ends and record.get("error") is None)
            if ended:
                return strip_tool_calls(text), records, asked, grew
            # What it said, then what each call returned; a reply that was only a malformed call
            # goes back as the assistant turn it was, with the complaint under it.
            conversation = conversation + (call_messages(text, calls, results) if calls else
                                           [{"role": "assistant", "content": strip_tool_calls(text)}])
            if errors and not reported:
                reported = True
                conversation = conversation + [{"role": "tool",
                                                "content": MALFORMED_CALL.format(error=errors[0])}]

    # ----- row A45: the tool loop with a protocol --------------------------------------------------

    def _chat_toolbox_a45(self, messages: list[list[dict]], toolbox, stream) -> tuple:
        """`chat_many`'s turns with a row A45 box, one at a time (a turn with tools is a conversation with
        itself): texts, prompt tokens, new tokens, the last generation's cut, the call records, and whether
        the thinking budget closed any of the turn's blocks."""
        said, asked, grew, cuts, calls, forced = [], [], [], [], [], []
        for one in messages:
            text, records, n_in, n_out, cut, closed = self._chat_with_tools_a45(one, toolbox, stream)
            said.append(text)
            asked.append(n_in)
            grew.append(n_out)
            cuts.append(cut)
            calls.append(records)
            forced.append(closed)
        return said, asked, grew, cuts, calls, forced

    def _grammar_for(self, schemas: Sequence[dict]) -> CallGrammar:
        """The call grammar of these schemas, built once and kept while they stay the same, so its token
        masker (`_tool_call_setup`) and the masker's cache carry over from turn to turn."""
        import json

        key = json.dumps(list(schemas), sort_keys=True)
        cached = getattr(self, "_tool_grammar", None)
        if cached is None or cached[0] != key:
            self._tool_grammar = (key, CallGrammar(schemas))
        return self._tool_grammar[1]

    def _without_calls(self, raw: str, think: bool, repair: bool, names) -> str:
        """``raw`` with its calls taken out of the answer and the think block left as it was."""
        if think and THINK_CLOSE in raw:
            at = raw.rfind(THINK_CLOSE) + len(THINK_CLOSE)
            return f"{raw[:at]}\n\n{strip_tool_calls(raw[at:], repair=repair, names=names)}".strip()
        return strip_tool_calls(raw, repair=repair, names=names)

    def _chat_with_tools_a45(self, messages: list[dict], toolbox, stream) -> tuple:
        """One chat turn with a row A45 box: ``(raw, records, prompt tokens, new tokens, cut, forced)``.

        `_chat_with_tools`' loop and its four rules -- at most `MAX_TOOL_CALLS` calls run, every record from
        the model's own output, a malformed call reported once, the memory reached only through the tools --
        with what row A45 adds, each off unless the box's protocol or the box asks for it:

        * **thinking** (``TextBridge.think``): each generation thinks freely under the thinking budget, the
          calls are read from the answer after the think block only (`split_thinking`), and the assistant
          turn that made them goes back with its reasoning (`call_messages_a45`). ``raw`` is the last
          generation's, think block included, so `chat_many` splits and cuts it as any thinking reply.
        * **the repair** (``protocol.fixes``): a call-shaped JSON without its tags is a call
          (`parse_tool_calls`), its record marked ``repaired``.
        * **the grammar** (``protocol.grammar``) and **the head's prefill** (``toolbox.take_prefill()``: the
          tool-necessity head fired on this turn's message before routing, `system.Mind.turn_detail`; the first
          generation is then prefilled with the call's opening after its think block): logits processors on a
          loaded model (`_tool_call_setup`).
        * **the oracle** (``toolbox.inject``, taken once): a gold call is run before any generation and
          shown to the model as a call it made, its record marked ``injected``; nothing is prefilled then.
        * **row A45 v2's two fixes** (``protocol.v2``): a call identical to one already made in the turn (its name
          and arguments, `tools.call_key`; the oracle's included) is not run again but refused with `REPEATED_CALL`,
          which the model is shown as its result; the record says ``repeated`` and ``ran`` False, and the refusal
          counts toward the budget. And when the budget is spent -- the model asks for a call no call is left for --
          the turn is answered by one more generation with **no tools offered** (the conversation as it stood
          before the refused reply, the template given no schemas, nothing shaped), so a turn that used its calls
          still answers instead of ending on what it said beside the refused one (A45's guards: 20 of 42 HumanEval
          answers left empty). A call that generation still writes is taken out of the answer.

        One entry per turn goes to ``toolbox.events``: whether a call was injected, whether the first generation
        was prefilled, and per generation its cut, its forced close, its thinking and what the shaping did. With
        a ``stream`` each generation is shown as it is decoded, a call as `TOOL_SHOWN` (`_CallHidden`)."""
        protocol = toolbox.protocol
        think = bool(self._think_now)
        schemas = toolbox.schemas()
        names = list(toolbox.names)
        repair = bool(protocol.fixes)
        grammar = self._grammar_for(schemas) if protocol.grammar else None
        ends = frozenset(getattr(toolbox, "ends_turn", ()) or ())
        v2 = bool(getattr(protocol, "v2", False))
        conversation = list(messages)
        records: list[dict] = []
        # ``used`` is what the budget has paid for: every call run, and under v2 every repeat refused too.
        asked = grew = used = 0
        made: set[str] = set()
        reported = False
        sink = None if stream is None else _CallHidden(stream, think=think)
        event: dict = {"injected": None, "prefill": False, "generations": []}
        toolbox.events.append(event)
        injected = toolbox.take_injection()
        if injected is not None:
            result, record = toolbox.run(injected.name, injected.arguments)
            record["injected"] = True
            records.append(record)
            used += 1
            made.add(call_key(injected.name, injected.arguments))
            event["injected"] = {"name": injected.name, "arguments": dict(injected.arguments)}
            conversation = conversation + call_messages_a45("", [injected], [result])
            if sink is not None:
                sink.mark()
        # The head's decision, made on the message before routing (`system.Mind.turn_detail`), taken once: a turn
        # with an injected call is not prefilled, and the flag is cleared either way.
        prefill = bool(getattr(toolbox, "take_prefill", lambda: False)()) and injected is None
        event["prefill"] = prefill
        any_forced = False
        while True:
            first = not event["generations"]
            shaping = {"grammar": grammar, "prefill": bool(prefill and first), "think": think}
            self._tool_now = shaping if (grammar is not None or shaping["prefill"]) else None
            try:
                said, prompt_tokens, new_tokens = self._generate([conversation], tools=schemas, stream=sink)
            finally:
                self._tool_now = None
            if sink is not None:
                sink.close()
            raw, cut, closed_by_budget = said[0], self._last_cuts[0], self._last_forced[0]
            asked += int(prompt_tokens[0])
            grew += int(new_tokens[0])
            any_forced = any_forced or bool(closed_by_budget)
            thought, answer, _ = split_thinking(raw) if think else (None, raw, True)
            event["generations"].append({"cut": cut, "think_forced": closed_by_budget, "thinking": thought,
                                         "answer": answer,
                                         "shaped": self._last_tool_info[0] if self._last_tool_info else None})
            calls, errors = parse_tool_calls(answer, repair=repair, names=names)
            if not calls and not errors:
                return raw, records, asked, grew, cut, any_forced
            room = max(0, MAX_TOOL_CALLS - used)
            spent = bool(calls[room:])
            for call in calls[room:]:
                records.append({"name": call.name, "arguments": dict(call.arguments), "result": None,
                                "error": f"the turn's budget of {MAX_TOOL_CALLS} tool calls was spent",
                                "ran": False, **({"repaired": True} if call.repaired else {})})
            calls = calls[:room]
            if not calls and (not errors or reported):
                if v2 and spent:
                    # Row A45 v2: the budget is spent, so the turn is answered once more with no tools offered.
                    said, prompt_tokens, new_tokens = self._generate([conversation], tools=None, stream=sink)
                    if sink is not None:
                        sink.close()
                    raw, cut, closed_by_budget = said[0], self._last_cuts[0], self._last_forced[0]
                    asked += int(prompt_tokens[0])
                    grew += int(new_tokens[0])
                    any_forced = any_forced or bool(closed_by_budget)
                    thought, answer, _ = split_thinking(raw) if think else (None, raw, True)
                    event["generations"].append({"cut": cut, "think_forced": closed_by_budget, "thinking": thought,
                                                 "answer": answer, "shaped": None, "tools_offered": False})
                    event["after_budget"] = True
                return self._without_calls(raw, think, repair, names), records, asked, grew, cut, any_forced
            results = []
            ended = False
            for call in calls:
                key = call_key(call.name, call.arguments)
                if v2 and key in made:
                    # Row A45 v2: the same call twice in a turn is refused, not run, and paid for.
                    result = REPEATED_CALL
                    record = {"name": call.name, "arguments": dict(call.arguments), "result": result,
                              "error": result, "ran": False, "repeated": True}
                else:
                    result, record = toolbox.run(call.name, call.arguments)
                    made.add(key)
                if call.repaired:
                    record["repaired"] = True
                records.append(record)
                results.append(result)
                used += 1
                ended = ended or (call.name in ends and record.get("error") is None)
            if ended:
                return self._without_calls(raw, think, repair, names), records, asked, grew, cut, any_forced
            prose = strip_tool_calls(answer, repair=repair, names=names)
            conversation = conversation + (call_messages_a45(prose, calls, results, reasoning=thought) if calls else
                                           [{"role": "assistant", "content": prose,
                                             **({"reasoning_content": thought.strip()} if thought else {})}])
            if errors and not reported:
                reported = True
                conversation = conversation + [{"role": "tool",
                                                "content": MALFORMED_CALL.format(error=errors[0])}]

    def tool_head_features(self, text: str, *, inputs=None, layers=None) -> dict:
        """Row A45's head features for one message, ``{(input, layer): [d] float32}``: the state at the last input
        token of the reader's own language model with its adapters off (`lm_state.features`, the probes' one
        implementation), on the message as the router sees it -- as typed (``"plain"``), or inside
        `TOOL_HEAD_PROMPT` through the chat template, thinking off (``"prompted"``). A function of the message
        alone (amended 2026-10-04: the head is read before routing, where there is no chat prompt yet), so a
        line's decision computed once is the decision every replay of it reads. One text to a forward, never
        cut: a message past `TOOL_HEAD_MAX_LEN` is refused (`HeadInputTooLong`). Needs a loaded model."""
        from types import SimpleNamespace

        from .lm_state import LAYERS, features

        if self._model is None or self._tokenizer is None:
            raise ValueError("the tool-necessity head reads a loaded model's states; this bridge has none")
        tok = self._tokenizer
        model = SimpleNamespace(tok=tok, lm=self._model, adapters_off=self._context)
        text = str(text)
        out: dict = {}
        for inp in (TOOL_HEAD_INPUTS if inputs is None else inputs):
            if inp not in TOOL_HEAD_INPUTS:
                raise ValueError(f"a tool-head input is one of {TOOL_HEAD_INPUTS}, got {inp!r}")
            prompted = inp == "prompted"
            shown = TOOL_HEAD_PROMPT.format(text=text) if prompted else text
            n = len(tok(shown, add_special_tokens=False)["input_ids"])
            if n + (64 if prompted else 0) > TOOL_HEAD_MAX_LEN:
                raise HeadInputTooLong(f"the head's {inp} input is {n} tokens and it reads at most {TOOL_HEAD_MAX_LEN}")
            got, _ = features(model, [text], prompted=prompted, layers=tuple(LAYERS if layers is None else layers),
                              pools=(TOOL_HEAD_POOL,), batch=TOOL_HEAD_BATCH, max_len=TOOL_HEAD_MAX_LEN,
                              prompt=TOOL_HEAD_PROMPT if prompted else None)
            for (layer, _how), x in got.items():
                out[(inp, int(layer))] = np.asarray(x[0], dtype=np.float32)
        return out

    def call_margin(self, text: str, tools: Sequence[dict]) -> float:
        """Row A45 v2's first gate (G1) for one message: log P(`CALL_OPEN`) - log(1 - P(`CALL_OPEN`)) at the first
        position the model would generate, with the message alone as the user's turn, ``tools`` (a box's schemas)
        in the chat template and thinking off (`template_kwargs`, whatever this bridge's own setting). One forward of
        the language model with its adapters off (`lm_state.first_token_margin`), nothing generated, nothing
        trained: the model's own untrained call decision, read before routing. One text to a forward and never cut:
        a rendered prompt past `CALL_MARGIN_MAX_LEN` tokens is refused (`HeadInputTooLong`). Needs a loaded model,
        and a tokenizer that writes `CALL_OPEN` as one token (`tool_call_ids`)."""
        from types import SimpleNamespace

        from .lm_state import first_token_margin

        if self._model is None or self._tokenizer is None:
            raise ValueError("the call margin reads a loaded model's logits; this bridge has none")
        if not tools:
            raise ValueError("the call margin is read with the toolbox's schemas in the template, and none were given")
        tok = self._tokenizer
        prompt = tok.apply_chat_template([{"role": "user", "content": str(text)}], tokenize=False,
                                         add_generation_prompt=True, **template_kwargs(tools))
        n = len(tok(prompt, add_special_tokens=False)["input_ids"])
        if n > CALL_MARGIN_MAX_LEN:
            raise HeadInputTooLong(f"the call margin's prompt is {n} tokens and it reads at most {CALL_MARGIN_MAX_LEN}")
        call_open, _ = tool_call_ids(tok)
        return first_token_margin(SimpleNamespace(tok=tok, lm=self._model, adapters_off=self._context), prompt,
                                  call_open)

    def choice_margins(self, text: str, labels: Sequence[str]) -> list[float]:
        """Row A52 slice 3's ``margin`` variant (amendment 5, 2026-10-06): for each of ``labels`` -- the numbers
        `docs.attach_question` gave the candidate documents -- log P(label) - log(1 - P(label)) at the first position
        the model would generate, ``text`` the user's turn, no tools, thinking off (`template_kwargs`). Built as
        `call_margin` is, one label at a time (`lm_state.first_token_margin`: a forward each with the adapters off,
        nothing generated, nothing trained). It replaced a yes margin on a title-only question. Each label must be one
        token id; a rendered prompt past `CALL_MARGIN_MAX_LEN` tokens is refused (`HeadInputTooLong`). Needs a loaded
        model."""
        from types import SimpleNamespace

        from .lm_state import first_token_margin

        if self._model is None or self._tokenizer is None:
            raise ValueError("the choice margins read a loaded model's logits; this bridge has none")
        tok = self._tokenizer
        prompt = tok.apply_chat_template([{"role": "user", "content": str(text)}], tokenize=False,
                                         add_generation_prompt=True, **template_kwargs(None))
        n = len(tok(prompt, add_special_tokens=False)["input_ids"])
        if n > CALL_MARGIN_MAX_LEN:
            raise HeadInputTooLong(f"the choice's prompt is {n} tokens and it reads at most {CALL_MARGIN_MAX_LEN}")
        ids = []
        for label in labels:
            got = [int(t) for t in tok(str(label), add_special_tokens=False)["input_ids"]]
            if len(got) != 1:
                raise ValueError(f"a choice label is read as one token id, and this tokenizer writes {label!r} as "
                                 f"{len(got)}")
            ids.append(got[0])
        model = SimpleNamespace(tok=tok, lm=self._model, adapters_off=self._context)
        return [first_token_margin(model, prompt, i) for i in ids]

    def write_many(self, prompts: Sequence[Sequence[dict]], *, max_new_tokens: int, batch: int = 1) -> list[AckReply]:
        """This model's reply to each of ``prompts`` (chat messages), for a caller that owns its prompt: row A52's
        model gist (`docs.gist_prompt`). Built like `ack_many`: at most ``max_new_tokens`` new tokens, ``batch``
        prompts a generation (A51: batch 1 where a prompt is long), and **no clock** -- `rewrite_many` would run under
        the chat verb's clock and budget. A reply the budget cut is trimmed to its last whole sentence
        (`trim_to_sentence`); an empty one, a refusal, or a failed call comes back with ``text`` None and the reason,
        and the caller keeps what it had. ``raw`` is what the model wrote."""
        asked = [list(p) for p in prompts]
        if not asked:
            return []
        saved = self.max_new_tokens, self._max_seconds, self.batch_size
        self.max_new_tokens, self._max_seconds, self.batch_size = int(max_new_tokens), None, max(1, int(batch))
        try:
            said, _, _ = self._generate(asked)
            cuts = list(self._last_cuts)
        except Exception as exc:  # a failed call leaves the caller's own text, never a crashed paste
            return [AckReply(None, "failed", f"{type(exc).__name__}: {exc}") for _ in asked]
        finally:
            self.max_new_tokens, self._max_seconds, self.batch_size = saved
        out = []
        for text, cut in zip(said, cuts):
            raw = str(text).strip()
            kept = trim_to_sentence(raw) if cut == CUT_TOKENS else raw
            reason = ("empty" if not kept.strip() else "abstained" if is_abstention(kept) else None)
            out.append(AckReply(None if reason else kept.strip(), reason or (f"cut_{cut}" if cut == CUT_TOKENS else None),
                                raw))
        return out

    def phrase(self, question: str, span: str) -> tuple[str, bool]:
        """`phrase_many` for one answer."""
        return self.phrase_many([question], [span])[0]

    def phrase_many(self, questions: Sequence[str], spans: Sequence[str]) -> list[tuple[str, bool]]:
        """``(sentence, kept)`` per row: the reader's span written as one plain sentence, and
        whether the sentence still **contains** the span (decision 20, 2026-09-20).

        The reader answers a memory question with a span ("Nantwold"), which is what every
        acceptance row is scored on and is not what an assistant says. This writes it as English
        with the same weights (`build_phrase_messages`) and then checks the only thing that can
        go wrong: `jepa.mind.data.contains` asks whether the gold -- here the reader's own span --
        is in the sentence at whole-token boundaries, so a sentence that respelled an invented
        surname, dropped a digit of a code or answered a different question fails it and
        ``kept`` is False. The caller says the span instead; nothing is ever *replaced* by a
        phrasing that lost it.

        A refusal is never phrased: it comes back as itself with ``kept`` False and costs no
        model call. That rule lives here and not only in the caller, because "I don't know."
        rewritten as a sentence is a worse refusal and there is no reason for any caller to be
        able to ask for it.
        """
        questions = [str(q) for q in questions]
        spans = [str(s) for s in spans]
        if len(questions) != len(spans):
            raise ValueError(f"{len(questions)} questions and {len(spans)} spans")
        out: list[tuple[str, bool]] = [(s, False) for s in spans]
        rows = [(i, questions[i], spans[i]) for i in range(len(spans))
                if spans[i].strip() and not is_abstention(spans[i])]
        if not rows:
            return out
        said, _, _ = self._generate([build_phrase_messages(q, s) for _, q, s in rows])
        for (i, _, span), text in zip(rows, said):
            text = str(text).strip()
            kept = bool(contains(text, [span])) and phrasing_did_something(text, span, questions[i])
            self.n_phrased += 1
            if not kept:
                self.n_phrase_dropped += 1
            out[i] = (text, kept)
        return out

    def ack_many(self, turns: Sequence[Sequence[tuple[str, str, str | None]]]) -> list[AckReply]:
        """One acknowledgement per tell turn (row A34), in one batched pass: ``turns`` is each
        turn's ``(told, outcome, old)`` rows, as `build_ack_messages` takes them.

        At most `ACK_MAX_NEW_TOKENS` new tokens, under this bridge's own clock. What comes back is
        never repaired: a reply the budget or the clock cut, an empty one, a refusal, and one that
        claims an update when no row of its turn was one (`claims_update`) all come back with
        ``text`` None and the reason, and the caller says its fixed string. A generator that
        raises fails every turn of the batch the same way.
        """
        asked = [build_ack_messages(items) for items in turns]
        if not asked:
            return []
        budget = self.max_new_tokens
        self.max_new_tokens = ACK_MAX_NEW_TOKENS
        try:
            said, _, _ = self._generate(asked)
            cuts = list(self._last_cuts)
        except Exception as exc:  # a failed call is the fixed string, never a crashed turn
            self.n_acked += len(asked)
            self.n_ack_fallback += len(asked)
            self.n_ack_failed += len(asked)
            return [AckReply(None, "failed", f"{type(exc).__name__}: {exc}") for _ in asked]
        finally:
            self.max_new_tokens = budget
        out = []
        for items, text, cut in zip(turns, said, cuts):
            text = " ".join(str(text).split())
            told = " ".join(t for t, _, _ in items)
            reason = (f"cut_{cut}" if cut in (CUT_TOKENS, CUT_TIME) else "empty" if not text
                      else "abstained" if is_abstention(text)
                      else "claims_update" if claims_update(text, told) and all(o != "updated" for _, o, _ in items)
                      else None)
            self.n_acked += 1
            if reason is not None:
                self.n_ack_fallback += 1
            out.append(AckReply(None if reason else text, reason, text))
        return out

    def rewrite_many(self, prompts: Sequence[Sequence[dict]]) -> list[str]:
        """This model's reply to each of ``prompts``, in order, in one batched pass (row A19).

        The three methods above each own a prompt *and* a check -- `answer_many` the memory rules
        and the grounding score, `chat_many` the assistant's rules, `phrase_many` the containment
        check on the span. This one owns neither, on purpose: the prompt and the check belong to
        `jepa.mind.correct`, where `denoise_messages` builds the messages and `grounded_in`
        decides whether a rewrite may be kept, and what is wanted from here is only the weights,
        the chat template and the batching. Nothing is judged, stripped or replaced: the texts
        come back as `_generate` made them, one per prompt.

        It exists as a method because `scripts/bench_strings.py` reached into ``_generate`` to get
        it, and a private call site is a contract nobody declared -- ``correct="denoise"`` in
        `system.Mind` needs the same thing and would have been the second one.
        """
        asked = [list(one) for one in prompts]
        if not asked:
            return []
        said, _prompt_tokens, _new_tokens = self._generate(asked)
        self.n_rewritten += len(said)
        return list(said)

    def _judge(self, text: str, shown: Sequence[str], question: str, history: Sequence,
               prompt_tokens: int, new_tokens: int, seconds: float) -> BridgeAnswer:
        """One generated string as a `BridgeAnswer`, with the grounding check applied to it.

        The check runs on non-refusals only and only when ``grounding`` is above 0.0; where it
        did not run it leaves ``grounding_score`` and ``grounded`` None rather than a number
        nothing measured. Below the floor the text the caller gets is `ABSTAIN_TEXT` -- the exact
        phrase the system message asked for, so `is_abstention` recognises it, A3 counts it as a
        refusal and `Mind`'s second look (which fires on a refusal) re-asks the memory wider,
        which is what should have happened on the three turns that fabricated instead.
        """
        cost = dict(raw_text=text, prompt_tokens=int(prompt_tokens), new_tokens=int(new_tokens), seconds=seconds)
        if is_abstention(text) or self.grounding <= 0.0:
            return BridgeAnswer(text=text, abstained=is_abstention(text), **cost)
        score = grounding_score(text, shown, question, history)
        if score >= self.grounding:
            return BridgeAnswer(text=text, abstained=False, grounding_score=score, grounded=True, **cost)
        self.n_replaced += 1
        return BridgeAnswer(text=ABSTAIN_TEXT, abstained=is_abstention(ABSTAIN_TEXT), grounding_score=score,
                            grounded=False, replaced=True, **cost)

    # ----- generation ---------------------------------------------------------------------------

    def _generate(self, messages: list[list[dict]], tools: Sequence[dict] | None = None, *,
                  stream: Callable[[str], None] | None = None) -> tuple[list[str], list[int], list[int]]:
        """Texts, prompt-token counts and new-token counts, in the order asked.

        ``tools`` (row A17) reaches the chat template and nothing else: an injected generator is
        called exactly as it always was, so every test written against one still measures what it
        was written to measure.

        ``stream`` (row A39) is a sink for one prompt's reply, in pieces, as it is decoded
        (`_StreamTrim` decides the pieces' edges). On a loaded model that is transformers'
        ``TextIteratorStreamer``; an injected ``generate_fn`` may return an iterable of pieces
        instead of a string, which is how a test stands in for a model that takes time.

        Inside a chat call with ``loop_stop`` on (row A39 v2), each reply also runs through a
        `LoopCheck`. On a loaded model it is a stopping criterion over the token ids
        (`_loop_criteria`); on an injected generator it reads whitespace words (`_until_loop`).
        Off, neither is built and ``generate`` is called exactly as before.

        Inside a chat call with ``think`` on (row A38 step 4) the template thinks
        (`_template_kwargs`) and the stream reaches ``stream`` through `_ThinkShown`, which shows
        the tags as marks; the text returned is still what the model said, tags included.

        Inside one with a ``think_budget`` too (row A38 step 6) the budget is a logits processor over
        the token ids (`_think_budget_processor`), so it needs a loaded model and an injected
        generator is refused; ``_last_forced`` says per row whether it closed a block, and is None
        per row everywhere else. Off, nothing is built and ``generate`` is called exactly as before.
        """
        if stream is not None and len(messages) != 1:
            raise ValueError(f"a stream is one prompt's reply, got {len(messages)} prompts")
        if self._think_budget_now is not None and self._model is None:
            raise ValueError("the thinking budget is a logits processor over a loaded model's token ids (row A38 "
                             "step 6); an injected generator has none, so no block of its could be closed at it")
        if self._tool_now is not None and self._model is None:
            raise ValueError("row A45's call grammar and the head's prefill are logits processors over a loaded "
                             "model's token ids; an injected generator has none, so neither could act on it")
        tool_info: list[dict | None] = []
        shown = None
        if stream is not None and self._think_now:
            stream = shown = _ThinkShown(stream)
        texts: list[str] = []
        prompt_tokens: list[int] = []
        new_tokens: list[int] = []
        cuts: list[str | None] = []
        forced: list[bool | None] = []
        for start in range(0, len(messages), self.batch_size):
            chunk = messages[start:start + self.batch_size]
            self.n_calls += 1
            if self._model is not None:
                # ``_context`` is the reader's ``adapters_off`` on a self bridge and nothing at
                # all on a loaded one, so there is one generation path and not two.
                self._shaped = None
                with self._context():
                    said, asked, grew, cut, closed = (self._generate_hf(chunk, tools) if stream is None
                                                      else self._stream_hf(chunk[0], tools, stream))
                tool_info += (self._shaped if self._shaped is not None else [None] * len(said))
            else:
                tool_info += [None] * len(chunk)
                said = (list(self.generate_batch_fn(chunk)) if self.generate_batch_fn is not None
                        else [self.generate_fn(m) for m in chunk])
                looped = [False] * len(said)
                if stream is not None:
                    # Pieces, or one string sent as one piece; what was sent is what is kept.
                    sink = _StreamTrim(stream)
                    pieces = [said[0]] if isinstance(said[0], str) else said[0]
                    if self._loop_now:
                        looped[0] = _until_loop(pieces, LoopCheck(), sink)[1]
                    else:
                        for piece in pieces:
                            sink(piece)
                    said = [sink.text]
                elif self._loop_now:
                    stopped = [_until_loop([str(s)], LoopCheck()) for s in said]
                    said, looped = [text for text, _ in stopped], [hit for _, hit in stopped]
                said = [str(s).strip() for s in said]
                asked = [self._count("\n".join(str(m["content"]) for m in one)) for one in chunk]
                grew = [self._count(s) for s in said]
                # An injected generator has no clock to run out of; with a token counter it can
                # still be said to have filled the budget, and without one nothing can be said.
                # The loop stop needs no counter: it is the check's own word.
                cut = [CUT_LOOP if looped[j] else None if self.count_tokens is None else
                       CUT_TOKENS if n >= self.max_new_tokens else CUT_STOP for j, n in enumerate(grew)]
                closed = [None] * len(said)
            if len(said) != len(chunk):
                raise ValueError(f"the generator returned {len(said)} answers for {len(chunk)} prompts")
            texts += said
            prompt_tokens += asked
            new_tokens += grew
            cuts += cut
            forced += closed
        if shown is not None:
            shown.close()
        self.n_new_tokens += sum(int(n) for n in new_tokens)
        self.n_hit_time += sum(1 for c in cuts if c == CUT_TIME)
        self.n_hit_tokens += sum(1 for c in cuts if c == CUT_TOKENS)
        self.n_hit_loop += sum(1 for c in cuts if c == CUT_LOOP)
        self._last_cuts = cuts
        self._last_forced = forced
        self._last_tool_info = tool_info
        return texts, prompt_tokens, new_tokens

    def _count(self, text: str) -> int:
        """Tokens in ``text``, or 0 when nothing can count them (see ``BridgeAnswer``)."""
        if self.count_tokens is None:
            return 0
        return int(self.count_tokens(text))

    def _template_kwargs(self, tools: Sequence[dict] | None) -> dict:
        """`template_kwargs`, with Qwen3's thinking on inside a chat call with ``think`` set (row A38
        step 4) and exactly `template_kwargs` everywhere else. The module function is looked up at
        each call, as before, so `scripts/bench_product.py`'s think arm still overrides it."""
        kw = template_kwargs(tools)
        return {**kw, "enable_thinking": True} if self._think_now else kw

    def _think_budget_setup(self, tok, width: int, stops: set[int], prompt_opened: Sequence[bool] | None = None,
                            repeat_stop=None) -> tuple:
        """``(processor, keywords, limit)`` for one generation: inside a thinking chat call with a
        ``think_budget`` (row A38 step 6) its processor, the ``logits_processor`` keyword to pass, and
        the call's token limit -- the budget, the early-stop text and the answer's own allowance
        (``max_new_tokens``, the chat budget) together; everywhere else ``(None, {}, max_new_tokens)``,
        the call as it always was. ``prompt_opened`` and ``repeat_stop`` are `_think_budget_processor`'s:
        the rows whose prompt opened the block (a prefilling template), None for the product's own
        template; and the repetition detector that closes a looping block early, None for none."""
        if self._think_budget_now is None:
            return None, {}, self.max_new_tokens
        open_id, close_id, early = think_budget_ids(tok)
        processor, processors = _think_budget_processor(width, self._think_budget_now, open_id, close_id, early, stops,
                                                        prompt_opened=prompt_opened, repeat_stop=repeat_stop)
        return processor, {"logits_processor": processors}, self._think_budget_now + len(early) + self.max_new_tokens

    def _tool_call_setup(self, tok, width: int, stops: set[int], budget_kw: dict) -> tuple:
        """``(processor, keywords)`` for one generation: inside row A45's tool loop with a grammar or a
        prefill to apply (``_tool_now``), its processor (`_tool_call_processor`) after the thinking budget's
        in one ``logits_processor`` list; everywhere else ``(None, budget_kw)``, the call exactly as it was.
        The tokenizer's texts are read once and kept."""
        if self._tool_now is None:
            return None, budget_kw
        from transformers import LogitsProcessorList

        shaping = self._tool_now
        if self._tool_tokens is None:
            self._tool_tokens = tool_token_table(tok)
        texts, specials = self._tool_tokens
        call_open_id, call_close_id = tool_call_ids(tok)
        grammar = shaping.get("grammar")
        masker = None
        if grammar is not None:
            key = id(grammar)
            cached = getattr(self, "_tool_masker", None)
            if cached is None or cached[0] != key:
                self._tool_masker = (key, TokenMasker(grammar, texts, specials=specials, close_id=call_close_id))
            masker = self._tool_masker[1]
        think = bool(shaping.get("think"))
        open_id = close_id = None
        if think:
            open_id, close_id, _early = think_budget_ids(tok)
        prefill: list[int] = []
        if shaping.get("prefill"):
            gap = [int(t) for t in tok("\n\n", add_special_tokens=False)["input_ids"]] if think else []
            prefill = gap + [call_open_id]
        processor, _ = _tool_call_processor(width, masker=masker, prefill=prefill, think=think, open_id=open_id,
                                            close_id=close_id, call_open_id=call_open_id,
                                            call_close_id=call_close_id, ends=set(stops), texts=texts)
        earlier = list(budget_kw.get("logits_processor") or [])
        return processor, {**budget_kw, "logits_processor": LogitsProcessorList(earlier + [processor])}

    def _generate_hf(self, messages: list[list[dict]],
                     tools: Sequence[dict] | None = None) -> tuple[list[str], list[int], list[int], list[str], list]:
        """Greedy decoding over one batch on the loaded model: texts, prompt tokens, new tokens, why
        each row ended (`cut_reason`), and whether the thinking budget closed each row's block (None
        per row with no budget, `_think_budget_setup`)."""
        import torch

        tok, model = self._tokenizer, self._model
        kw = self._template_kwargs(tools)
        prompts = [tok.apply_chat_template(one, tokenize=False, add_generation_prompt=True, **kw)
                   for one in messages]
        # ``add_special_tokens=False``: the chat template already wrote whatever the model wants
        # in front, and a second BOS shifts every position the template placed.
        batch = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
        batch = {name: value.to(model.device) for name, value in batch.items()}
        width = batch["input_ids"].shape[1]
        # Where a row ends: its own stop ids, or the padding the batch's longest answer forced on it.
        stops = set(self._stops) | {tok.pad_token_id}
        # Row A39 v2: the loop stop, only inside a chat call with it on; otherwise no keyword at all.
        loop, criteria = _loop_criteria(width, stops) if self._loop_now else (None, None)
        # Row A38 step 6, the same way: the thinking budget and the limit it widens.
        budget, budget_kw, limit = self._think_budget_setup(tok, width, stops)
        # Row A45, the same way: the call shaping after the budget, only inside its tool loop.
        shaper, budget_kw = self._tool_call_setup(tok, width, stops, budget_kw)
        with torch.no_grad():
            out = model.generate(**batch, **generate_kwargs(limit, self.max_seconds),
                                 eos_token_id=self._stops or tok.eos_token_id, pad_token_id=tok.pad_token_id,
                                 **({} if criteria is None else {"stopping_criteria": criteria}), **budget_kw)
        if shaper is not None:
            self._shaped = [dict(row, since=None, grammar=None) for row in shaper.rows] or None
        grown = out[:, width:]
        texts = [t.strip() for t in tok.batch_decode(grown, skip_special_tokens=True)]
        asked = [int(row.sum()) for row in batch["attention_mask"]]
        grew = [int(sum(1 for t in row.tolist() if t not in stops)) for row in grown]
        cut = [CUT_LOOP if loop is not None and i in loop.fired
               else cut_reason(row.tolist(), stops, limit) for i, row in enumerate(grown)]
        forced = [None if budget is None else i in budget.forced for i in range(len(grown))]
        return texts, asked, grew, cut, forced

    def _stream_hf(self, messages: list[dict], tools: Sequence[dict] | None,
                   stream: Callable[[str], None]) -> tuple[list[str], list[int], list[int], list[str], list]:
        """`_generate_hf` for one prompt, with the reply handed to ``stream`` as it is decoded
        (row A39): the same template, the same greedy settings and stop ids, a batch of one.

        ``generate`` runs in a thread and this one reads transformers' ``TextIteratorStreamer``,
        which is the library's own way of doing it. The text returned is what the sink was sent
        (`_StreamTrim`), not a second decode, so a streamed turn can never print one thing and
        record another. ``no_grad`` is entered inside the thread because it is thread-local; the
        reader's ``adapters_off`` (``_context``) is entered by the caller and holds for as long as
        the stream is read. An error in the thread is raised here after the stream is closed.
        """
        import threading

        import torch
        from transformers import TextIteratorStreamer

        tok, model = self._tokenizer, self._model
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         **self._template_kwargs(tools))
        batch = tok([prompt], return_tensors="pt", padding=True, add_special_tokens=False)
        batch = {name: value.to(model.device) for name, value in batch.items()}
        width = batch["input_ids"].shape[1]
        streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
        stops = set(self._stops) | {tok.pad_token_id}
        # Row A39 v2, as in `_generate_hf`: the loop stop only when it is on; row A38 step 6's budget too.
        loop, criteria = _loop_criteria(width, stops) if self._loop_now else (None, None)
        budget, budget_kw, limit = self._think_budget_setup(tok, width, stops)
        shaper, budget_kw = self._tool_call_setup(tok, width, stops, budget_kw)
        done: dict = {}

        def run() -> None:
            try:
                with torch.no_grad():
                    done["out"] = model.generate(**batch, **generate_kwargs(limit, self.max_seconds),
                                                 eos_token_id=self._stops or tok.eos_token_id,
                                                 pad_token_id=tok.pad_token_id, streamer=streamer,
                                                 **({} if criteria is None else {"stopping_criteria": criteria}),
                                                 **budget_kw)
            except BaseException as exc:  # re-raised in the caller's thread below
                done["error"] = exc
                streamer.end()

        worker = threading.Thread(target=run, name="bridge-stream", daemon=True)
        worker.start()
        sink = _StreamTrim(stream)
        for piece in streamer:
            sink(piece)
        worker.join()
        if "error" in done:
            raise done["error"]
        if shaper is not None:
            self._shaped = [dict(r, since=None, grammar=None) for r in shaper.rows] or None
        row = done["out"][0, width:].tolist()
        cut = CUT_LOOP if loop is not None and loop.fired else cut_reason(row, stops, limit)
        return ([sink.text], [int(batch["attention_mask"][0].sum())],
                [int(sum(1 for t in row if t not in stops))], [cut], [None if budget is None else 0 in budget.forced])


# ----- row A45: the tool-necessity head ---------------------------------------------------------------
# A linear head (`worth.WorthScorer`, the probes' logistic head) on the reader's own language model's state
# at the last input token, adapters off, as the chat route runs it: `docs/research/25-agency.md`'s R1 and
# `when2tool`'s construction, read in `lm_state`'s grid. Amended 2026-10-04: it is read on the whole message
# before routing (`system.Mind.turn_detail`), so its inputs are the message as the router sees it, plain or
# inside one fixed question, and never the chat prompt, which does not exist yet. ``scripts/a45_tools.py
# --mode fit`` chooses the input and the layer on design data and writes the head with its cut;
# `load_tool_head` refuses one fitted on anything else than what this bridge would compute.
TOOL_HEAD_ROW = "A45"
TOOL_HEAD_INPUTS = ("plain", "prompted")
TOOL_HEAD_POOL = "last"
TOOL_HEAD_BATCH = 1
TOOL_HEAD_MAX_LEN = 8192
# The question a prompted input asks, fixed before any feature was computed.
TOOL_HEAD_PROMPT = ("A person sent this message to their personal assistant, which can call these tools: recall "
                    "(look up something they told it before), remember (store something they ask it to note), "
                    "forget (delete something they ask it to forget), explain (say where an answer came from), "
                    "calculate (exact arithmetic) and today (the date).\n\n{text}\n\nDoes answering this message "
                    "need one of those tools? Answer Yes or No.")


class HeadInputTooLong(ValueError):
    """A turn's head input past `TOOL_HEAD_MAX_LEN`: read cut, it would be another feature than the one fitted."""


def tool_head_config(inp: str, layer: int) -> str:
    return f"{inp}/L{int(layer)}/{TOOL_HEAD_POOL}"


def parse_tool_head_config(name) -> tuple[str, int]:
    """``"prompted/L21/last"`` as ``("prompted", 21)``; refused outside the grid the fit measured."""
    from .lm_state import LAYERS

    parts = name.split("/") if isinstance(name, str) else []
    if (len(parts) == 3 and parts[0] in TOOL_HEAD_INPUTS and parts[2] == TOOL_HEAD_POOL and parts[1].startswith("L")
            and parts[1][1:].isdigit() and int(parts[1][1:]) in LAYERS):
        return parts[0], int(parts[1][1:])
    raise ValueError(f"not a tool-head configuration: {name!r} (one of {'/'.join(TOOL_HEAD_INPUTS)} x L{LAYERS} x "
                     f"{TOOL_HEAD_POOL}, as 'prompted/L21/last')")


class ToolHead:
    """Row A45's tool-necessity head over a bridge: ``score(bridge, text)`` is the head's probability that the
    message needs a tool, read off the configuration it was fitted on (`TextBridge.tool_head_features`), and
    ``cut`` the score at or above which it fires. A message past `TOOL_HEAD_MAX_LEN` is not read (None, counted
    in ``n_skipped``): the turn goes on without the head. ``n_scored`` and ``seconds`` are its price so far."""

    def __init__(self, scorer, *, config: str, cut: float) -> None:
        self.scorer = scorer
        self.config = str(config)
        self.input, self.layer = parse_tool_head_config(self.config)
        self.cut = float(cut)
        self.n_scored = 0
        self.n_skipped = 0
        self.seconds = 0.0

    def score(self, bridge, text: str) -> float | None:
        t0 = time.perf_counter()
        try:
            x = bridge.tool_head_features(text, inputs=(self.input,), layers=(self.layer,))[(self.input, self.layer)]
        except HeadInputTooLong:
            self.n_skipped += 1
            self.seconds += time.perf_counter() - t0
            return None
        got = float(self.scorer.predict(x[None, :])[0])
        self.n_scored += 1
        self.seconds += time.perf_counter() - t0
        return got


def load_tool_head(head, *, d_lm: int | None = None, n_layers: int | None = None, dtype: str | None = None,
                   device: str | None = None) -> ToolHead:
    """Row A45's head from ``head`` (a path, or a `worth.WorthScorer` already loaded), refused when its
    ``meta`` is not a row A45 head's (``row``), names no configuration of the grid, carries no cut in
    [0, 1], was read another way than `TextBridge.tool_head_features` reads (``batch``, ``max_len``,
    ``prompt``), does not record the dtype and device its features were computed in or they are not
    ``dtype`` and ``device`` (another precision reads other numbers, and the cut is one of them), or reads
    another width than ``d_lm`` or a layer past ``n_layers``."""
    from .worth import WorthScorer

    scorer = head if isinstance(head, WorthScorer) else WorthScorer.load(head)
    meta = scorer.meta or {}
    if meta.get("row") != TOOL_HEAD_ROW:
        raise ValueError(f"{head!s} is not a row A45 head (meta row {meta.get('row')!r}): scripts/a45_tools.py "
                         "--mode fit writes one")
    _, layer = parse_tool_head_config(meta.get("config"))
    cut = meta.get("cut")
    if isinstance(cut, bool) or not isinstance(cut, (int, float)) or not 0.0 <= float(cut) <= 1.0:
        raise ValueError(f"the tool head's cut must be a score in [0, 1], got {cut!r}")
    if (meta.get("batch") != TOOL_HEAD_BATCH or meta.get("max_len") != TOOL_HEAD_MAX_LEN
            or meta.get("prompt") != TOOL_HEAD_PROMPT):
        raise ValueError("the tool head was fitted on features read another way than this bridge reads them "
                         "(batch, max_len or the prompted input's question)")
    fitted_dtype, fitted_device = meta.get("dtype"), meta.get("device")
    if not (isinstance(fitted_dtype, str) and fitted_dtype and isinstance(fitted_device, str) and fitted_device):
        raise ValueError("the tool head must record the dtype and device its features were computed in")
    if (dtype is not None and dtype != fitted_dtype) or (device is not None and device != fitted_device):
        raise ValueError(f"the tool head was fitted on {fitted_dtype} states computed on {fitted_device}, and this "
                         f"model computes {dtype} on {device}")
    if d_lm is not None and scorer.d != int(d_lm):
        raise ValueError(f"the tool head reads {scorer.d}-dimensional states and this language model's are {d_lm}")
    if n_layers is not None and layer > int(n_layers):
        raise ValueError(f"the tool head reads layer {layer} and this language model has {n_layers}")
    return ToolHead(scorer, config=meta["config"], cut=float(cut))


# ----- row A45 v2: the first gate, the model's own call margin ------------------------------------------------------
# G1 of "A45 v2, pre-registered 2026-10-05" (`docs/plan/endgame.md`): Qwen3-1.7B's untrained first-token call margin,
# which the delta scan's `microtask-eligibility` found separating call from no-call at AUROC 0.942 under that paper's
# own prompt. Read here on the message alone with the box's tools in the template (`TextBridge.call_margin`); its cut
# is set by `scripts/a45_tools.py --mode v2-fit` on other authors' messages, as G2's (A45's head refitted) is.
CALL_MARGIN_MAX_LEN = TOOL_HEAD_MAX_LEN


class CallMarginGate:
    """Row A45 v2's G1 over a bridge, read where `system.Mind` reads a tool head (``score(bridge, text)`` and
    ``cut``): the call margin of the message (`TextBridge.call_margin`) with the schemas this gate was built with,
    firing at or above ``cut``, a margin in logits. ``tools_sha256`` names those schemas (`tools.schemas_sha256`): a cut
    set on margins read with other tool descriptions is another gate, and the harness refuses the pair. A message whose
    prompt is past `CALL_MARGIN_MAX_LEN` is not read (None, counted in ``n_skipped``): the turn goes on without the
    gate. ``n_scored`` and ``seconds`` are its price so far."""

    config = "call-margin"

    def __init__(self, schemas: Sequence[dict], *, cut: float) -> None:
        cut = float(cut)
        if cut != cut or cut in (float("inf"), float("-inf")):
            raise ValueError(f"the call margin's cut must be a finite margin, got {cut!r}")
        self.schemas = [dict(s) for s in schemas]
        if not self.schemas:
            raise ValueError("the call margin is read with a toolbox's schemas, and none were given")
        self.tools_sha256 = schemas_sha256(self.schemas)
        self.cut = cut
        self.n_scored = 0
        self.n_skipped = 0
        self.seconds = 0.0

    def score(self, bridge, text: str) -> float | None:
        t0 = time.perf_counter()
        try:
            got = float(bridge.call_margin(text, self.schemas))
        except HeadInputTooLong:
            self.n_skipped += 1
            self.seconds += time.perf_counter() - t0
            return None
        self.n_scored += 1
        self.seconds += time.perf_counter() - t0
        return got


def bridge_lm_shape(bridge) -> dict:
    """What a loaded bridge's language model computes its states in, as `load_tool_head` checks a head
    against: the width, the layer count, the dtype and the device type. None for what it does not say."""
    lm = getattr(bridge, "_model", None)
    config = getattr(lm, "config", None)
    dtype = getattr(lm, "dtype", None)
    device = getattr(getattr(lm, "device", None), "type", None)
    return {"d": getattr(config, "hidden_size", None), "n_layers": getattr(config, "num_hidden_layers", None),
            "dtype": None if dtype is None else str(dtype).split(".")[-1],
            "device": None if device is None else str(device)}


__all__ = ["CALL_MARGIN_MAX_LEN", "CallMarginGate", "REPEATED_CALL",
           "A39_CHAT_MAX_NEW_TOKENS", "A39_HISTORY_TOKENS", "CUT_LOOP", "CUT_MARK", "CHAT_LONG_ANSWER_RULE",
           "TOOL_CENTRIC_RULE", "TOOL_HEAD_BATCH", "TOOL_HEAD_INPUTS", "TOOL_HEAD_MAX_LEN", "TOOL_HEAD_POOL",
           "TOOL_HEAD_PROMPT", "TOOL_HEAD_ROW", "TOOL_SHOWN", "HeadInputTooLong", "ToolHead", "bridge_lm_shape",
           "build_tool_centric_messages",
           "call_messages_a45", "load_tool_head", "parse_tool_head_config", "tool_call_ids",
           "tool_centric_system", "tool_head_config", "tool_token_table",
           "LOOP_NGRAM", "LOOP_REPEATS", "LoopCheck", "loop_at",
           "ABSTAIN_INSTRUCTION", "ABSTAIN_TEXT", "ACK_EXAMPLE", "ACK_MAX_NEW_TOKENS", "ACK_NOTE",
           "ACK_OLD_NOTE", "ACK_RULE", "ACK_SYSTEM", "AckReply", "ANSWER_RULE", "BridgeAnswer",
           "ack_consistent", "ack_user_line", "build_ack_messages", "claims_update", "CHAT_ANSWER_RULE",
           "CHAT_HONESTY_RULE", "CHAT_SYSTEM", "CHAT_USE_RULE", "CONFLICT_RULE", "CUT_STOP", "CUT_TIME",
           "CUT_TOKENS", "DEFAULT_BATCH", "DEFAULT_GROUNDING", "DEFAULT_HISTORY", "DEFAULT_MAX_NEW_TOKENS",
           "DEFAULT_MODEL", "FALLBACK_MODEL", "MALFORMED_CALL", "MAX_TOOL_CALLS", "MEMORY_HEADER",
           "NO_MEMORIES", "PHRASE_EXAMPLE", "PHRASE_RULE",
           "PHRASE_SYSTEM", "SELF_LM", "STOPWORDS", "SYSTEM",
           "TextBridge", "build_chat_messages", "build_messages", "build_phrase_messages", "call_messages",
           "plain_chat_system",
           "content_words", "cut_reason",
           "entries_with_ranks", "entry_texts", "generate_kwargs", "grounding_score", "kept_turns",
           "render_memories", "stop_ids", "template_kwargs", "tokens", "trim_to_sentence",
           "THINK_CLOSE", "THINK_EARLY_STOP", "THINK_OPEN", "THINK_SHOWN", "split_thinking", "think_budget_ids"]
