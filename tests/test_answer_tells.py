"""Row A43: a told turn is answered (`Mind(answer_tells=True)`; `docs/plan/endgame.md`, "A43, pre-registered
2026-10-02 before any code"; decision 35).

Numpy only: a hashing encoder, a reader that answers a span, a bridge over a function that records every
call and yields its reply in pieces. What each test would catch, and the mutant of `system.py` it was run
against:

* the flag reaching a turn it must not touch -- an asked, chatted, mixed or whole-turn message, a turn of
  the two-route chat, an empty one -- or the off path calling a model on a told turn (mutants: the branch's
  ``actions`` or ``assistant`` condition dropped; the off check inverted);
* the acknowledgement not first -- after the model call, or not on the stream at all -- or the reply and
  the stream disagreeing (mutants: ``stream(ack)`` moved after `converse`; the join's space sent eagerly);
* the continuation not seeing the turn's history, or the mutant seeing it (mutants: ``history`` dropped
  from the call; the mutant's ``None`` removed);
* a write the flag makes: the continuation's recall touching what it reads, which a sleep then
  consolidates (mutant: ``touch=False`` removed);
* the self store getting the acknowledgement, or a refusal, or nothing for a continuation (mutants: the
  entry written as the whole reply; the ``abstained`` guard dropped; the write removed);
* a setting that silently does nothing: no bridge, clarify or tools beside it.

Run 2026-10-02 against 16 mutants of those kinds in a sandbox copy: all caught. With the flag off,
`turn_detail` was also checked once against the pre-A43 `system.py` (`bdadc58`) over 60 turns in six
configurations: the same replies, routes, answers, streamed pieces, records, stores and bridge calls.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import eval_answer_tells as A  # noqa: E402
from eval_self import StubEncoder, StubReader  # noqa: E402
from jepa.mind.bridge import ACK_SYSTEM, CUT_MARK, TextBridge  # noqa: E402
from jepa.mind.memory import LatentMemory  # noqa: E402
from jepa.mind.system import (ANSWER_TELLS_MUTANT, ANSWER_TELLS_OFF, ANSWER_TELLS_ON, CHAT, TELL,  # noqa: E402
                              Mind, answer_tells_setting, self_entry_text)

PIECES = ("Here is", " the backup", " script.")
CONTINUATION = "Here is the backup script."
VOICED = "Got it, the archive drive it is."
ASKED = "Sure. Where should the backups go, and how often do you want it to run?"
HISTORY = [("can you write me a bash script that backs up my notes folder", ASKED)]
TOLD = "external drive mounted at /mnt/archive, every night at 2am"


class Recorder:
    """A bridge over a function: every call's messages kept, a voiced acknowledgement when asked for one
    (row A34's prompt), and otherwise ``pieces`` -- yielded one by one when the turn streams, joined when
    it does not (an injected generator is consumed only by a stream)."""

    def __init__(self, pieces=PIECES, *, log: list | None = None):
        self.calls: list[list[dict]] = []
        self.log = [] if log is None else log
        self.streaming = False

        def generate(messages):
            self.calls.append(messages)
            self.log.append(("generate", None))
            if messages[0]["content"] == ACK_SYSTEM:
                return VOICED
            if not self.streaming:
                return "".join(pieces)

            def gen():
                for piece in pieces:
                    self.log.append(("made", piece))
                    yield piece
            return gen()

        self.bridge = TextBridge(model_id="stub/instruct", generate_fn=generate)

    def chat_calls(self) -> list[list[dict]]:
        return [m for m in self.calls if m[0]["content"] != ACK_SYSTEM]


def make(answer_tells=False, *, pieces=PIECES, log=None, gate=False, cls=Mind, **kw) -> tuple[Mind, Recorder]:
    rec = Recorder(pieces, log=log)
    enc = StubEncoder()
    memory = LatentMemory(enc.d_key, encoder_id=enc.encoder_id, worth=A.StubGate() if gate else None)
    return cls(enc, StubReader(), memory, bridge=rec.bridge, answer_tells=answer_tells, **kw), rec


def turn(mind: Mind, rec: Recorder, text: str, *, history=(), assistant=True, stream=False):
    """One turn, and what its sink was sent."""
    shown: list[str] = []
    rec.streaming = stream
    got = mind.turn_detail(text, history=list(history), assistant=assistant,
                           **({"stream": lambda p: (rec.log.append(("shown", p)), shown.append(p))} if stream else {}))
    return (*got, shown)


# ----- the setting --------------------------------------------------------------------------------

def test_off_by_default_and_named_three_ways():
    mind, _ = make()
    assert mind.answer_tells == ANSWER_TELLS_OFF and "answer_tells" not in mind.stats()
    assert [answer_tells_setting(v) for v in (False, True, "off", "on", "mutant")] == [
        ANSWER_TELLS_OFF, ANSWER_TELLS_ON, ANSWER_TELLS_OFF, ANSWER_TELLS_ON, ANSWER_TELLS_MUTANT]
    for bad in ("yes", None, 1, "On"):
        with pytest.raises(ValueError):
            answer_tells_setting(bad)
    assert make(True)[0].stats()["answer_tells"] == ANSWER_TELLS_ON
    assert make("mutant")[0].stats()["answer_tells"] == ANSWER_TELLS_MUTANT


def test_refused_where_it_would_silently_change_the_turn():
    enc = StubEncoder()
    with pytest.raises(ValueError, match="needs a bridge"):
        Mind(enc, StubReader(), LatentMemory(enc.d_key, encoder_id=enc.encoder_id), answer_tells=True)
    with pytest.raises(ValueError, match="clarify"):
        make(True, clarify=True)
    with pytest.raises(ValueError, match="remember call"):
        make(True, tools=object())
    mind, _ = make(True)
    with pytest.raises(ValueError, match="no tools beside it"):
        mind.attach_tools()
    # Off, both are what they were.
    make(False, clarify=True)
    make(False)[0].attach_tools()


# ----- a told turn, answered -----------------------------------------------------------------------

def test_a_told_turn_is_answered_after_its_acknowledgement_which_is_shown_first():
    log: list = []
    mind, rec = make(True, log=log)
    reply, answers, routes, shown = turn(mind, rec, TOLD, history=HISTORY, stream=True)
    assert reply == f"Noted. {CONTINUATION}"
    assert routes == [TELL, CHAT]
    assert len(answers) == 1 and answers[0].route == CHAT and answers[0].text == CONTINUATION
    # The sink got the acknowledgement first, alone, and before any model was called; then the join's
    # space; then the continuation as it was made. Joined, exactly the reply.
    assert shown[:2] == ["Noted.", " "] and "".join(shown) == reply
    assert log.index(("shown", "Noted.")) < log.index(("generate", None)) < log.index(("made", "Here is"))
    # One chat call, on the whole message as typed, with the turn's history in front of it.
    (messages,) = rec.chat_calls()
    assert messages[-1] == {"role": "user", "content": TOLD}
    assert {"role": "assistant", "content": ASKED} in messages
    # The write is the told turn's, and the record says what happened.
    assert [(w["sentence"], w["action"]) for w in mind.last_turn["writes"]] == [(TOLD, "stored")]
    entry = mind.last_turn["writes"][0]["entry_id"]
    assert mind.last_turn["answer_tells"] == {"setting": ANSWER_TELLS_ON, "ack": "Noted.",
                                              "continuation": CONTINUATION, "continued": True, "history": 1,
                                              "self_store": None, "left_out": [entry]}


def test_the_continuation_is_not_shown_what_its_own_turn_just_wrote():
    """The amendment of 2026-10-02 (A43 dev): a just-told fact shown back as the model's only memory
    was echoed as its own ("Noted. I've started keeping bees on my allotment."). The entries the turn
    wrote are left out of the continuation's recall; an entry told earlier is still recalled.
    Mutant: ``exclude=mine`` dropped from the call -- the just-written entry is recalled again."""
    mind, rec = make(True)
    turn(mind, rec, "I keep my notes folder in my home directory.")
    earlier = mind.last_turn["writes"][0]["entry_id"]
    _, answers, _, _ = turn(mind, rec, "I've started keeping bees in my home garden.")
    just = mind.last_turn["writes"][0]["entry_id"]
    recalled = {r.entry_id for r in answers[0].recalled}
    assert just != earlier and just not in recalled
    assert mind.last_turn["answer_tells"]["left_out"] == [just]
    # The same question asked as a plain chat turn does recall it: the leaving-out is this turn's alone.
    plain = mind.converse("I've started keeping bees in my home garden.", touch=False)
    assert just in {r.entry_id for r in plain.recalled}


def test_buffered_the_reply_is_the_same_and_a_repeat_opens_with_i_know():
    mind, rec = make(True)
    reply, _, routes, shown = turn(mind, rec, TOLD, history=HISTORY)
    assert (reply, routes, shown) == (f"Noted. {CONTINUATION}", [TELL, CHAT], [])
    again, _, _, _ = turn(mind, rec, TOLD, history=HISTORY)
    assert again == f"I know. {CONTINUATION}" and mind.last_turn["writes"][0]["action"] == "strengthened"


def test_the_mutant_continues_without_the_history_and_the_flag_with_it():
    for setting, sees in ((ANSWER_TELLS_ON, True), (ANSWER_TELLS_MUTANT, False)):
        mind, rec = make(setting)
        reply, _, _, _ = turn(mind, rec, TOLD, history=HISTORY)
        (messages,) = rec.chat_calls()
        assert reply.startswith("Noted. ")
        assert ({"role": "assistant", "content": ASKED} in messages) is sees, setting
        assert mind.last_turn["answer_tells"]["history"] == (1 if sees else 0)


def test_a_voiced_acknowledgement_opens_the_reply():
    mind, rec = make(True, tell_voice="on")
    reply, answers, routes, shown = turn(mind, rec, TOLD, history=HISTORY, stream=True)
    assert reply == f"{VOICED} {CONTINUATION}" and shown[0] == VOICED and "".join(shown) == reply
    assert routes == [TELL, CHAT] and mind.last_turn["ack"]["voiced"] is True


def test_a_cut_continuation_carries_its_mark_after_the_acknowledgement():
    mind, rec = make(True)
    rec.bridge.count_tokens = lambda text: len(str(text).split())
    rec.bridge.chat_max_new_tokens = 3
    reply, _, _, shown = turn(mind, rec, TOLD, history=HISTORY, stream=True)
    assert reply == f"Noted. {CONTINUATION} {CUT_MARK}" and "".join(shown) == reply


@pytest.mark.parametrize("pieces, why", [((), "the model said nothing"), (("I don't know.",), "it refused")])
def test_no_continuation_leaves_the_acknowledgement_alone(pieces, why):
    mind, rec = make(True, pieces=pieces, self_memory=True)
    reply, answers, routes, shown = turn(mind, rec, TOLD, history=HISTORY, stream=True)
    if not pieces:
        assert reply == "Noted." and shown == ["Noted."] and not mind.last_turn["answer_tells"]["continued"], why
    else:
        assert reply == "Noted. I don't know." and "".join(shown) == reply, why
    # Neither is a reply to keep (row A33's rule): nothing in the self store, and the record says so.
    assert mind.last_turn["answer_tells"]["self_store"] is None and len(mind.said.fast) == 0, why


# ----- the self store --------------------------------------------------------------------------------

def test_with_self_memory_the_continuation_is_kept_and_the_acknowledgement_never():
    mind, rec = make(True, self_memory=True, self_verbatim=True)
    turn(mind, rec, TOLD, history=HISTORY)
    (entry,) = mind.said.fast.meta
    assert entry.debug_text == self_entry_text(TOLD, CONTINUATION) and "Noted" not in entry.debug_text
    assert mind.last_turn["answer_tells"]["self_store"] == "continuation"
    # Off, a told turn is a tell's acknowledgement and nothing goes to the self store.
    off, rec_off = make(False, self_memory=True, self_verbatim=True)
    turn(off, rec_off, TOLD, history=HISTORY)
    assert len(off.said.fast) == 0 and "answer_tells" not in off.last_turn


# ----- every other turn, and the flag off --------------------------------------------------------------

OTHER_TURNS = ["hello", "Where does my sister live?", "Write a poem about my sister.",
               "My sister lives in Oslo. Write her a birthday poem.", "My dog is Pim. Where does my dog live?",
               "I have 24 cupcakes and want to put them in boxes of 6. How many boxes do I need?"]


@pytest.mark.parametrize("whole_turn", [False, "v1.1"])
@pytest.mark.parametrize("stream", [False, True])
def test_a_turn_that_is_not_all_told_is_the_flag_offs_exactly(whole_turn, stream):
    minds = {s: make(s, whole_turn=whole_turn) for s in (False, True)}
    for mind, rec in minds.values():
        turn(mind, rec, "My sister lives in Oslo.")         # something to recall, the same in both
    for text in OTHER_TURNS:
        got = {}
        for s, (mind, rec) in minds.items():
            before = len(rec.calls)
            reply, answers, routes, shown = turn(mind, rec, text, history=HISTORY, stream=stream)
            got[s] = (reply, routes, [a.text for a in answers], shown, len(rec.calls) - before,
                      [(w["sentence"], w["action"]) for w in mind.last_turn["writes"]])
            assert "answer_tells" not in mind.last_turn, text
        assert got[False] == got[True], text
        assert any(r != TELL for r in got[True][1]), text


def test_off_or_without_the_chat_route_a_told_turn_calls_no_model():
    for setting, assistant in ((False, True), (True, False)):
        mind, rec = make(setting)
        reply, answers, routes, shown = turn(mind, rec, TOLD, history=HISTORY, assistant=assistant, stream=True)
        assert (reply, answers, routes, shown, rec.calls) == ("Noted.", [], [TELL], [], []), (setting, assistant)
    # Nothing told, nothing to answer: an empty line keeps its old reply.
    mind, rec = make(True)
    assert turn(mind, rec, "", history=HISTORY)[:3] == ("I did not catch anything there.", [], [])
    assert rec.calls == []


def test_the_stored_memory_is_the_flag_offs_and_a_touching_continuation_is_caught():
    """Every turn of a conversation with refusals (the stub gate), mixed turns, a sleep and questions:
    the told store after each turn is the flag off's, byte for byte (`eval_answer_tells.memory_digest`).
    The mutant, a continuation whose recall touches what it reads, must differ."""
    turns = ["My sister lives in Oslo.", "My dog is called Pim. Write a haiku about him.", "hello",
             "My sister lives in Oslo.", "My boss is called Ana.", "I moved to Bergen last week.", "/sleep",
             "Where does my sister live?", "What is my dog called?", "My sister moved to Lisbon."]
    arms = {"off": make(False, gate=True)[0], "on": make(True, gate=True)[0],
            "mutant": make(True, gate=True, cls=A.TouchingContinuation)[0]}
    digests: dict = {arm: [] for arm in arms}
    with tempfile.TemporaryDirectory() as tmp:
        for arm, mind in arms.items():
            for text in turns:
                if text == "/sleep":
                    mind.sleep()
                else:
                    mind.turn_detail(text, history=HISTORY, assistant=True)
                digests[arm].append(A.memory_digest(mind.memory, Path(tmp)))
    assert digests["on"] == digests["off"]
    assert digests["mutant"] != digests["off"]
    # Not vacuous: the flag answered told turns that the arm off only acknowledged.
    assert arms["on"].n_conversed > arms["off"].n_conversed
