"""Row A43 v2: the continuation of a told turn is asked with the plain chat prompt when its recall shows
nothing (`Mind(answer_tells="v2")`, `TextBridge.chat_many(plain_when_empty=...)`, `chat.py --answer-tells v2`;
`docs/plan/endgame.md`, "A43 v2, pre-registered 2026-10-02 before any code").

Numpy only: a hashing encoder, a reader that answers a span, a bridge over a function that records every
call's messages. What each test would catch:

* the plain prompt not reaching the continuation when its recall is empty, or reaching it when the recall
  shows something (mutant, run 2026-10-02: the ``plain_when_empty`` keyword dropped from `_answer_told`'s
  call -- `test_the_continuation_is_asked_plainly_exactly_when_its_recall_shows_nothing` fails);
* a v2 turn whose recall shows entries asked differently from v1, byte for byte;
* the change leaking to an ordinary chat turn, to the flag off, or to v1 (``True``);
* the stored memory differing from the flag off's;
* chat.py not passing v2 to the `Mind`, or not naming it in its artefacts.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

import eval_answer_tells as A  # noqa: E402
from eval_self import StubEncoder, StubReader  # noqa: E402
from jepa.mind.bridge import (MEMORY_HEADER, NO_MEMORIES, TextBridge, build_chat_messages, chat_system,  # noqa: E402
                              plain_chat_system)
from jepa.mind.memory import LatentMemory  # noqa: E402
from jepa.mind.system import (ANSWER_TELLS_ON, ANSWER_TELLS_V2, ANSWER_TELLS_V2_MUTANT, CHAT, TELL,  # noqa: E402
                              Mind, answer_tells_setting)

MODEL = "stub/instruct"
REPLY = "Here is the backup script."
ASKED = "Sure. Where should the backups go, and how often do you want it to run?"
HISTORY = [("can you write me a bash script that backs up my notes folder", ASKED)]
TOLD = "external drive mounted at /mnt/archive, every night at 2am"
EARLIER = "My notes folder is in my home directory."


class Recorder:
    """A bridge over a function that keeps every call's messages and says `REPLY`."""

    def __init__(self):
        self.calls: list[list[dict]] = []

        def generate(messages):
            self.calls.append(messages)
            return REPLY

        self.bridge = TextBridge(model_id=MODEL, generate_fn=generate)


def make(answer_tells=False, *, gate=False, cls=Mind, **kw) -> tuple[Mind, Recorder]:
    rec = Recorder()
    enc = StubEncoder()
    memory = LatentMemory(enc.d_key, encoder_id=enc.encoder_id, worth=A.StubGate() if gate else None)
    return cls(enc, StubReader(), memory, bridge=rec.bridge, answer_tells=answer_tells, **kw), rec


def turn(mind: Mind, text: str, *, history=(), stream=False):
    shown: list[str] = []
    got = mind.turn_detail(text, history=list(history), assistant=True, **({"stream": shown.append} if stream else {}))
    return (*got, shown)


def plain_messages(text: str, history) -> list[dict]:
    return build_chat_messages(text, [], history, model_name=MODEL, plain_when_empty=True)


# ----- the setting ------------------------------------------------------------------------------------

def test_v2_is_its_own_setting_and_true_stays_v1():
    assert [answer_tells_setting(v) for v in (True, "on", "v2", "v2-mutant")] == [
        ANSWER_TELLS_ON, ANSWER_TELLS_ON, ANSWER_TELLS_V2, ANSWER_TELLS_V2_MUTANT]
    for bad in ("V2", "v3", "v2_mutant"):
        with pytest.raises(ValueError):
            answer_tells_setting(bad)
    assert make("v2")[0].stats()["answer_tells"] == ANSWER_TELLS_V2
    with pytest.raises(ValueError, match="needs a bridge"):
        enc = StubEncoder()
        Mind(enc, StubReader(), LatentMemory(enc.d_key, encoder_id=enc.encoder_id), answer_tells="v2")


# ----- the one change ----------------------------------------------------------------------------------

def test_the_continuation_is_asked_plainly_exactly_when_its_recall_shows_nothing():
    """A single told fact on a fresh memory: once its own entry is left out the recall is empty, and v2
    asks the identity line alone with the history and the message -- where v1 asked the memory framing
    over "Memories: none." (A43 test: 9 recitals). With an earlier entry recalled it is v1's prompt."""
    v1, rec1 = make(True)
    v2, rec2 = make("v2")
    for mind in (v1, v2):
        reply, answers, routes, _ = turn(mind, TOLD, history=HISTORY)
        assert (reply, routes) == (f"Noted. {REPLY}", [TELL, CHAT])
        assert answers[0].recalled == []
    (old,), (new,) = rec1.calls, rec2.calls
    assert new == plain_messages(TOLD, HISTORY)
    assert new[0] == {"role": "system", "content": plain_chat_system(MODEL)}
    assert MEMORY_HEADER not in new[0]["content"] and NO_MEMORIES not in new[0]["content"]
    assert old[0]["content"].startswith(chat_system(MODEL, long_answers=False)) and NO_MEMORIES in old[0]["content"]
    # The turns and the message are v1's, the system message alone differs.
    assert new[1:] == old[1:]
    assert v2.last_turn["answer_tells"]["plain"] is True and "plain" not in v1.last_turn["answer_tells"]
    assert rec2.bridge.n_plain == 1 and rec1.bridge.n_plain == 0


def test_a_continuation_whose_recall_shows_an_entry_is_asked_as_v1_asks_it():
    """Byte for byte: the same turns through v1 and v2, and every chat call the same where v2's recall
    showed an entry -- which it must have done on the second told turn, or this proves nothing."""
    minds = {s: make(s) for s in (True, "v2")}
    for mind, _ in minds.values():
        turn(mind, EARLIER)
        _, answers, _, _ = turn(mind, "My notes folder holds my recipes.", history=HISTORY)
        assert answers[0].recalled, "the second turn's continuation recalled nothing"
    (_, rec1), (v2, rec2) = minds[True], minds["v2"]
    assert rec1.calls[-1] == rec2.calls[-1]
    assert MEMORY_HEADER in rec2.calls[-1][0]["content"]
    assert v2.last_turn["answer_tells"]["plain"] is False


def test_the_v2_mutant_is_plain_where_v2_is_and_has_no_history():
    mind, rec = make("v2-mutant")
    reply, _, _, _ = turn(mind, TOLD, history=HISTORY)
    (messages,) = rec.calls
    assert reply == f"Noted. {REPLY}" and messages == plain_messages(TOLD, ())
    assert mind.last_turn["answer_tells"]["history"] == 0 and mind.last_turn["answer_tells"]["plain"] is True


def test_streamed_the_acknowledgement_still_comes_first():
    mind, _ = make("v2")
    reply, _, _, shown = turn(mind, TOLD, history=HISTORY, stream=True)
    assert shown[:2] == ["Noted.", " "] and "".join(shown) == reply == f"Noted. {REPLY}"


# ----- what must not change ------------------------------------------------------------------------------

@pytest.mark.parametrize("whole_turn", [False, "v1.1"])
@pytest.mark.parametrize("stream", [False, True])
def test_an_ordinary_chat_turn_keeps_the_memory_prompt(whole_turn, stream):
    """A turn the product chats -- with nothing recalled, the very case v2 asks plainly on a continuation --
    is asked exactly as with the flag off and as under v1: the bridge's own prompt, "Memories: none."
    included, and no plain prompt counted."""
    texts = ["hello", "Write a poem about the sea.", "My sister lives in Oslo. Write her a birthday poem.",
             "I have 24 cupcakes and want to put them in boxes of 6. How many boxes do I need?"]
    got = {}
    for setting in (False, True, "v2"):
        mind, rec = make(setting, whole_turn=whole_turn)
        replies = []
        for text in texts:
            reply, answers, routes, shown = turn(mind, text, history=HISTORY, stream=stream)
            replies.append((reply, [a.text for a in answers], routes, shown))
            assert "answer_tells" not in mind.last_turn, (setting, text)
        got[setting] = (replies, rec.calls)
        assert rec.bridge.n_plain == 0, setting
    assert got[False] == got[True] == got["v2"]
    assert any(NO_MEMORIES in call[0]["content"] for call in got["v2"][1])


def test_off_a_told_turn_calls_no_model_and_the_bridge_keyword_is_inert():
    mind, rec = make(False)
    assert turn(mind, TOLD, history=HISTORY, stream=True)[:3] == ("Noted.", [], [TELL]) and rec.calls == []
    # The keyword off is the call as it was; on, it asks plainly only a turn with nothing to show.
    bridge = Recorder()
    bridge.bridge.chat_many(["hi"], [[]], [()])
    bridge.bridge.chat_many(["hi"], [[]], [()], plain_when_empty=False)
    bridge.bridge.chat_many(["hi"], [[("My sister lives in Oslo.", 1)]], [()], plain_when_empty=True)
    bridge.bridge.chat_many(["hi"], [[]], [()], plain_when_empty=True)
    first, off, shown, plain = bridge.calls
    assert first == off == build_chat_messages("hi", [], (), model_name=MODEL)
    assert shown == build_chat_messages("hi", [("My sister lives in Oslo.", 1)], (), model_name=MODEL)
    assert plain == plain_messages("hi", ()) and bridge.bridge.n_plain == 1


def test_the_stored_memory_is_the_flag_offs_under_v2():
    turns = ["My sister lives in Oslo.", "My dog is called Pim. Write a haiku about him.", "hello",
             "My sister lives in Oslo.", "My boss is called Ana.", "/sleep", "Where does my sister live?",
             "My sister moved to Lisbon."]
    arms = {"off": make(False, gate=True)[0], "v2": make("v2", gate=True)[0],
            "mutant": make("v2", gate=True, cls=A.TouchingContinuation)[0]}
    digests: dict = {arm: [] for arm in arms}
    with tempfile.TemporaryDirectory() as tmp:
        for arm, mind in arms.items():
            for text in turns:
                if text == "/sleep":
                    mind.sleep()
                else:
                    mind.turn_detail(text, history=HISTORY, assistant=True)
                digests[arm].append(A.memory_digest(mind.memory, Path(tmp)))
    assert digests["v2"] == digests["off"] and digests["mutant"] != digests["off"]
    assert arms["v2"].bridge.n_plain > 0


# ----- chat.py --answer-tells v2 ----------------------------------------------------------------------------

from test_chat_answer_tells import BRIDGE, PHRASE, Chat  # noqa: E402


@pytest.fixture
def chat(tmp_path, monkeypatch) -> Chat:
    return Chat(tmp_path, monkeypatch)


def test_chat_answer_tells_v2_reaches_the_mind_and_is_named_in_the_artefacts(chat):
    report, text, given = chat("--answer-tells", "v2", *BRIDGE, name="v2")
    assert given["answer_tells"] == ANSWER_TELLS_V2 and chat.mind.answer_tells == ANSWER_TELLS_V2
    assert report["config"]["answer_tells"] == ANSWER_TELLS_V2 and "(A43 v2" in text
    told = report["transcript"][1]
    assert told["answer_tells"]["setting"] == ANSWER_TELLS_V2 and "plain" in told["answer_tells"]
    # v1 is what it was: the flag alone, or named.
    report, text, given = chat("--answer-tells", "v1", *BRIDGE, name="v1")
    assert given["answer_tells"] is True and report["config"]["answer_tells"] is True
    assert PHRASE in text and "(A43 v2" not in text


def test_chat_refuses_an_unknown_answer_tells_version(chat, capsys):
    with pytest.raises(SystemExit) as refused:
        chat("--answer-tells", "v3", *BRIDGE)
    assert refused.value.code == 2 and "invalid choice" in capsys.readouterr().err
