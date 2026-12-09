"""Row A39: a chat reply streamed as it is made, through the bridge, `Mind.turn_detail` and
`scripts/chat.py`, with a fake generate_fn that yields pieces.

What each test would catch: a stream that shows one thing and records another, a first piece that
waits for the whole reply (mutant M2's shape), a streamed reply re-trimmed after it was shown, a
clock left running on a streamed turn, and a stream sink that changes anything when it is absent.
"""
from __future__ import annotations

import importlib.util
import io
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from jepa.mind.bridge import CUT_MARK, CUT_TOKENS, TextBridge  # noqa: E402
from jepa.mind.memory import LatentMemory  # noqa: E402
from jepa.mind.system import ASK, CHAT, TELL, Mind  # noqa: E402
from jepa.mind.types import Encoded  # noqa: E402


def words(text: str) -> int:
    return len(str(text).split())


def pieces(*parts, log=None):
    """A generate_fn whose reply arrives in ``parts``, logging when each is produced."""
    def generate(messages):
        def gen():
            for p in parts:
                if log is not None:
                    log.append(("made", p))
                yield p
            if log is not None:
                log.append(("done", None))
        return gen()
    return generate


def test_the_sink_gets_the_reply_piece_by_piece_before_it_is_finished():
    log: list = []
    bridge = TextBridge(generate_fn=pieces("\n  Hello", " there", ",\n", " friend.  \n", log=log))
    got = bridge.chat("hi", [], stream=lambda p: log.append(("shown", p)))
    assert got.text == "Hello there,\n friend." and got.cut is None
    shown = [p for kind, p in log if kind == "shown"]
    assert "".join(shown) == got.text, "what was shown is not what was recorded"
    # The first piece is on screen before the generator has made the second: streamed, not buffered.
    assert log.index(("shown", "Hello")) < log.index(("made", " there"))
    assert log[-1] == ("done", None)


def test_a_streamed_cut_is_marked_and_never_trimmed():
    reply = "One sentence here. And a second that runs on and on"
    bridge = TextBridge(generate_fn=pieces(*[w + " " for w in reply.split()]), count_tokens=words,
                        max_new_tokens=8)
    shown: list[str] = []
    got = bridge.chat("go on", [], stream=shown.append)
    assert got.cut == CUT_TOKENS and not got.trimmed
    assert got.text == f"{reply} {CUT_MARK}" and "".join(shown) == got.text
    # Buffered, the same reply is trimmed to its sentence, as before the row.
    buffered = TextBridge(generate_fn=lambda m: reply, count_tokens=words, max_new_tokens=8)
    assert buffered.chat("go on", []).text == "One sentence here."


def test_no_clock_on_a_streamed_turn_and_the_clock_is_back_after_it():
    seen: list = []
    bridge = TextBridge(generate_fn=lambda m: seen.append(bridge.max_seconds) or "Fine.", max_seconds=1.8)
    bridge.chat("hi", [], stream=lambda p: None)
    bridge.chat("hi", [])
    assert seen == [None, 1.8] and bridge.max_seconds == 1.8


def test_a_stream_is_one_turn():
    bridge = TextBridge(generate_fn=lambda m: "x")
    with pytest.raises(ValueError):
        bridge.chat_many(["a", "b"], [[], []], stream=lambda p: None)


def test_a_loaded_model_streams_what_it_would_have_said_buffered():
    """The real path (`TextBridge._stream_hf`): transformers' streamer in a thread, on the smallest
    cached instruct model. Greedy, so the streamed reply must be the buffered one."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    model = "HuggingFaceTB/SmolLM2-135M-Instruct"
    try:
        bridge = TextBridge.load(model, "cpu", max_new_tokens=12)
    except Exception as exc:  # not cached here
        pytest.skip(f"{model} is not available: {exc}")
    # Without a chat budget (today's prompt) and with one (the long-answer prompt the relay's chat
    # verb runs): a stream changes when the reply is shown, never what it is.
    for budget in (None, 12):
        bridge.chat_max_new_tokens = budget
        buffered = bridge.chat("Name three colours.", [])
        shown: list[str] = []
        streamed = bridge.chat("Name three colours.", [], stream=shown.append)
        assert streamed.raw_text == buffered.raw_text and len(shown) > 1, budget
        assert "".join(shown) == streamed.text, budget
    assert streamed.cut == buffered.cut and streamed.new_tokens == buffered.new_tokens
    if streamed.cut == CUT_TOKENS:
        assert streamed.text.endswith(CUT_MARK) and not streamed.trimmed


# ----- through Mind.turn_detail -----------------------------------------------------------------

class HashEncoder:
    d_key, K, d_lat = 16, 2, 8
    encoder_id = "hash-stream/1"

    def encode(self, texts, *, as_query: bool = False):
        out = []
        for text in texts:
            rng = np.random.default_rng(abs(hash(("k", text))) % 2 ** 32)
            key = rng.normal(size=self.d_key).astype(np.float32)
            out.append(Encoded(key=key / np.linalg.norm(key),
                               latents=rng.normal(size=(self.K, self.d_lat)).astype(np.float16)))
        return out


class SpanReader:
    def answer(self, question, memories, *, max_new_tokens: int = 24) -> str:
        return "Oslo"

    def reconstruct(self, latents, *, max_new_tokens: int = 48) -> str:
        return "a memory"


def make_mind(generate) -> Mind:
    enc = HashEncoder()
    bridge = TextBridge(generate_fn=generate)
    return Mind(enc, SpanReader(), LatentMemory(enc.d_key, encoder_id=enc.encoder_id), bridge=bridge,
                recall_min_sim=-1.0)


def test_turn_detail_streams_exactly_the_reply_on_a_mixed_turn_and_nothing_on_a_tell():
    mind = make_mind(pieces("Here", " is a", " poem."))
    shown: list[str] = []
    reply, _, routes = mind.turn_detail("My sister lives in Oslo.", assistant=True, stream=shown.append)
    assert routes == [TELL] and shown == [] and reply
    reply, answers, routes = mind.turn_detail("Where does my sister live? Write me a poem.", assistant=True,
                                              stream=shown.append)
    assert routes == [ASK, CHAT]
    assert reply == "Oslo Here is a poem." and "".join(shown) == reply


def test_without_a_sink_the_bridge_is_called_as_before():
    """None means no ``stream`` keyword at all, so a bridge that has never heard of one still works."""
    calls: list = []

    class OldBridge(TextBridge):
        def chat_many(self, texts, entries, histories=None, *, toolbox=None):
            calls.append(texts)
            return super().chat_many(texts, entries, histories, toolbox=toolbox)

    enc = HashEncoder()
    mind = Mind(enc, SpanReader(), LatentMemory(enc.d_key, encoder_id=enc.encoder_id),
                bridge=OldBridge(generate_fn=lambda m: "Sure."), recall_min_sim=-1.0)
    assert mind.turn_detail("Write me a poem.", assistant=True)[0] == "Sure." and calls == [["Write me a poem."]]


# ----- scripts/chat.py ---------------------------------------------------------------------------

def chat_script():
    spec = importlib.util.spec_from_file_location("chat", ROOT / "scripts" / "chat.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["chat"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_stream_out_writes_each_piece_and_times_the_first():
    CH = chat_script()
    buf = io.StringIO()
    out = CH.StreamOut(write=buf.write)
    t0 = time.time()
    out.begin(t0)
    assert out.first_s is None and out.n == 0
    out("")
    assert out.first_s is None, "an empty piece is not a first byte"
    out("Hel")
    out("lo")
    assert buf.getvalue() == "Hello" and out.n == 5 and 0.0 <= out.first_s < 5.0


def test_the_a39_block_reads_first_bytes_on_chat_turns_and_whole_turns_elsewhere():
    CH = chat_script()
    turns = [{"route": CHAT, "seconds": 9.0, "first_byte_s": 0.4, "bridge_hit_tokens": 0, "bridge_hit_time": 0},
             {"route": CHAT, "seconds": 4.0, "first_byte_s": 3.5, "bridge_hit_tokens": 1, "bridge_hit_time": 0},
             {"route": ASK, "seconds": 1.2}, {"route": TELL, "seconds": 0.1}]
    got = CH.a39_report(turns, {"stream": True, "peak_gpu_mb": 5000.0})
    assert got["first_byte_max_s"] == 3.5 and got["first_byte_ok"] is False
    assert got["ask_tell_turn_max_s"] == 1.2 and got["ask_tell_ok"] is True
    assert got["chat_total_max_s"] == 9.0 and got["n_chat_cut"] == 1 and got["gpu_ok"] is True
    assert CH.a39_report(turns[:1], {"peak_gpu_mb": 5700.0})["gpu_ok"] is False


def test_chat_py_flags_default_off_and_need_a_model_that_converses():
    CH = chat_script()
    with pytest.raises(SystemExit):
        CH.main(["--checkpoint", "x.pt", "--stream"])
