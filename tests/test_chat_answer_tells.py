"""`scripts/chat.py --answer-tells`: row A43 in the chat script (`docs/plan/endgame.md`, "A43, pre-registered
2026-10-02 before any code").

Numpy only. `chat.main` runs end to end with `Mind.load` stood in by a `Mind` of stubs built with the
``answer_tells`` it was given, so the constructor's own checks run on it, and with the two imports `main`
makes for its header -- torch's thread count and transformers' progress bar -- stood in, as in
`tests/test_chat_self_flags.py`. The bridge records every chat call's messages.

What each test would catch, and the mutant of `scripts/chat.py` it was run against:

* the flag let through where it reads nothing or changes the turn: no model that converses, no
  assistant route, beside --clarify, --tools or --answerer bridge (mutants: each ``ap.error`` removed in
  turn);
* the flag not reaching the `Mind`, or a default run calling ``Mind.load`` with a key it never passed
  (mutants: the kwarg dropped; passed as ``args.answer_tells`` whatever its value);
* the artefacts not naming it when on, or naming it when off (mutants: the header entry removed; the
  metrics config's carry-over removed; the per-turn record written at every setting);
* the acknowledgement in the chat window, or the answered tell turn left out of it (mutants: the window
  rule's ``continuation`` replaced by the reply; the A43 branch removed);
* the continuation's first byte not recorded on a streamed turn (mutant: ``past`` returning None).

Run 2026-10-02 against those 13 mutants in a sandbox copy: all caught.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_self import StubEncoder, StubReader  # noqa: E402
from jepa.mind.bridge import TextBridge  # noqa: E402
from jepa.mind.memory import LatentMemory  # noqa: E402
from jepa.mind.system import ANSWER_TELLS_ON, Mind  # noqa: E402


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


CH = _script("chat")
BRIDGE = ("--bridge-lm", "fake/instruct")
REPLY = "Here is a reply."
ASK_FOR_SCRIPT = "can you write me a bash script that backs up my notes folder"
TOLD = "external drive mounted at /mnt/archive, every night at 2am"
FOLLOW_UP = "can you make it email me when it fails"
PHRASE = "a told turn answered after its acknowledgement (A43)"


class Chat:
    """`chat.main` over a request, a told answer and a follow-up request, with `Mind.load` stood in."""

    def __init__(self, tmp_path: Path, monkeypatch):
        torch = SimpleNamespace(get_num_threads=lambda: 1, set_num_threads=lambda n: None,
                                cuda=SimpleNamespace(is_available=lambda: False))
        utils = ModuleType("transformers.utils")
        utils.logging = SimpleNamespace(disable_progress_bar=lambda: None)
        monkeypatch.setitem(sys.modules, "torch", torch)
        monkeypatch.setitem(sys.modules, "transformers", ModuleType("transformers"))
        monkeypatch.setitem(sys.modules, "transformers.utils", utils)
        self.loads: list[dict] = []
        self.calls: list[list[dict]] = []
        self.mind: Mind | None = None
        self.tmp = tmp_path
        self.script = tmp_path / "turns.txt"
        self.script.write_text(f"{ASK_FOR_SCRIPT}\n{TOLD}\n{FOLLOW_UP}\n", encoding="utf-8")

        def generate(messages):
            self.calls.append(messages)
            return REPLY

        def load(cls, checkpoint, **kwargs):
            self.loads.append(kwargs)
            enc = StubEncoder()
            bridge = TextBridge(model_id="fake/instruct", generate_fn=generate)
            self.mind = Mind(enc, StubReader(), LatentMemory(enc.d_key, encoder_id=enc.encoder_id), bridge=bridge,
                             **{k: v for k, v in kwargs.items() if k == "answer_tells"})
            return self.mind

        monkeypatch.setattr(Mind, "load", classmethod(load))

    def __call__(self, *argv: str, name: str = "run") -> tuple[dict, str, dict]:
        metrics, transcript = self.tmp / f"{name}.json", self.tmp / f"{name}.md"
        code = CH.main(["--checkpoint", "stub.pt", "--script", str(self.script), "--metrics", str(metrics),
                        "--transcript", str(transcript), "--quiet", *argv])
        assert code == 0
        return (json.loads(metrics.read_text(encoding="utf-8")), transcript.read_text(encoding="utf-8"),
                self.loads[-1])


@pytest.fixture
def chat(tmp_path, monkeypatch) -> Chat:
    return Chat(tmp_path, monkeypatch)


@pytest.mark.parametrize("argv, why", [
    (("--answer-tells",), "--answer-tells answers a told turn on the chat route: it needs a model that converses"),
    (("--answer-tells", *BRIDGE, "--no-assistant"), "--answer-tells answers a told turn on the assistant's chat route"),
    (("--answer-tells", *BRIDGE, "--clarify"), "--answer-tells and --clarify are not measured together"),
    (("--answer-tells", *BRIDGE, "--tools"), "drop --tools"),
    (("--answer-tells", "--answerer", "bridge"), "--answer-tells was measured with --answerer reader"),
])
def test_refused_before_the_load_where_it_reads_nothing_or_changes_the_turn(chat, capsys, argv, why):
    with pytest.raises(SystemExit) as refused:
        chat(*argv)
    assert refused.value.code == 2 and why in capsys.readouterr().err
    assert chat.loads == []


def test_off_it_is_neither_passed_nor_recorded_and_a_told_turn_stays_out_of_the_window(chat):
    report, text, given = chat(*BRIDGE)
    assert "answer_tells" not in given and chat.mind.answer_tells == "off"
    assert "answer_tells" not in report["config"] and "A43" not in text
    assert all("answer_tells" not in t for t in report["transcript"])
    told = report["transcript"][1]
    assert (told["reply"], told["route"]) == ("Noted.", "tell")
    # The follow-up's window holds the request's exchange and not the told turn (2026-09-28).
    window = [m["content"] for m in chat.calls[-1] if m["role"] in ("user", "assistant")]
    assert window == [ASK_FOR_SCRIPT, REPLY, FOLLOW_UP]


def test_on_the_told_turn_is_answered_recorded_and_kept_in_the_window_without_its_acknowledgement(chat):
    report, text, given = chat("--answer-tells", *BRIDGE)
    assert given["answer_tells"] is True and chat.mind.answer_tells == ANSWER_TELLS_ON
    assert report["config"]["answer_tells"] is True and PHRASE in text
    first, told, last = report["transcript"]
    assert told["reply"] == f"Noted. {REPLY}" and told["route"] == "mixed" and told["kind"] == "question"
    assert told["answer_tells"]["ack"] == "Noted." and told["answer_tells"]["continuation"] == REPLY
    assert first["answer_tells"] is None and last["answer_tells"] is None
    # The window keeps what the model said to the told turn, never "Noted.".
    window = [m["content"] for m in chat.calls[-1] if m["role"] in ("user", "assistant")]
    assert window == [ASK_FOR_SCRIPT, REPLY, TOLD, REPLY, FOLLOW_UP]
    assert not any(str(c).startswith("Noted.") for c in window)


def test_streamed_the_acknowledgement_is_printed_first_and_the_continuations_first_byte_is_recorded(chat, capsys):
    report, _, _ = chat("--answer-tells", "--stream", *BRIDGE)
    out = capsys.readouterr().out
    assert f"Noted. {REPLY}" in out
    told = report["transcript"][1]
    assert told["streamed"] is True and told["first_byte_s"] is not None
    first = told["answer_tells"]["continuation_first_s"]
    assert first is not None and first >= told["first_byte_s"]


def test_the_stream_sink_finds_the_byte_past_a_length():
    sink = CH.StreamOut(write=lambda piece: None)
    sink.begin(0.0)
    assert sink.past(0) is None
    for piece in ("Noted.", " ", "Here", " is"):
        sink(piece)
    times = [t for t, _ in sink.marks]
    assert [n for _, n in sink.marks] == [6, 7, 11, 14]
    assert sink.past(len("Noted.") + 1) == times[2] and sink.past(100) is None and sink.past(0) == times[0]
