"""`scripts/chat.py --trace`: row A55's trace (design §5.1) in the chat script.

Numpy only. `chat.main` runs end to end with `Mind.load` stood in by a `Mind` of `test_mind_paste`'s stubs, built with
the ``trace`` it was given, and with the imports `main` makes for its header stood in, as in
`tests/test_chat_told_text.py`.

What each test would catch, and the mutant of `scripts/chat.py` it was run against:

* the flag not reaching the `Mind`, or a default run calling ``Mind.load`` with a key it never passed (mutants: the
  kwarg dropped; passed whatever its value);
* the artefacts not carrying the trace when on, or carrying it (or naming the flag) when off (mutants: the turn
  record's trace removed; the metrics transcript's carry-over removed; the config entry always added);
* the flag changing any prompt, reply, route, write or ask of the conversation.

Run 2026-10-07 in a sandbox copy against those four mutants: all caught.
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_mind_paste import TagReader, TopicEncoder  # noqa: E402

from jepa.mind.bridge import TextBridge  # noqa: E402
from jepa.mind.memory import LatentMemory  # noqa: E402
from jepa.mind.system import Mind  # noqa: E402


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


CH = _script("chat")
BRIDGE = ("--bridge-lm", "fake/instruct", "--assistant", "--self-memory")
SCRIPT = ["My sister lives in Oslo.", "My PIN is 4071.", "Where does my sister live?", "hello there",
          "Write me a short poem about my sister.", "My dog is called Rex. Where does my sister live?"]


class Chat:
    """`chat.main` with `Mind.load` stood in; ``loads`` keeps every load's kwargs, ``calls`` every chat call."""

    def __init__(self, tmp_path: Path, monkeypatch):
        torch = SimpleNamespace(get_num_threads=lambda: 1, set_num_threads=lambda n: None,
                                cuda=SimpleNamespace(is_available=lambda: False))
        utils = ModuleType("transformers.utils")
        utils.logging = SimpleNamespace(disable_progress_bar=lambda: None)
        monkeypatch.setitem(sys.modules, "torch", torch)
        monkeypatch.setitem(sys.modules, "transformers", ModuleType("transformers"))
        monkeypatch.setitem(sys.modules, "transformers.utils", utils)
        self.loads: list[dict] = []
        self.calls: list = []
        self.mind: Mind | None = None
        self.tmp = tmp_path

        def generate(messages):
            self.calls.append(messages)
            return "Here is a reply."

        def load(cls, checkpoint, **kwargs):
            self.loads.append(kwargs)
            enc = TopicEncoder()
            self.mind = Mind(enc, TagReader(enc), LatentMemory(enc.d_key, encoder_id=enc.encoder_id),
                             bridge=TextBridge(model_id="fake/instruct", generate_fn=generate),
                             **{k: v for k, v in kwargs.items() if k in ("trace", "self_memory")})
            return self.mind

        monkeypatch.setattr(Mind, "load", classmethod(load))

    def __call__(self, *argv: str, name: str = "run") -> tuple[dict, dict]:
        script, metrics, transcript = self.tmp / f"{name}.txt", self.tmp / f"{name}.json", self.tmp / f"{name}.md"
        script.write_text("".join(f"{line}\n" for line in SCRIPT), encoding="utf-8")
        code = CH.main(["--checkpoint", "stub.pt", "--script", str(script), "--metrics", str(metrics),
                        "--transcript", str(transcript), "--quiet", *argv])
        assert code == 0
        return json.loads(metrics.read_text(encoding="utf-8")), self.loads[-1]


@pytest.fixture
def chat(tmp_path, monkeypatch) -> Chat:
    return Chat(tmp_path, monkeypatch)


def test_on_every_turn_carries_its_trace(chat):
    report, given = chat("--trace", *BRIDGE)
    assert given["trace"] is True and chat.mind.trace is True and report["config"]["trace"] is True
    turns = report["transcript"]
    assert len(turns) == len(SCRIPT) and all(isinstance(t.get("trace"), dict) for t in turns)
    for t, line in zip(turns, SCRIPT):
        assert len(t["trace"]["answers"]) == len(t["asks"]) and t["trace"]["pieces"]
        assert " ".join(p["words"] for p in t["trace"]["pieces"]) == line
    last = turns[-1]["trace"]
    assert [p["route"] for p in last["pieces"]] == ["tell", "ask"] and last["pieces"][1]["answer"] == 0
    assert any(w["store"] == "told" for t in turns for w in t["trace"]["writes"])
    assert any(w["store"] == "self" for t in turns for w in t["trace"]["writes"])


def test_off_nothing_is_passed_or_recorded(chat):
    report, given = chat(*BRIDGE)
    assert "trace" not in given and chat.mind.trace is False
    assert "trace" not in report["config"] and all("trace" not in t for t in report["transcript"])


def test_the_same_script_on_and_off_is_the_same_conversation(chat):
    off, _ = chat(*BRIDGE, name="off")
    calls_off, chat.calls[:] = list(chat.calls), []
    on, _ = chat("--trace", *BRIDGE, name="on")
    assert chat.calls == calls_off and calls_off
    keys = ("input", "reply", "route", "writes", "asks", "ack")
    assert [{k: t.get(k) for k in keys} for t in on["transcript"]] == [{k: t.get(k) for k in keys}
                                                                       for t in off["transcript"]]
