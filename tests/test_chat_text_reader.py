"""`scripts/chat.py --reader text`: decision 46's text reader in the chat script (row A54-build).

Numpy only. `chat.main` runs end to end with `Mind.load` stood in by a `Mind` of `test_mind_paste`'s stubs, built
with the decision 46 settings it was given -- the text reader a stub that answers what the latent stub answers and
keeps every input -- and with the imports `main` makes for its header stood in, as in `tests/test_chat_told_text.py`.

What each test would catch:

* the flags not reaching `Mind.load`, or a default run passing any of them;
* the header, the metrics or the transcript not naming the reader form at either setting, an ask's record without
  what the text reader read at ``text``, or with it at ``latents``;
* the text reader moving any prompt, reply, route or write of the conversation (its answers are the latent stub's);
* a setting refused beside the text reader, or a text flag without it, getting as far as the load.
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
BRIDGE = ("--bridge-lm", "fake/instruct")
SCRIPT = ["My sister lives in Oslo.", "Where does my sister live?", "hello there", "My wifi password is Quokka.",
          "What is my wifi password?"]
TEXT_KEYS = ("reader_form", "text_checkpoint", "text_reads", "checks_read")


class WordStub:
    """The text reader: it answers what `TagReader` answers, and keeps the words it was handed."""

    def __init__(self) -> None:
        self.inputs: list = []

    def answer(self, question, memories, *, max_new_tokens: int = 24) -> str:
        assert all(isinstance(m, str) for m in memories)
        self.inputs.append((question, list(memories)))
        return "a span"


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
        self.checkpoint = tmp_path / "t17.pt"
        self.checkpoint.write_bytes(b"a stand-in for T17's checkpoint")

        def generate(messages):
            self.calls.append(messages)
            return "Here is a reply."

        def load(cls, checkpoint, **kwargs):
            self.loads.append(kwargs)
            enc = TopicEncoder()
            text = {k: kwargs[k] for k in ("reader_form", "text_reads", "checks_read") if k in kwargs}
            if text:
                text["text_reader"] = WordStub()
            self.mind = Mind(enc, TagReader(enc), LatentMemory(enc.d_key, encoder_id=enc.encoder_id),
                             bridge=TextBridge(model_id="fake/instruct", generate_fn=generate),
                             **{k: v for k, v in kwargs.items() if k == "keep_told_text"}, **text)
            return self.mind

        monkeypatch.setattr(Mind, "load", classmethod(load))

    def __call__(self, *argv: str, name: str = "run") -> tuple[dict, str, dict]:
        script, metrics, transcript = self.tmp / f"{name}.txt", self.tmp / f"{name}.json", self.tmp / f"{name}.md"
        script.write_text("".join(f"{line}\n" for line in SCRIPT), encoding="utf-8")
        code = CH.main(["--checkpoint", "stub.pt", "--script", str(script), "--metrics", str(metrics),
                        "--transcript", str(transcript), "--memory", str(self.tmp / f"{name}.npz"), "--quiet", *argv])
        assert code == 0
        return json.loads(metrics.read_text(encoding="utf-8")), transcript.read_text(encoding="utf-8"), self.loads[-1]


@pytest.fixture
def chat(tmp_path, monkeypatch) -> Chat:
    return Chat(tmp_path, monkeypatch)


def _text(chat: Chat) -> tuple:
    return ("--reader", "text", "--text-checkpoint", str(chat.checkpoint), "--keep-told-text", "--cpu-weights",
            "float32", *BRIDGE)


def test_text_reaches_the_load_and_every_artefact_names_it_and_the_words_read(chat):
    report, text, given = chat(*_text(chat))
    assert {k: given[k] for k in TEXT_KEYS} == {"reader_form": "text", "text_checkpoint": str(chat.checkpoint),
                                                "text_reads": "after-fetch", "checks_read": "words"}
    assert report["config"]["reader"]["form"] == "text" and len(report["config"]["text_checkpoint"]["sha256"]) == 64
    assert "read by the text reader" in text and "decision 46" in text
    asks = [a for t in report["transcript"] for a in t.get("asks") or () if a["route"] == "ask"]
    assert asks and all(a["text_read"]["words"] for a in asks if a["n_recalled"])
    assert chat.mind.text_reader.inputs and chat.mind.text_reader.inputs[0][1] == ["My sister lives in Oslo."]


def test_latents_passes_nothing_new_and_writes_the_artefacts_it_wrote(chat):
    """Absent means the latent reader read: a latents run's metrics and transcript carry nothing of decision 46, so
    the off-path byte-identity guards (`tests/test_a38_step8.py`, `test_a38_step9.py`) read the bytes they read."""
    report, text, given = chat(*BRIDGE)
    assert not set(TEXT_KEYS) & set(given)
    assert not {"reader", "text_checkpoint"} & set(report["config"]) and "decision 46" not in text
    assert not any("text_read" in a for t in report["transcript"] for a in t.get("asks") or ())


def test_the_text_reader_moves_no_prompt_reply_route_or_write(chat):
    off, _, _ = chat("--keep-told-text", *BRIDGE, name="off")
    calls_off, chat.calls[:] = list(chat.calls), []
    on, _, _ = chat(*_text(chat), name="on")
    assert chat.calls == calls_off and calls_off
    keys = ("input", "reply", "route", "writes")
    assert [{k: t.get(k) for k in keys} for t in on["transcript"]] == [{k: t.get(k) for k in keys}
                                                                       for t in off["transcript"]]


@pytest.mark.parametrize("extra, why", [
    (("--reader", "text", "--keep-told-text", "--cpu-weights", "float32"), "--text-checkpoint"),
    (("--reader", "text", "--text-checkpoint", "t.pt", "--cpu-weights", "float32"), "--keep-told-text"),
    (("--reader", "text", "--text-checkpoint", "t.pt", "--keep-told-text"), "--cpu-weights float32"),
    (("--reader", "text", "--text-checkpoint", "t.pt", "--keep-told-text", "--cpu-weights", "float32", "--answerer",
      "bridge"), "--answerer bridge"),
    (("--reader", "text", "--text-checkpoint", "t.pt", "--keep-told-text", "--cpu-weights", "float32", "--compose"),
     "--compose"),
    (("--reader", "text", "--text-checkpoint", "t.pt", "--keep-told-text", "--cpu-weights", "float32", "--clarify",
      *BRIDGE), "--clarify"),
    (("--reader", "text", "--text-checkpoint", "t.pt", "--keep-told-text", "--cpu-weights", "float32", "--tools",
      *BRIDGE), "--tools"),
    (("--text-reads", "own"), "only at --reader text"),
    (("--text-checkpoint", "t.pt"), "only at --reader text"),
    (("--checks-read", "reconstructions"), "only at --reader text"),
])
def test_every_refusal_stops_before_the_load(chat, capsys, extra, why):
    with pytest.raises(SystemExit):
        chat(*extra)
    assert chat.loads == [] and why in capsys.readouterr().err
