"""`scripts/chat.py --paste-mode`: row A42 v2's ``/paste`` in the chat script (`docs/plan/endgame.md`, "A42 v2,
pre-registered 2026-10-02 before any code", decision 36).

Numpy only. `chat.main` runs end to end with `Mind.load` stood in by a `Mind` of `test_mind_paste`'s stubs (a
topic encoder, a reader whose reconstruction is marked) built with the ``paste_mode`` it was given, so the
constructor's own checks run on it, and with the two imports `main` makes for its header stood in, as in
`tests/test_chat_answer_tells.py`. The bridge records every chat call's messages.

What each test would catch, and the mutant of `scripts/chat.py` it was run against:

* the flag let through where it reads nothing: no model that converses, no assistant route (mutants: each
  ``ap.error`` removed in turn);
* the flag not reaching the `Mind`, or a default run calling ``Mind.load`` with a key it never passed
  (mutants: the kwarg dropped; passed as ``args.paste_mode`` whatever its value);
* ``/paste`` not reading the block line by line up to ``/end`` -- the lines told one by one, the block cut
  at the first line, ``/end`` kept as a line, a line's own spaces stripped, the prompt the relay waits for
  not printed for each line (mutants: the intercept removed; ``read_paste`` returning after one line; the
  ``/end`` test dropped; ``input`` called without the prompt);
* ``/paste`` changing anything with the flag off (mutant: the intercept's ``args.paste_mode`` check dropped);
* the artefacts not naming it when on, or naming it when off (mutants: the header entry removed; the metrics
  config's carry-over removed; the per-turn record dropped);
* ``/help`` not listing ``/paste`` where it runs, or listing it where it does not (mutant: the help line
  always added).
"""
from __future__ import annotations

import builtins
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

from test_mind_paste import RECON, TagReader, TopicEncoder  # noqa: E402

from jepa.mind.bridge import TextBridge  # noqa: E402
from jepa.mind.memory import LatentMemory  # noqa: E402
from jepa.mind.system import PASTE_MARK, Mind, paste_source  # noqa: E402


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


CH = _script("chat")
BRIDGE = ("--bridge-lm", "fake/instruct")
REPLY = "Here is a reply."
BLOCK = ["Team | Played | Points", "Kestrel Rovers | 14 | 33", "The router password is Quokka!Lantern9."]
QUESTION = "What is my kestrel score?"
SCRIPT = ["/paste", *BLOCK, "/end", QUESTION]
PHRASE = "/paste kept word for word and shown as"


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
        self.calls: list[list[dict]] = []
        self.mind: Mind | None = None
        self.tmp = tmp_path
        self.monkeypatch = monkeypatch

        def generate(messages):
            self.calls.append(messages)
            return REPLY

        def load(cls, checkpoint, **kwargs):
            self.loads.append(kwargs)
            enc = TopicEncoder()
            bridge = TextBridge(model_id="fake/instruct", generate_fn=generate)
            self.mind = Mind(enc, TagReader(enc), LatentMemory(enc.d_key, encoder_id=enc.encoder_id), bridge=bridge,
                             **{k: v for k, v in kwargs.items() if k == "paste_mode"})
            return self.mind

        monkeypatch.setattr(Mind, "load", classmethod(load))

    def __call__(self, *argv: str, lines=SCRIPT, name: str = "run") -> tuple[dict, str, dict]:
        script, metrics, transcript = self.tmp / f"{name}.txt", self.tmp / f"{name}.json", self.tmp / f"{name}.md"
        script.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
        code = CH.main(["--checkpoint", "stub.pt", "--script", str(script), "--metrics", str(metrics),
                        "--transcript", str(transcript), "--quiet", *argv])
        assert code == 0
        return (json.loads(metrics.read_text(encoding="utf-8")), transcript.read_text(encoding="utf-8"),
                self.loads[-1])


@pytest.fixture
def chat(tmp_path, monkeypatch) -> Chat:
    return Chat(tmp_path, monkeypatch)


@pytest.mark.parametrize("argv, why", [
    (("--paste-mode", "verbatim"), "--paste-mode shows a pasted block on the chat route: it needs a model that converses"),
    (("--paste-mode", "document", *BRIDGE, "--no-assistant"), "--paste-mode answers a question that recalls a paste on "
                                                               "the assistant's chat route"),
    (("--paste-mode", "latent", *BRIDGE), "invalid choice"),
])
def test_refused_before_the_load_where_it_reads_nothing(chat, capsys, argv, why):
    with pytest.raises(SystemExit) as refused:
        chat(*argv)
    assert refused.value.code == 2 and why in capsys.readouterr().err
    assert chat.loads == []


@pytest.mark.parametrize("mode", ["verbatim", "document"])
def test_a_paste_from_a_script_is_one_block_kept_word_for_word_and_recorded(chat, mode):
    report, text, given = chat("--paste-mode", mode, *BRIDGE)
    assert given["paste_mode"] == mode and chat.mind.paste_mode == mode
    assert report["config"]["paste_mode"] == mode and f"{PHRASE} {mode} (A42 v2)" in text
    paste, asked = report["transcript"]
    assert paste["input"] == "/paste (3 lines)" and paste["route"] == "paste" and paste["kind"] == "statement"
    record = paste["paste"]
    assert record["text"] == "\n".join(BLOCK) and record["lines"] == 3 and record["closed"] is True
    assert record["units"] == 3 and record["actions"] == {"stored": 3} and record["mode"] == mode
    assert [w["sentence"] for w in paste["writes"]] == [BLOCK[0], "Kestrel Rovers: Played 14, Points 33", BLOCK[2]]
    assert paste["reply"] == f"Kept what you pasted, word for word: 3 entries (paste {record['id']})."
    held = chat.mind.memory.provenance(range(3))
    assert {src for src, _ in held.values()} == {paste_source(record["id"])}
    # The question recalls the row: rerouted to the chat route, the row shown as its words, never reconstructed.
    assert asked["route"] == "chat" and asked["asks"][0]["route"] == "chat"
    shown = chat.calls[-1][0]["content"]
    assert "Kestrel Rovers: Played 14, Points 33" in shown and RECON not in shown
    assert (PASTE_MARK in shown) is (mode == "verbatim")
    # A paste is not a turn a model answered: the question's window does not hold it.
    assert [m for m in chat.calls[-1] if m["role"] == "assistant"] == []


def test_a_paste_through_stdin_is_read_line_by_line_with_the_prompt_the_relay_waits_for(chat, monkeypatch):
    """The relay's ``jobctl chat`` sends one line per send and waits for ``"\\n> "`` before the next: every
    line of the block is read by ``input`` with the chat's prompt, and a line keeps its own spaces."""
    feed = ["/paste", "Name | Room", "Orla Mbeki | G01", "    indented line kept as written", "/end", "/quit"]
    prompts: list[str] = []

    def fake_input(prompt=""):
        prompts.append(prompt)
        if not feed:
            raise EOFError
        return feed.pop(0)

    monkeypatch.setattr(builtins, "input", fake_input)
    metrics = chat.tmp / "stdin.json"
    assert CH.main(["--checkpoint", "stub.pt", "--metrics", str(metrics), "--quiet", "--paste-mode", "verbatim",
                    *BRIDGE]) == 0
    assert prompts == ["> "] * 6
    (paste,) = json.loads(metrics.read_text(encoding="utf-8"))["transcript"]
    assert paste["paste"]["text"] == "Name | Room\nOrla Mbeki | G01\n    indented line kept as written"
    assert [w["sentence"] for w in paste["writes"]] == ["Name | Room", "Orla Mbeki: Room G01",
                                                       "indented line kept as written"]


def test_an_input_that_ends_inside_a_paste_keeps_what_came_and_says_so(chat):
    report, _, _ = chat("--paste-mode", "verbatim", *BRIDGE, lines=["/paste", *BLOCK])
    (paste,) = report["transcript"]
    assert paste["paste"]["closed"] is False and paste["paste"]["units"] == 3
    assert paste["reply"].endswith("The input ended before /end.")


def test_off_paste_is_the_unknown_command_it_was_and_nothing_is_passed_or_recorded(chat):
    report, text, given = chat(*BRIDGE)
    assert "paste_mode" not in given and chat.mind.paste_mode is None
    assert "paste_mode" not in report["config"] and "A42 v2" not in text
    turns = report["transcript"]
    assert turns[0]["reply"] == "  unknown command /paste; /help lists them" and turns[0]["kind"] == "command"
    # ...and each line of the block is a turn of its own, as before.
    assert [t["input"] for t in turns[1:4]] == BLOCK and all("paste" not in t for t in turns)


@pytest.mark.parametrize("argv, listed", [(("--paste-mode", "verbatim", *BRIDGE), True), (BRIDGE, False)])
def test_help_lists_paste_only_where_it_runs(chat, argv, listed):
    report, _, _ = chat(*argv, lines=["/help"])
    assert ("/paste ... /end" in report["transcript"][0]["reply"]) is listed
