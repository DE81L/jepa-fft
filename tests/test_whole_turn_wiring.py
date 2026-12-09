"""Row A41 v1 wired into the product: `scripts/chat.py --whole-turn` and the v2 arms of
`scripts/bench_product.py` (decided 2026-10-01, `docs/plan/endgame.md`, "A41 v1 measured").

Numpy only. `chat.main` runs end to end with `Mind.load` stood in by a stub Mind (a hashing encoder,
a reader that answers a span, a bridge over a function), and with the two imports `main` makes for
its header -- torch's thread count and transformers' progress bar -- stood in as well. The bench's
arms run on the same stub Mind.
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

from eval_self import StubEncoder  # noqa: E402
from jepa.mind import system as S  # noqa: E402
from jepa.mind.bridge import TextBridge  # noqa: E402
from jepa.mind.memory import LatentMemory  # noqa: E402
from jepa.mind.system import ASK, CHAT, TELL, Mind  # noqa: E402


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


CH = _script("chat")
P = _script("bench_product")
REPLY = "Here is a reply."
MATHS = "I have 24 cupcakes and want to put them in boxes of 6. How many boxes do I need?"
MC = P.mc_prompt("Which planet has the most moons?", ["Earth", "Mars", "Saturn", "Venus"])


class Reader:
    def answer(self, question, memories, *, max_new_tokens: int = 24) -> str:
        return "a span"

    def reconstruct(self, latents, *, max_new_tokens: int = 48) -> str:
        return "an entry"


def stub_mind(**kw) -> Mind:
    enc = StubEncoder()
    bridge = TextBridge(model_id="fake/instruct", generate_fn=lambda messages: REPLY)
    return Mind(enc, Reader(), LatentMemory(enc.d_key, encoder_id=enc.encoder_id), bridge=bridge, **kw)


# ----- scripts/chat.py ------------------------------------------------------------------------

@pytest.fixture
def chat(tmp_path, monkeypatch):
    """`chat.main` over a two-line script, returning the metrics, the markdown and what `Mind.load`
    was given."""
    torch = SimpleNamespace(get_num_threads=lambda: 1, set_num_threads=lambda n: None,
                            cuda=SimpleNamespace(is_available=lambda: False))
    utils = ModuleType("transformers.utils")
    utils.logging = SimpleNamespace(disable_progress_bar=lambda: None)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", ModuleType("transformers"))
    monkeypatch.setitem(sys.modules, "transformers.utils", utils)
    script = tmp_path / "turns.txt"
    script.write_text(f"{MATHS}\nMy sister lives in Oslo.\n", encoding="utf-8")

    def run(*extra, name: str = "run"):
        given: dict = {}

        def load(cls, checkpoint, **kwargs):
            given.update(kwargs)
            return stub_mind(whole_turn=kwargs.get("whole_turn", False))

        monkeypatch.setattr(Mind, "load", classmethod(load))
        metrics, transcript = tmp_path / f"{name}.json", tmp_path / f"{name}.md"
        code = CH.main(["--checkpoint", "stub.pt", "--script", str(script), "--metrics", str(metrics),
                        "--transcript", str(transcript), "--bridge-lm", "fake/instruct", "--quiet", *extra])
        assert code == 0
        return json.loads(metrics.read_text(encoding="utf-8")), transcript.read_text(encoding="utf-8"), given

    return run


def test_chat_whole_turn_reaches_the_mind_and_is_recorded_in_the_metrics_header(chat):
    report, text, given = chat("--whole-turn", name="on")
    assert given["whole_turn"] is True
    assert report["config"]["whole_turn"] is True
    assert report["config"]["whole_turn_fingerprint"] == S.whole_turn_fingerprint()
    first, second = report["transcript"]
    assert first["route"] == CHAT and first["whole_turn"]["whole"] and "maths" in first["whole_turn"]["why"]
    assert second["route"] == TELL and second["whole_turn"]["whole"] is False
    assert "a task read whole (A41 v1)" in text


def test_chat_off_is_the_call_and_the_artefacts_it_was(chat):
    report, text, given = chat(name="off")
    _, _, said_off = chat("--no-whole-turn", name="said-off")
    assert "whole_turn" not in given and given == said_off
    assert "whole_turn" not in json.dumps(report) and "A41" not in text
    # The mutant: off, the word problem is told and asked piece by piece.
    assert report["transcript"][0]["route"] == "mixed"
    assert [a["route"] for a in report["transcript"][0]["asks"]] == [ASK]


def test_chat_whole_turn_without_the_assistant_is_refused(chat):
    with pytest.raises(SystemExit):
        chat("--whole-turn", "--no-assistant", name="refused")


# ----- scripts/bench_product.py ----------------------------------------------------------------

def test_the_v2_arms_read_a_question_whole_and_product_today_does_not():
    assert {a: P.ARM_SPECS[a].whole_turn for a in P.ARMS} == {
        P.BASE: False, P.TODAY: False, P.V2: True, P.THINK: True, P.MUTANT: True, P.PLAIN: True, P.BUDGETED: True}


def test_each_arm_sets_whole_turn_on_the_mind_reads_it_back_and_puts_it_back():
    mind = stub_mind()
    assert P.effective_settings(mind, P.ARM_SPECS[P.V2])["whole_turn"] is True
    assert P.effective_settings(mind, P.ARM_SPECS[P.MUTANT])["whole_turn"] is True
    assert P.effective_settings(mind, P.ARM_SPECS[P.TODAY])["whole_turn"] is False
    assert mind.whole_turn is False
    on = stub_mind(whole_turn=True)
    P.effective_settings(on, P.ARM_SPECS[P.TODAY])
    assert on.whole_turn is True


@pytest.mark.parametrize("prompt", [MC, "Janet has 3 apples. She buys 5 more. How many apples does she have?"])
def test_through_the_arms_a_benchmark_question_is_one_chat_turn_on_v2_and_pieces_today(prompt):
    mind = stub_mind()
    with P.arm_settings(mind, P.ARM_SPECS[P.V2]):
        v2 = P.product_turn(mind, prompt, stream=P.ARM_SPECS[P.V2].stream)
    with P.arm_settings(mind, P.ARM_SPECS[P.TODAY]):
        today = P.product_turn(mind, prompt, stream=P.ARM_SPECS[P.TODAY].stream)
    assert v2["routes"] == [CHAT] and v2["reply"] == REPLY
    assert len(today["routes"]) > 1 and TELL in today["routes"]


def test_a_resume_reads_a_spec_from_before_a41_as_whole_turn_off():
    def run(**specs):
        return {"arm_settings": {arm: {"spec": spec} for arm, spec in specs.items()}}

    from dataclasses import asdict

    old = {arm: {k: v for k, v in asdict(P.ARM_SPECS[arm]).items() if k != "whole_turn"} for arm in (P.TODAY, P.V2)}
    new = {arm: asdict(P.ARM_SPECS[arm]) for arm in (P.TODAY, P.V2)}
    problems = P.resume_problems(run(**old), run(**new))
    assert problems == [f"{P.V2}: the arm's settings changed"]


def test_score_records_whole_turn_per_run_and_arm_and_lists_a_mixed_arm(tmp_path):
    from dataclasses import asdict

    def write(name: str, whole: bool) -> str:
        spec = {**asdict(P.ARM_SPECS[P.V2]), "whole_turn": whole}
        if not whole:
            spec.pop("whole_turn")                        # an artefact from before A41
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps({"results": {P.V2: {}, P.TODAY: {}},
                                    "arm_settings": {P.V2: {"spec": spec},
                                                     P.TODAY: {"spec": asdict(P.ARM_SPECS[P.TODAY])}}}))
        return str(path)

    before, after = write("before", False), write("after", True)
    merged = P.score_runs([before, after], n_boot=10, seed=0)
    assert [r["whole_turn"] for r in merged["runs"]] == [{P.TODAY: False, P.V2: False}, {P.TODAY: False, P.V2: True}]
    assert merged["whole_turn_mixed"] == [P.V2]
    assert P.score_runs([after], n_boot=10, seed=0)["whole_turn_mixed"] == []
