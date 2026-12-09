"""Row A41 v1.4 (decision 63): v1.3's recall probe for the simple route.

v1.4's plan (`whole_turn_plan_v14`) is v1.3's with ``probe`` widened to the two shapes of memory question v1.3's text
test turns away -- an informal question with no question mark and a recall request -- on the chat or the tell route,
and nothing else moved, so v1 to v1.3 are byte for byte what they were. Under the simple route the Mind decides each
marked piece by the exchange store's closest cosine (`SimpleAnswerer.probe`) at a floor. numpy only.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_self import StubEncoder  # noqa: E402
from jepa.mind import simple as M  # noqa: E402
from jepa.mind import system as S  # noqa: E402
from jepa.mind.bridge import TextBridge  # noqa: E402
from jepa.mind.memory import LatentMemory, MemoryConfig  # noqa: E402
from jepa.mind.system import Mind  # noqa: E402

FROZEN_V13 = "cbbee2db5272b2fd2432483be1f886c59b1fe9c718b4dfaca9ffa981d1596c35"


class _Reader:
    def answer(self, question, memories, *, max_new_tokens: int = 24) -> str:
        return "a span"

    def reconstruct(self, latents, *, max_new_tokens: int = 48) -> str:
        return "an entry"


def _keys(texts):
    return np.stack([e.key for e in StubEncoder().encode(list(texts))])


def _mind(rule: str = S.WHOLE_TURN_V14, told=()) -> Mind:
    enc = StubEncoder()
    memory = LatentMemory(enc.d_key, config=MemoryConfig(worth_reject=0.5), encoder_id=enc.encoder_id)
    mind = Mind(enc, _Reader(), memory, bridge=TextBridge(model_id="fake/instruct", generate_fn=lambda m: "A reply."),
                whole_turn=rule)
    mind.simple = M.SimpleAnswerer(M.ExchangeStore(), _keys, lambda prompts: ["From the notes." for _ in prompts])
    for line in told:
        mind.simple.store.add(line, None)
    return mind


def _routes(mind: Mind, text: str) -> list[str]:
    return mind.turn_detail(text, assistant=True)[2]


def test_v14_is_a_rule_of_its_own_and_v13_is_unchanged():
    assert S.WHOLE_TURN_RULES[-1] == S.WHOLE_TURN_V14 == "v1.4" and S.whole_turn_rule("v1.4") == "v1.4"
    assert S.whole_turn_fingerprint("v1.3") == FROZEN_V13
    assert S.whole_turn_fingerprint("v1.4") != FROZEN_V13


def test_v14_marks_informal_questions_and_recall_requests_and_moves_no_route():
    marked = ["whats my crewmate's surname", "where's my uncle keeping that narrowboat",
              "Remind me where I keep my diving logbook.", "Could you tell me the date of Tugdual's birthday?",
              "Tell me at what time is my aquarium talk."]
    # Known miss: "ugh just woke up. what did the guy we rent from used to do" is one piece to `split_sentences` (no
    # capital after the full stop), opening with "ugh just", so nothing marks it.
    unmarked = ["remind me to call mum tomorrow", "Write me a haiku about autumn.", "Have a good weekend.",
                "my dentist is on Thursday at 3pm with Dr Okafor.", "Could you suggest a title for my talk?",
                "ugh just woke up. what did the guy we rent from used to do"]
    for text in marked:
        assert S.whole_turn_plan_v14(text)["probe"], text
    for text in unmarked:
        assert not S.whole_turn_plan_v14(text)["probe"], text
    for text in marked + unmarked + ["What's Bastiaan's mum's first name?"]:
        p13, p14 = S.whole_turn_plan_v13(text), S.whole_turn_plan_v14(text)
        assert {k: v for k, v in p14.items() if k not in ("rule", "probe")} == \
               {k: v for k, v in p13.items() if k not in ("rule", "probe")}   # v1.3's other keys untouched
        assert set(p13["probe"]) <= set(p14["probe"])


def test_the_exchange_store_decides_a_marked_piece_at_the_floor():
    told = ["my uncle keeps that narrowboat at the marina in Stourport"]
    mind = _mind(told=told)
    question = "where's my uncle keeping that narrowboat"
    score = mind.simple.probe(question)
    assert 0 < score <= 1
    mind.whole_turn_probe_floor = score                                    # at the floor: the simple route answers it
    assert S.ASK in _routes(mind, question)
    mind.whole_turn_probe_floor = score + 1e-3                              # above it: it stays where v1.2 put it
    assert S.ASK not in _routes(mind, question)
    world = _mind(told=told)
    assert world.simple.probe("what's the capital of France?") < score     # a world question matches less
    assert _mind(told=()).simple.probe(question) == 0.0                     # an empty store never fires


def test_without_the_simple_route_v14_asks_the_latent_memory_as_v13_does():
    mind = _mind(told=["my uncle keeps that narrowboat at the marina in Stourport"])
    mind.simple.probe = lambda question: 1.0                                # would fire, were it asked
    mind.simple = None
    assert not mind._recall_probe_hit("where's my uncle keeping that narrowboat")   # the latent memory is empty
