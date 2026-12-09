"""Row A14, M3: the post-read binding check (`jepa.mind.bind`) and its plumbing through `Mind`.

Numpy only. The rule is tested on hand-made reconstructions; the plumbing on a ``Mind`` whose
encoder and reader are lookups over a fixture's own sentences, so what the check reads is exactly
what the fixture wrote and every verdict is known by construction. Two mutants show the check
is not decoration: one whose subject match always passes must equal the off arm, and one handed
the wrong subject must reject a right answer.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jepa.mind import bind  # noqa: E402
from jepa.mind.bind import (KEPT_BRIDGE, KEPT_DIRECT, KEPT_NO_SUBJECT, KEPT_UNATTRIBUTABLE,  # noqa: E402
                            KEPT_UNPLACED, REJECTED, check)
from jepa.mind.memory import LatentMemory, MemoryConfig  # noqa: E402
from jepa.mind.system import IDK, Answer, Mind  # noqa: E402
from jepa.mind.types import Encoded  # noqa: E402

# --------------------------------------------------------------------------------------
# The rule, on hand-made reconstructions
# --------------------------------------------------------------------------------------

JOBS = ["My uncle Corvan works as a saddler.", "My neighbour Garrow works as a baker."]


def test_the_right_persons_value_is_kept_and_another_persons_is_rejected():
    kept = check("What does my uncle do for a living?", "saddler", JOBS)
    assert kept["kept"] is True and kept["reason"] == KEPT_DIRECT and kept["carriers"] == [0]
    wrong = check("What does my uncle do for a living?", "baker", JOBS)
    assert wrong["kept"] is False and wrong["reason"] == REJECTED and wrong["carriers"] == [1]
    # The subject by name works the same way ("Citlali"), and a name that is only part of the
    # value is not a subject.
    told = ["Citlali got her degree at Corbridge Law School.", "Gunnar studied at Ashcombe College."]
    assert check("Where did Citlali graduate from?", "Corbridge Law School", told)["reason"] == KEPT_DIRECT
    assert check("Where did Citlali graduate from?", "Ashcombe College", told)["reason"] == REJECTED


def test_a_two_hop_answer_is_kept_through_its_bridge_and_a_decoy_chain_is_not():
    told = ["My sister is called Ysolde.", "Ysolde lives in Pellmarsh.",
            "My neighbour is called Garrow.", "Garrow lives in Crossmere."]
    got = check("Where does my sister live?", "Pellmarsh", told)
    assert got["kept"] is True and got["reason"] == KEPT_BRIDGE and got["via"] == 0
    # The decoy chain's value has a bridge too, but it bridges to the neighbour.
    assert check("Where does my sister live?", "Crossmere", told)["reason"] == REJECTED
    # Without the bridge entry in the recall, the right value cannot be attributed and is refused:
    # the check reads what was recalled, not what was told.
    assert check("Where does my sister live?", "Pellmarsh", told[1:])["reason"] == REJECTED


def test_an_owner_is_not_the_subject():
    """"Gunnar's uncle" is the uncle: Gunnar's own pet is another person's value."""
    told = ["Gunnar has a Flemish giant rabbit.", "Gunnar's uncle is called Bram.", "Bram has a Gordon setter."]
    assert check("What pet does Gunnar's uncle have?", "Flemish giant rabbit", told)["reason"] == REJECTED
    got = check("What pet does Gunnar's uncle have?", "Gordon setter", told)
    assert got["reason"] == KEPT_BRIDGE and got["via"] == 1


def test_the_user_is_a_subject_and_my_and_your_are_the_same_owner():
    told = ["In case it comes up, there's a ball python at my place called Mopsy.",
            "Gunnar has a Flemish giant rabbit.", "My dog is a pharaoh hound."]
    assert check("What pet do I have these days?", "ball python", told)["reason"] == KEPT_DIRECT
    assert check("What pet do I have these days?", "Flemish giant rabbit", told)["reason"] == REJECTED
    assert check("What kind of dog do I have?", "pharaoh hound", told)["reason"] == KEPT_DIRECT
    # A colleague's drink is not the user's, although the line says "my".
    drinks = ["Blackcurrant squash is my colleague's go-to drink."]
    assert check("What do I like to drink?", "Blackcurrant squash", drinks)["reason"] == REJECTED
    # The chat case: the assistant's "your uncle" and the user's "my uncle" are one person.
    assert check("Where does your uncle live?", "Crossmere", ["My uncle lives in Crossmere."])["kept"] is True


def test_what_the_rule_as_written_does_not_decide():
    """A value in no reconstruction is kept (it is invention, not someone else's value); a question
    that names nobody is kept."""
    got = check("What does my uncle do for a living?", "glassblower", JOBS)
    assert got["kept"] is True and got["reason"] == KEPT_UNPLACED and got["carriers"] == []
    assert check("what is two plus two?", "four", ["two plus two is four"])["reason"] == KEPT_NO_SUBJECT


def test_a_pronoun_only_line_is_unattributable_and_a_line_naming_another_person_is_not():
    """Amended 2026-09-28 (row A14, "M3's bar amended"): a line whose person is only a pronoun names
    nobody, so it cannot be the wrong person and its value is kept."""
    pronoun = ["Fevro Insurance took her on as a lighthouse keeper."]
    got = check("Which firm does my aunt work for?", "Fevro Insurance", pronoun)
    assert got["kept"] is True and got["reason"] == KEPT_UNATTRIBUTABLE and got["carriers"] == [0]
    # The same shape naming another person is still refused...
    named = ["Fevro Insurance took Garrow on as a lighthouse keeper."]
    assert check("Which firm does my aunt work for?", "Fevro Insurance", named)["reason"] == REJECTED
    assert check("Which firm does my aunt work for?", "Fevro Insurance",
                 ["My neighbour works at Fevro Insurance."])["reason"] == REJECTED
    # ...and so is the pronoun line asked for the job, whose firm name is a capital outside the span
    # and cannot be told from a person's (the rule's stated limit).
    assert check("What does my aunt do?", "lighthouse keeper", pronoun)["reason"] == REJECTED
    # A direct or bridged carrier wins over an unattributable one: the order is the audit's.
    both = pronoun + ["My aunt Merrow works at Fevro Insurance."]
    assert check("Which firm does my aunt work for?", "Fevro Insurance", both)["reason"] == KEPT_DIRECT


def test_containment_is_whole_token():
    """The suite's own scorer: "Ann" is not inside "Anna"."""
    assert bind.carries("Anna lives in Porto.", "Ann") is False
    assert bind.carries("Ann lives in Porto.", "ann") is True
    assert bind.carries("anything", "  ") is False


# --------------------------------------------------------------------------------------
# The plumbing, on a Mind whose encoder and reader are lookups
# --------------------------------------------------------------------------------------

TOLD = ["My uncle Corvan works as a saddler.", "My neighbour Garrow works as a baker.",
        "My sister is called Ysolde.", "Ysolde lives in Pellmarsh."]
# What the reader says, which told sentence it must see to say it, and which one the question's
# key leans towards (its nearest entry). The uncle's question is the cross-attribution: it
# answers with the neighbour's job. The sister's name leans at the wrong sentence, so a narrow
# first look refuses it and only the second look finds it.
SAYS = {"What does my uncle do for a living?": ("baker", 1, 1),
        "What does my neighbour do for a living?": ("baker", 1, 1),
        "Where does my sister live?": ("Pellmarsh", 3, 3),
        "What does my sister do for a living?": ("saddler", 0, 0),
        "What is my sister called?": ("Ysolde", 2, 3)}
D = 16


class LookupEncoder:
    d_key, K, d_lat = D, 1, D
    encoder_id = "bind-fixture/1"

    def encode(self, texts, *, as_query: bool = False):
        out = []
        for t in texts:
            key = np.full(D, 0.1, np.float32)
            if t in TOLD:
                key[TOLD.index(t)] = 1.0
            else:
                key[8 + list(SAYS).index(t)] = 1.0
                key[SAYS[t][2]] = 0.8
            z = np.zeros((1, D), np.float16)
            if t in TOLD:
                z[0, TOLD.index(t)] = 1.0
            out.append(Encoded(key=(key / np.linalg.norm(key)).astype(np.float32), latents=z))
        return out


class LookupReader:
    """Answers from the sentence it must see; reconstructs a latent back into that sentence."""

    def __init__(self):
        self.asked: list[str] = []
        self.reconstructed = 0

    def answer(self, question, memories, *, max_new_tokens: int = 24) -> str:
        self.asked.append(question)
        seen = {int(np.asarray(z, np.float32)[0].argmax()) for z in memories}
        said, need, _ = SAYS[question]
        return said if need in seen else IDK

    def reconstruct(self, latents, *, max_new_tokens: int = 48) -> str:
        self.reconstructed += 1
        return TOLD[int(np.asarray(latents, np.float32)[0].argmax())]


def lookup_mind(**kw) -> Mind:
    encoder = LookupEncoder()
    memory = LatentMemory(D, config=MemoryConfig(), encoder_id=encoder.encoder_id)
    kw.setdefault("k", 8)
    mind = Mind(encoder, LookupReader(), memory, recall_min_sim=-1.0, sleep_every=None, **kw)
    for line in TOLD:
        mind.tell(line)
    return mind


QUESTIONS = list(SAYS)
# Every field a row or a transcript reads, and nothing the check itself adds.
FIELDS = ("text", "abstained", "question", "hops", "p_abstain", "second_look", "reconstructed", "answerer",
          "phrased", "phrase_kept", "corrected", "correction")


def _view(answers: list[Answer]) -> list[tuple]:
    return [tuple(getattr(a, f) for f in FIELDS) + (tuple(r.entry_id for r in a.recalled),) for a in answers]


def test_the_check_refuses_the_other_persons_value_and_keeps_the_rest():
    mind = lookup_mind(bind_check=True)
    got = {a.question: a for a in mind.ask_many(QUESTIONS)}
    uncle = got["What does my uncle do for a living?"]
    assert uncle.text == IDK and uncle.abstained is True and uncle.bind_rejected is True
    assert uncle.bind["draft"] == "baker" and uncle.bind["reason"] == REJECTED
    assert got["What does my neighbour do for a living?"].text == "baker"
    assert got["What does my neighbour do for a living?"].bind_rejected is False
    sister = got["Where does my sister live?"]
    assert sister.text == "Pellmarsh" and sister.bind["reason"] == KEPT_BRIDGE
    assert got["What does my sister do for a living?"].bind_rejected is True, "the uncle's job, not hers"
    assert mind.stats()["bind_check"] is True


def test_off_is_the_path_as_it_was():
    """Off, the check computes nothing -- no reconstruction, no call into `jepa.mind.bind`, no field,
    no stats key -- and the answers are the reader's own."""
    mind = lookup_mind()
    calls: list = []
    real = bind.check
    bind.check = lambda *a, **k: calls.append(a) or real(*a, **k)
    try:
        got = mind.ask_many(QUESTIONS)
    finally:
        bind.check = real
    assert calls == [] and mind.reader.reconstructed == 0
    assert [a.text for a in got] == ["baker", "baker", "Pellmarsh", "saddler", "Ysolde"]
    assert all(a.bind_rejected is None and a.bind is None for a in got)
    assert "bind_check" not in mind.stats() and mind.bind_check is False
    # The eval records: no key is added to an off run's record.
    em = _script("eval_mind")
    assert all(em.bind_fields(a) == {} for a in got)


def test_mutant_a_subject_match_that_always_passes_is_the_off_arm(monkeypatch):
    off = _view(lookup_mind().ask_many(QUESTIONS))
    monkeypatch.setattr(bind, "names_subject", lambda entry, subject: True)
    on = lookup_mind(bind_check=True)
    got = on.ask_many(QUESTIONS)
    assert _view(got) == off
    assert all(a.bind_rejected is False for a in got)


def test_mutant_a_wrong_subject_rejects_a_right_answer(monkeypatch):
    right = lookup_mind(bind_check=True).ask("What does my neighbour do for a living?")
    assert right.text == "baker" and right.bind_rejected is False
    monkeypatch.setattr(bind, "subject_of", lambda question: {"relations": set(), "names": {"nobody"}, "user": False})
    wrong = lookup_mind(bind_check=True).ask("What does my neighbour do for a living?")
    assert wrong.text == IDK and wrong.abstained is True and wrong.bind_rejected is True


def test_a_rejection_does_not_take_a_second_look_and_a_refusal_still_does():
    """k=1 of four entries, so the memory holds more than came back and a refusal is re-asked."""
    mind = lookup_mind(bind_check=True, second_look=True, k=1)
    got = mind.ask("What does my uncle do for a living?")
    assert len(got.recalled) == 1 and got.bind_rejected is True and got.abstained is True
    assert got.second_look is False and mind.reader.asked.count("What does my uncle do for a living?") == 1
    # The reader's own refusal is still re-asked with the check on, and the second look's answer
    # is judged in its turn (the sister's name, carried by a line that names her: kept).
    named = mind.ask("What is my sister called?")
    assert named.second_look is True and named.text == "Ysolde" and named.bind["reason"] == KEPT_DIRECT
    assert mind.reader.asked.count("What is my sister called?") == 2


def test_the_corrector_and_the_check_share_one_reconstruction():
    mind = lookup_mind(bind_check=True, correct="snap")
    mind.ask("What does my uncle do for a living?")
    assert mind.reader.reconstructed == len(TOLD), "one reconstruction per recalled entry, not two"


def _script(name: str):
    sys.path.insert(0, str(ROOT / "scripts"))
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("flag", [True, False])
def test_bind_fields_are_written_only_where_the_check_judged(flag):
    em = _script("eval_mind")
    a = Answer(text=IDK, abstained=True, bind_rejected=flag, bind={"reason": REJECTED if flag else KEPT_DIRECT,
                                                                      "draft": "baker"})
    assert em.bind_fields(a) == {"bind_rejected": flag, "bind_reason": a.bind["reason"], "bind_draft": "baker"}
