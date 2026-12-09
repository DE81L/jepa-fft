"""Row A33, "it remembers what it said": `Mind.said`, `remember_reply`, `about_self`, the self slot,
save and load of the self store, and the CPU halves of `scripts/build_self_data.py` and
`scripts/eval_self.py`. Numpy only: the encoder is a registry that writes a sentence's index into
its latents, so the reader can say exactly which entries it was handed.

The mutants are the point, as everywhere in this suite: the replay's recall-id comparison is
shown to fail when a reply is written into the told store, and the leak check to fail when a
template is shared between the splits.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jepa.mind.bridge import TextBridge  # noqa: E402
from jepa.mind.memory import LatentMemory  # noqa: E402
from jepa.mind.system import (ASK, CHAT, IDK, SELF_ID_BASE, SELF_RECALL_ALWAYS, SELF_RECALL_NEVER,  # noqa: E402
                              SELF_SOURCE, VIA_SELF, Mind, about_self, said_path, self_entry_text)
from jepa.mind.types import Encoded  # noqa: E402


def _script(name: str):
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


BSD = _script("build_self_data")
ES = _script("eval_self")


class RegEncoder:
    """Keys from the bag of words (`eval_self.StubEncoder`'s hashing), latents that carry the
    sentence's index in a registry, so `RegReader` can name what it read."""

    d_key, K, d_lat = 64, 2, 8
    encoder_id = "reg/1"

    def __init__(self):
        self.texts: list[str] = []

    def encode(self, texts, *, as_query: bool = False):
        out = []
        for text in texts:
            key = ES.StubEncoder().encode([text])[0].key
            if text not in self.texts:
                self.texts.append(text)
            z = np.zeros((self.K, self.d_lat), np.float16)
            z[0, 0] = self.texts.index(text) + 1
            out.append(Encoded(key=key, latents=z))
        return out

    def text_of(self, z) -> str:
        return self.texts[int(round(float(np.asarray(z)[0, 0]))) - 1]


class RegReader:
    """Answers with the newest entry it was handed (the last), and keeps what it read."""

    def __init__(self, enc: RegEncoder):
        self.enc = enc
        self.calls: list[tuple[str, list[str]]] = []

    def answer(self, question, memories, *, max_new_tokens: int = 24) -> str:
        texts = [self.enc.text_of(z) for z in memories]
        self.calls.append((question, texts))
        return texts[-1] if texts else IDK

    def reconstruct(self, latents, *, max_new_tokens: int = 48) -> str:
        return self.enc.text_of(latents)


def make_mind(*, on: bool = True, reply: str = "Here is a reply.", **kw) -> Mind:
    enc = RegEncoder()
    prompts: list = []

    def generate(messages):
        prompts.append(messages)
        return reply

    bridge = TextBridge(model_id="fake/instruct", generate_fn=generate)
    mind = Mind(enc, RegReader(enc), LatentMemory(enc.d_key, encoder_id=enc.encoder_id), bridge=bridge,
                recall_min_sim=-1.0, self_memory=on, **kw)
    mind.prompts = prompts
    return mind


# ----- the rule ---------------------------------------------------------------------------------

@pytest.mark.parametrize("text", [
    "What did you tell me about my sister?", "What was the function you wrote called?",
    "Which name did you suggest for my boat?", "What have you told me about Oslo?",
    "Where had you told me my uncle lives?", "the name you just suggested?"])
def test_about_self_fires_on_questions_about_what_it_said(text):
    assert about_self(text)


@pytest.mark.parametrize("text", [
    "Do you remember where I live?", "What did Anna tell you?", "Can you tell me where I live?",
    "Where do you live?", "What do you know about my job?", "What did I tell you about my sister?",
    "Write a function that reverses a string.", "Where does my sister live?"])
def test_about_self_is_quiet_on_everything_else(text):
    assert not about_self(text)


def test_entry_text_and_its_mutant():
    assert self_entry_text("Name my  boat?", "How about Marigold?") == \
        "You said: Name my boat? I answered: How about Marigold?"
    assert self_entry_text("Name my boat?", "How about Marigold?", prefix=False) == "I answered: How about Marigold?"
    assert said_path("runs/chat.npz") == Path("runs/chat.said.npz")


# ----- off is off ---------------------------------------------------------------------------------

def test_off_by_default_nothing_is_written_and_stats_are_unchanged():
    mind = make_mind(on=False)
    assert mind.said is None and mind.remember_reply("hi", "hello") is None
    mind.turn_detail("Can you suggest a name for my boat?", assistant=True)
    assert "said" not in mind.stats()
    with pytest.raises(ValueError):
        make_mind(on=False, self_recall=SELF_RECALL_ALWAYS)


def test_told_questions_are_byte_identical_with_the_store_on_or_off():
    minds = [make_mind(on=False), make_mind(on=True)]
    for mind in minds:
        mind.tell("My sister lives in Oslo.")
        mind.tell("My uncle is a baker.")
        mind.remember_reply("Suggest a name for my boat.", "How about Marigold?")
    a, b = (m.ask("Where does my sister live?") for m in minds)
    assert [r.entry_id for r in a.recalled] == [r.entry_id for r in b.recalled]
    assert a.text == b.text and a.about_self is None and b.about_self is None


# ----- the write ------------------------------------------------------------------------------------

def test_remember_reply_writes_one_entry_to_its_own_store_and_nothing_to_the_told_one():
    mind = make_mind()
    mind.tell("My sister lives in Oslo.")
    before = (len(mind.memory.fast), mind.memory.now, dict(mind.memory.counts), mind.n_told)
    got = mind.remember_reply("Suggest a name for my boat. Make it short.", "How about Marigold? Or Pip.")
    assert got.action == "stored" and got.entry_id >= SELF_ID_BASE
    assert (len(mind.memory.fast), mind.memory.now, dict(mind.memory.counts), mind.n_told) == before
    assert len(mind.said.fast) == 1 and mind.said.fast.meta[0].source == SELF_SOURCE


def test_a_told_line_never_touches_a_self_entry_or_the_reverse():
    mind = make_mind()
    text = self_entry_text("Where does my sister live?", "Your sister lives in Oslo.")
    mind.remember_reply("Where does my sister live?", "Your sister lives in Oslo.")
    self_before = [m.exposures[:] for m in mind.said.fast.meta]
    assert all(w.action == "stored" for w in mind.tell(text))   # the same words told: told entries of their own
    assert [m.exposures for m in mind.said.fast.meta] == self_before
    told_before = [(m.entry_id, m.exposures[:]) for m in mind.memory.fast.meta]
    assert mind.remember_reply("Where does my sister live?", "Your sister lives in Oslo.").action == "strengthened"
    assert [(m.entry_id, m.exposures) for m in mind.memory.fast.meta] == told_before


# ----- the reads ------------------------------------------------------------------------------------

def test_a_self_question_reads_the_self_store_and_one_told_slot():
    mind = make_mind()
    mind.tell("My sister lives in Oslo.")
    mind.tell("My uncle is a baker.")
    mind.remember_reply("Suggest a name for my boat.", "How about Marigold?")
    mind.remember_reply("Write a function that reverses a string.", "def flip_text(s): return s[::-1]")
    answer = mind.ask("What name did you suggest for my boat?")
    told = [r for r in answer.recalled if r.entry_id < SELF_ID_BASE]
    mine = [r for r in answer.recalled if r.entry_id >= SELF_ID_BASE]
    assert answer.about_self is True and len(told) == 1 and len(mine) == 2
    assert answer.recalled[0].entry_id < SELF_ID_BASE                    # the told slot goes first
    assert all(answer.via[r.entry_id] == VIA_SELF for r in mine)
    assert answer.text.startswith("You said: Write a function")          # the newest reply is read last


def test_mutant_m2_never_reads_the_self_store_and_m3_adds_a_slot_to_every_ask():
    for recall, expect_self in ((SELF_RECALL_NEVER, False), (SELF_RECALL_ALWAYS, True)):
        mind = make_mind(self_recall=recall)
        mind.tell("My sister lives in Oslo.")
        mind.remember_reply("Where does my sister live?", "Your sister lived in Bergen.")
        told_q = mind.ask("Where does my sister live?")
        assert any(r.entry_id >= SELF_ID_BASE for r in told_q.recalled) is expect_self
        asked = mind.ask("What did you tell me about my sister?")
        assert asked.about_self is None
        assert any(r.entry_id >= SELF_ID_BASE for r in asked.recalled) is expect_self


def test_converse_gets_one_self_slot_and_the_bridge_sees_it():
    mind = make_mind()
    mind.remember_reply("Suggest a name for my boat.", "How about Marigold?")
    answer = mind.converse("Suggest another name for the boat.")
    assert sum(r.entry_id >= SELF_ID_BASE for r in answer.recalled) == 1
    assert "Marigold" in mind.prompts[-1][0]["content"]


# ----- turn_detail, the one writer --------------------------------------------------------------------

def test_turn_detail_writes_a_reply_once_and_never_a_refusal_or_an_acknowledgement():
    mind = make_mind(reply="Try Marigold. Or Pip.")
    mind.turn_detail("My sister lives in Oslo.", assistant=True)
    assert len(mind.said.fast) == 0                                      # "Noted." is not written
    mind.turn_detail("Where does my aunt live?", assistant=True)          # nothing recalled about her...
    n = len(mind.said.fast)
    mind.turn_detail("Can you suggest a name for my boat? Make it short.", assistant=True)
    assert len(mind.said.fast) == n + 1                                   # one entry for a two-sentence turn
    entry = mind.said.fast.meta[-1]
    assert entry.entry_id >= SELF_ID_BASE


def test_an_abstention_is_not_written():
    mind = make_mind()
    reply, answers, routes = mind.turn_detail("Where does my aunt live?", assistant=True)
    assert routes == [ASK] and answers[0].abstained and len(mind.said.fast) == 0


def test_a_question_about_its_own_code_is_asked_with_the_store_and_chatted_without():
    q = "What was the function you wrote called?"
    off, on = make_mind(on=False), make_mind()
    on.remember_reply("Write a function that reverses a string.", "def flip_text(s): return s[::-1]")
    assert off.turn_detail(q, assistant=True)[2] == [CHAT]
    reply, answers, routes = on.turn_detail(q, assistant=True)
    assert routes == [ASK] and answers[0].about_self and "flip_text" in answers[0].text


# ----- persistence ----------------------------------------------------------------------------------

def test_the_self_store_is_saved_loaded_and_reset_with_the_memory(tmp_path):
    mind = make_mind()
    mind.tell("My sister lives in Oslo.")
    mind.remember_reply("Suggest a name for my boat.", "How about Marigold?")
    path = tmp_path / "chat.npz"
    mind.save_memory(path)
    assert said_path(path).is_file()
    ids = [m.entry_id for m in mind.said.fast.meta]
    mind.reset_memory()
    assert len(mind.said.fast) == 0 and mind.said._next_id == SELF_ID_BASE
    mind.load_memory(path)
    assert [m.entry_id for m in mind.said.fast.meta] == ids and len(mind.memory.fast) == 1
    assert mind.remember_reply("Hi", "Hello!").entry_id == ids[-1] + 1
    other = tmp_path / "other.npz"
    mind.memory.save(other)                                               # a memory with no self store beside it
    mind.load_memory(other)
    assert len(mind.said.fast) == 0


# ----- the CPU halves of the scripts ------------------------------------------------------------------

def test_build_self_data_is_disjoint_and_the_leak_check_can_fail(tmp_path):
    assert BSD.main(["--out", str(tmp_path), "--manifest", str(tmp_path / "m.json"), "--dev", "4",
                     "--test", "4"]) == 0
    manifest = json.loads((tmp_path / "m.json").read_text())
    assert manifest["leak_checks"]["all_disjoint"] is True
    pool = BSD.pools(0)
    eps = {s: [BSD.episode(s, i, 0, pool) for i in range(3)] for s in BSD.SPLITS}
    shared = BSD.TEMPLATES["test"]["name_q"][0]
    BSD.TEMPLATES["dev"]["name_q"].append(shared)
    try:
        assert BSD.leak_report(pool, eps)["templates"]["disjoint"] is False
    finally:
        BSD.TEMPLATES["dev"]["name_q"].remove(shared)
    eps["test"][0]["questions"][0]["question"] += " " + pool["names"]["dev"][0]
    assert BSD.leak_report(pool, eps)["values_in_other_split_texts"]["disjoint"] is False


def _a13_file(tmp_path) -> Path:
    ep = {"id": "ep-dev-000000", "lines": [
        {"t": 0, "type": "fact", "text": "My sister lives in Oslo.", "fact_id": "f1"},
        {"t": 1, "type": "noise", "text": "Any chance you could suggest a podcast?"},
        {"t": 2, "type": "update", "text": "My sister moved to Bergen.", "fact_id": "f2", "supersedes": "f1"}],
        "questions": [{"question": "Where does my sister live now?", "answers": ["Bergen"], "kind": "update",
                       "support": ["f2"], "stale_answers": ["Oslo"]},
                      {"question": "Where does my aunt live?", "kind": "idk", "support": []},
                      # Asked twice, so the mutant's told copy of the first reply is there to find.
                      {"question": "Where does my sister live now?", "answers": ["Bergen"], "kind": "update",
                       "support": ["f2"], "stale_answers": ["Oslo"]}]}
    path = tmp_path / "episodes_dev.jsonl"
    path.write_text(json.dumps(ep) + "\n")
    return path


def test_the_replay_passes_and_fails_when_a_reply_reaches_the_told_store(tmp_path, monkeypatch):
    a13 = _a13_file(tmp_path)
    stub = ES.stub_mind

    def floorless(on):   # both arms alike: every question recalls, so a stray told entry would show
        mind = stub(on)
        mind.recall_min_sim = -1.0
        return mind

    monkeypatch.setattr(ES, "stub_mind", floorless)
    good = ES.replay(a13, limit=None, seed=0, distract_every=1)
    assert good["all_identical"] and good["questions"] == 3
    real = Mind.remember_reply

    def into_told(self, line, reply, *, prefix=True):   # the mutant: the reply is told
        if self.said is not None:
            self.tell(self_entry_text(line, reply))
        return real(self, line, reply, prefix=prefix)

    monkeypatch.setattr(Mind, "remember_reply", into_told)
    assert not ES.replay(a13, limit=None, seed=0, distract_every=1)["all_identical"]


def test_the_firing_report_counts_held_out_phrasings(tmp_path):
    BSD.main(["--out", str(tmp_path), "--manifest", str(tmp_path / "m.json"), "--dev", "3", "--test", "3"])
    report = ES.firing(_a13_file(tmp_path), tmp_path)
    assert report["a1_a3_dev"]["fired"] == 0 and report["a1_a3_dev"]["passes"]
    assert report["self_dev"]["rate"] == 1.0
    assert 0.0 < report["self_test"]["rate"] <= 1.0
    disjoint = ES.check_disjoint(tmp_path, tmp_path / "m.json")
    assert disjoint["all_disjoint"] and disjoint["files_match_manifest"]


def test_the_gpu_modes_run_end_to_end_on_the_fake_stack(tmp_path):
    """`self_eval` and `guard` as the configs run them, on the registry encoder: every arm writes
    its block, the mutant fields exist, and the reader that reads the newest entry finds the
    code a reply carried only when the reply was written."""
    BSD.main(["--out", str(tmp_path), "--manifest", str(tmp_path / "m.json"), "--dev", "2", "--test", "3"])
    args = ES.parse_args(["--mode", "self", "--data", str(tmp_path / "self_test.jsonl"), "--boot", "50",
                          "--json", str(tmp_path / "self.json"), "--records", str(tmp_path / "self.jsonl")])
    out = ES.self_eval(make_mind(), args)
    assert set(out["arms"]) == set(ES.SELF_ARMS)
    assert out["arms"]["floor_off"]["contains"]["code"]["value"] == 0.0
    assert out["arms"]["ceiling_latents"]["contains"]["code"]["value"] == 1.0
    assert out["arms"]["system"]["support_recalled"]["value"] > 0.0
    assert out["arms"]["floor_off"]["support_recalled"]["value"] is None      # nothing written, nothing to find
    assert {"m1_suggest_falls", "m1_code_falls", "m2_at_floor"} <= set(out["mutants"])
    assert out["arms"]["system"]["about_self_fired"] > 0 and out["arms"]["m2_never"]["about_self_fired"] == 0
    args = ES.parse_args(["--mode", "guard", "--episodes", str(_a13_file(tmp_path)), "--boot", "50",
                          "--distract-every", "1", "--json", str(tmp_path / "guard.json")])
    got = ES.guard(make_mind(), args)
    assert set(got["arms"]) == set(ES.GUARD_ARMS) and "guard_passes" in got and "m3_moves" in got
    assert got["recall_ids_identical"]["all_identical"]


def test_the_code_cell_scores_an_identifier_written_as_code():
    pred = "This should work: def churn_text(prices): return prices"
    assert ES.contained(pred, ["churn_text"], "code") == 1.0
    assert ES.contained("def churn_texts(p): pass", ["churn_text"], "code") == 0.0
    assert ES.contained(pred, ["churn_text"], "suggest") == 0.0      # the shared scorer, elsewhere unchanged


def test_shuffled_floor_moves_every_latent():
    mind = make_mind()
    for i in range(3):
        mind.remember_reply(f"line {i}", f"reply {i}")
    before = [mind.said.fast.fetch(r).copy() for r in range(3)]
    assert ES.shuffle_self(mind, __import__("random").Random(0)) == 3
    after = [mind.said.fast.fetch(r) for r in range(3)]
    assert all(not np.array_equal(a, b) for a, b in zip(before, after))
    assert sorted(float(z[0, 0]) for z in after) == sorted(float(z[0, 0]) for z in before)
