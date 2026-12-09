"""Decision 46 / row A54-build on the system's side (numpy only): `LatentMemory.words`, `Mind(reader_form="text")`'s
read sites, what the checks read, row A54b's arm and mutants, and the refusals.

`docs/plan/endgame.md`, "Decision 46" and "Row A54, pre-registered 2026-10-06 before any code";
`docs/plan/a54-text-reader-design.md` §1, A54-build.

Stubs: `test_mind_paste`'s topic encoder (a question finds the entries of its topic; a text's latents name it in a
registry) and `Spy`, a reader that keeps every input and answers with what it read -- read back to sentences through
the registry when it is handed latents, as it is when handed words. So under the archive a text reader's answer is
the latent reader's to the byte exactly when it was handed the same entries in the same order, and an answer says
which entries reached the reader. Its query head asks for a topic named per question; its decode fires the hop at
step 0 the way `reader.ReaderModel.generate_scored` does under ``("step", 0)``, the call rule and ``("rows", mask)``.

What each test would catch:

* ``words`` reading kept_text over told_text, missing an id, or reading a dropped entry;
* a read site handing the text reader other entries, another order or another number than the latent reader -- the
  first look, the second look, the pre-answer hop, the call's fetch (shape H: the latent reader's decode, then the
  text reader on what it ended with; shape T: the text reader's own decode, its query asked over words and its
  fetch handed words), or the latent reader still answering under shape T;
* an entry with no words not reconstructed, not marked, reconstructed by the wrong reader, or one call per entry;
* the binding, snap and attribute checks reading reconstructions under the archive, or not falling back with
  ``checks_read="reconstructions"``;
* T-recon or a mutant handing the archive's own words, the rotated mutant reading its own memory's words, or its
  fallback not counted;
* a setting nobody measured with a text reader let through, a text-only knob accepted at ``reader_form="latents"``,
  or shape T accepted with no query head and call head.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_mind_paste import RECON, TOPICS, TopicEncoder  # noqa: E402

from jepa.mind.memory import LatentMemory, MemoryConfig  # noqa: E402
from jepa.mind.system import (BRIDGE, CHECKS_RECONSTRUCTIONS, CORRECT_SNAP, IDK, READ_NEXT_ID,  # noqa: E402
                              READ_RECONSTRUCTED, READ_ROTATED, READ_ROTATED_NONE, READ_WORDS, READER_LATENTS,
                              READER_TEXT, ROTATED_NONE_TEXT, TEXT_NEXT_ID, TEXT_OWN, TEXT_RECONSTRUCTIONS,
                              TEXT_ROTATED, Mind)

SISTER = ["My sister lives in Oslo.", "My sister has a dog called Rex.", "My sister works at the bakery."]
PADLOCK = "The padlock code is 7316."
WIFI = "The wifi password is Quokka."
QUESTION = "Where does my sister live?"


class Spy:
    """A reader that keeps every input and answers with what it read (the module docstring). ``form`` is
    ``"latents"`` or ``"words"``; ``queries`` gives it a query head (question -> topic word); ``call`` a call head."""

    def __init__(self, enc: TopicEncoder, form: str = "latents", *, queries: dict | None = None, call: bool = False,
                 refuse_first: tuple = (), mark: str = RECON):
        self.enc, self.form, self.queries, self.mark = enc, form, queries, mark
        self.has_query_head = queries is not None
        self.has_call_head = call
        self.refuse_first, self.refused = set(refuse_first), set()
        self.inputs: list = []
        self.asked: list = []
        self.reconstructed = 0

    def read(self, memories) -> list[str]:
        if self.form == "words":
            assert all(isinstance(m, str) for m in memories), f"a text reader was handed {memories!r}"
            return list(memories)
        assert all(isinstance(m, np.ndarray) for m in memories), f"a latent reader was handed {memories!r}"
        return [self.enc.text_of(z) for z in memories]

    def answer(self, question, memories, *, max_new_tokens: int = 24) -> str:
        texts = self.read(memories)
        self.inputs.append((question, texts))
        if not texts or (question in self.refuse_first and question not in self.refused):
            self.refused.add(question)
            return IDK
        return "read: " + " | ".join(texts)

    def reconstruct(self, latents, *, max_new_tokens: int = 48) -> str:
        assert self.form == "latents", "a text reader cannot reconstruct"
        self.reconstructed += 1
        return self.mark + self.enc.text_of(latents)

    def query(self, question, memories) -> np.ndarray:
        self.asked.append((question, self.read(memories)))
        return np.eye(self.enc.d_key, dtype=np.float32)[TOPICS[self.queries[question]]]

    def answer_scored(self, questions, memories, *, max_new_tokens=24, abstain_threshold=None, fetch=None, fire=None,
                      hop_place="rebuild", hop_max=1, keep_think=False, shuffle_query=False, reads_nothing=False):
        mems = [list(m) for m in memories]
        n = len(questions)
        live = []
        if fire is not None and hop_max > 0:
            live = [i for i in range(n) if fire[0] == "step" or (fire[0] == "call" and 1.0 >= fire[1])
                    or (fire[0] == "rows" and fire[1][i])]
        if live and not reads_nothing:
            queries = np.stack([self.query(questions[i], mems[i]) for i in live])
            for i, item in zip(live, fetch(queries, live)):
                items, order = item if isinstance(item, tuple) else (item, None)
                union = mems[i] + list(items or [])
                mems[i] = union if order is None else [union[p] for p in order]
        calling = fire is not None and fire[0] == "call" and hop_max > 0
        return SimpleNamespace(texts=[self.answer(q, m) for q, m in zip(questions, mems)], p_abstain=[0.25] * n,
                               hop_steps=[[0] if i in live else [] for i in range(n)], hop_dropped=[0] * n,
                               call_prob=[1.0] * n if calling else [None] * n)


def make(reader_form: str = READER_TEXT, *, keep: bool = True, queries=None, own: bool = False, **kw) -> Mind:
    """A topic-encoder `Mind`: the latent reader a `Spy` of latents and, at ``"text"``, the text reader a `Spy` of
    words. ``queries`` gives the hopping reader its head (the latent reader, or the text reader under shape T)."""
    enc = TopicEncoder()
    memory = LatentMemory(enc.d_key, encoder_id=enc.encoder_id, config=MemoryConfig(min_count=1))
    latent = Spy(enc, queries=None if own else queries)
    extra = {}
    if reader_form == READER_TEXT:
        extra = {"reader_form": READER_TEXT, "text_reads": TEXT_OWN if own else "after-fetch",
                 "text_reader": Spy(enc, "words", queries=queries if own else None, call=own)}
    return Mind(enc, latent, memory, keep_told_text=keep, **extra, **kw)


def tell(mind: Mind, lines=(*SISTER, PADLOCK, WIFI)) -> None:
    for line in lines:
        mind.tell(line)


def words_of(mind: Mind, answer) -> list[str]:
    held = mind.memory.words([r.entry_id for r in answer.recalled])
    return [held[r.entry_id] for r in answer.recalled]


# ----- LatentMemory.words ---------------------------------------------------------------------------------------

def test_words_reads_told_text_then_kept_text_then_none_in_one_pass_over_live_entries():
    enc = TopicEncoder()
    mem = LatentMemory(enc.d_key, encoder_id=enc.encoder_id, config=MemoryConfig(min_count=1, auto_sleep=False))
    told = mem.observe(enc.encode([SISTER[0]])[0], told_text=SISTER[0]).entry_id
    pasted = mem.observe(enc.encode([PADLOCK])[0], source="paste:1", kept_text="Padlock: 7316").entry_id
    bare = mem.observe(enc.encode([WIFI])[0]).entry_id
    # A pasted repeat of a told sentence keeps the told archive (the content is the told write's) and takes the
    # paste's words too: the archive wins.
    assert mem.observe(enc.encode([SISTER[0]])[0], source="paste:2", kept_text="Sister: Oslo").action == "strengthened"
    assert mem.provenance([told])[told] == ("paste:2", "Sister: Oslo")
    assert mem.words([told, pasted, bare]) == {told: SISTER[0], pasted: "Padlock: 7316", bare: None}
    assert mem.words([pasted]) == {pasted: "Padlock: 7316"} and mem.words([]) == {}
    assert mem.words() == mem.words([told, pasted, bare])
    assert mem.forget(pasted) and mem.words([pasted, 999]) == {}


# ----- the read sites, in the latent reader's order ------------------------------------------------------------------

def test_the_first_look_hands_the_text_reader_the_latent_readers_entries_as_their_words_in_its_order():
    latents, text = make(READER_LATENTS), make()
    tell(latents), tell(text)
    for question in (QUESTION, "What is the padlock code?", "What is the wifi password?"):
        a, b = latents.ask(question), text.ask(question)
        assert [r.entry_id for r in b.recalled] == [r.entry_id for r in a.recalled]
        assert text.text_reader.inputs[-1] == latents.reader.inputs[-1]
        assert b.text == a.text and b.text_read["words"] == words_of(text, b) == latents.reader.inputs[-1][1]
        assert b.text_read["as"] == [READ_WORDS] * len(b.recalled) and a.text_read is None
    # The latent reader answered nothing on the text arm, and was asked to reconstruct nothing.
    assert text.reader.inputs == [] and text.reader.reconstructed == 0
    assert text.stats()["reader"]["form"] == READER_TEXT and "reader" not in latents.stats()


def test_the_second_look_hands_the_text_reader_the_wider_recall_in_the_same_order():
    latents = make(READER_LATENTS, second_look=True)
    text = make(second_look=True)
    latents.reader.refuse_first = {QUESTION}
    text.text_reader.refuse_first = {QUESTION}
    tell(latents), tell(text)
    a, b = latents.ask(QUESTION), text.ask(QUESTION)
    assert a.first_look is not None and b.first_look is not None and len(b.recalled) > len(b.first_look.recalled)
    assert text.text_reader.inputs == latents.reader.inputs and b.text == a.text
    assert b.first_look.text_read["words"] == words_of(text, b.first_look)
    assert b.text_read["words"] == words_of(text, b)


def test_the_pre_answer_hop_under_shape_h_asks_with_latents_and_the_text_reader_reads_the_union():
    q = {QUESTION: "padlock"}
    latents = make(READER_LATENTS, queries=q, hops="learned", hop_when="always")
    text = make(queries=q, hops="learned", hop_when="always")
    tell(latents), tell(text)
    a, b = latents.ask(QUESTION), text.ask(QUESTION)
    assert any(v == "query" for v in b.via.values()) and b.via == a.via
    assert text.reader.asked == latents.reader.asked          # the latent reader asked, over latents
    assert text.text_reader.inputs == latents.reader.inputs and b.text == a.text
    assert PADLOCK in b.text_read["words"]


def test_the_pre_answer_hop_under_shape_t_asks_the_text_reader_over_words():
    q = {QUESTION: "padlock"}
    latents = make(READER_LATENTS, queries=q, hops="learned", hop_when="always")
    text = make(queries=q, own=True, hops="learned", hop_when="always")
    tell(latents), tell(text)
    a, b = latents.ask(QUESTION), text.ask(QUESTION)
    assert text.text_reader.asked == latents.reader.asked and text.reader.asked == []
    assert b.via == a.via and b.text == a.text and text.text_reader.inputs == latents.reader.inputs


@pytest.mark.parametrize("fire", ["step:0", "call:0.5"])
def test_the_calls_fetch_under_shape_h_is_the_latent_readers_and_the_text_reader_reads_what_it_ended_with(fire):
    q = {QUESTION: "padlock", "What is the wifi password?": "sister"}
    kw = dict(queries=q, hops="learned", hop_when="during", hop_fire=fire)
    latents, text = make(READER_LATENTS, **kw), make(**kw)
    tell(latents), tell(text)
    asked = [QUESTION, "What is the wifi password?"]
    a, b = latents.ask_many(asked), text.ask_many(asked)
    for x, y in zip(a, b):
        assert y.hop_steps == x.hop_steps == [0] and y.hop_added == x.hop_added > 0 and y.via == x.via
        assert [r.entry_id for r in y.recalled] == [r.entry_id for r in x.recalled]
        assert y.text == x.text and y.text_read["latent_text"] == x.text and y.text_read["words"] == words_of(text, y)
        assert y.call_prob == x.call_prob and y.call_fired == x.call_fired
    # The latent reader decoded and fetched exactly as on the latents arm; the text reader read its final entries.
    assert text.reader.inputs == latents.reader.inputs and text.reader.asked == latents.reader.asked
    assert text.text_reader.inputs == latents.reader.inputs


def test_the_calls_fetch_under_shape_t_is_the_text_readers_own_and_hands_it_words():
    q = {QUESTION: "padlock"}
    latents = make(READER_LATENTS, queries=q, hops="learned", hop_when="during", hop_fire="call:0.5")
    text = make(queries=q, own=True, hops="learned", hop_when="during", hop_fire="call:0.5")
    tell(latents), tell(text)
    a, b = latents.ask(QUESTION), text.ask(QUESTION)
    assert b.hop_added == a.hop_added > 0 and b.via == a.via and b.text == a.text
    assert text.text_reader.asked == latents.reader.asked            # its query read words, not latents
    assert text.text_reader.inputs == latents.reader.inputs           # the fetch handed it words, laid out in order
    assert text.reader.inputs == [] and text.reader.asked == []       # the latent reader neither decoded nor asked
    assert b.text_read["reads"] == TEXT_OWN and b.text_read["words"] == words_of(text, b)
    assert "latent_text" not in b.text_read


# ----- an entry with no words -----------------------------------------------------------------------------------

def test_an_entry_with_no_words_is_the_reconstructors_reconstruction_marked_in_one_batch():
    mind = make(keep=False)
    tell(mind, SISTER[:2])
    mind.keep_told_text = True
    tell(mind, SISTER[2:] + [PADLOCK])
    calls = []
    mind.reader.reconstruct_batch = lambda latents: calls.append(len(latents)) or [
        RECON + mind.encoder.text_of(z) for z in latents]
    a = mind.ask(QUESTION)
    assert [r.entry_id for r in a.recalled] == [0, 1, 2]
    assert a.text_read["as"] == [READ_RECONSTRUCTED, READ_RECONSTRUCTED, READ_WORDS]
    assert a.text_read["words"] == [RECON + SISTER[0], RECON + SISTER[1], SISTER[2]] and calls == [2]
    # A reconstructor given apart from the reader reconstructs for the text reader and nothing else.
    other = make(keep=False, reconstructor=Spy(TopicEncoder(), mark="[other] "))
    other.reconstructor.enc = other.encoder
    tell(other, SISTER[:1])
    assert other.ask(QUESTION).text_read["words"] == ["[other] " + SISTER[0]] and other.reader.reconstructed == 0
    assert other.explain(QUESTION)[0][1] == RECON + SISTER[0]      # /why is still the reader's


def test_a_pasted_lines_kept_words_are_read_and_a_told_archive_wins():
    mind = make()
    tell(mind, SISTER[:1])
    enc = mind.encoder
    pid = mind.memory.observe(enc.encode([SISTER[1]])[0], source="paste:7", kept_text="Sister's dog: Rex").entry_id
    a = mind.ask(QUESTION)
    held = dict(zip([r.entry_id for r in a.recalled], a.text_read["words"]))
    assert held[pid] == "Sister's dog: Rex" and held[0] == SISTER[0]


# ----- the checks ---------------------------------------------------------------------------------------------------

class Checked(Mind):
    """Records what the snap corrector and the attribute check were handed."""

    def _correct(self, questions, drafts, memories):
        self.corrected = [list(m) for m in memories]
        return super()._correct(questions, drafts, memories)

    def _attr_judge(self, questions, answers, memories):
        self.judged = [list(m) for m in memories]
        return [{"kept": True, "reason": "test", "top": 1.0, "best": 1.0} for _ in questions]


def _checked(checks_read=None, *, bind: bool = True, **kw) -> Mind:
    enc = TopicEncoder()
    mind = Checked(enc, Spy(enc), LatentMemory(enc.d_key, encoder_id=enc.encoder_id, config=MemoryConfig(min_count=1)),
                   keep_told_text=True, correct=CORRECT_SNAP, bind_check=bind,
                   **({"checks_read": checks_read} if checks_read else {}), **kw)
    # The attribute check after the binding one only where the binding check is off (a refusal is not judged); the
    # probe is not what is tested here, so `_attr_judge` is replaced and the flag set without one.
    mind.attr_check = not bind
    return mind


@pytest.mark.parametrize("bind", [True, False])
@pytest.mark.parametrize("checks_read", [None, CHECKS_RECONSTRUCTIONS])
def test_the_bind_snap_and_attr_checks_read_the_text_readers_words_or_fall_back_to_reconstructions(
        monkeypatch, checks_read, bind):
    import jepa.mind.bind as binder

    seen = []
    real = binder.check
    monkeypatch.setattr(binder, "check", lambda q, a, entries: seen.append(list(entries)) or real(q, a, entries))
    mind = _checked(checks_read, bind=bind, reader_form=READER_TEXT, text_reader=Spy(TopicEncoder(), "words"))
    tell(mind)
    a = mind.ask(QUESTION)
    want = a.text_read["words"] if checks_read is None else [RECON + w for w in a.text_read["words"]]
    assert a.text_read["checks"] == (checks_read or "words")
    assert mind.corrected == [want]
    assert (seen, getattr(mind, "judged", None)) == (([want], None) if bind else ([], [want]))
    assert mind.reader.reconstructed == (0 if checks_read is None else len(want))
    # At "latents" the checks reconstruct, as they always did.
    latents = _checked(bind=bind)
    tell(latents)
    latents.ask(QUESTION)
    assert latents.corrected[0][0].startswith(RECON)


# ----- row A54b's arm and mutants ------------------------------------------------------------------------------------

def test_t_recon_hands_every_entry_as_the_reconstruction():
    mind = make(text_words=TEXT_RECONSTRUCTIONS)
    tell(mind)
    a = mind.ask(QUESTION)
    assert a.text_read["as"] == [READ_RECONSTRUCTED] * 3 and a.text_read["words"] == [RECON + s for s in SISTER]
    assert a.text_read["words_from"] == TEXT_RECONSTRUCTIONS


def test_the_next_id_mutant_hands_each_entry_the_next_entrys_words_cyclic():
    mind = make(text_words=TEXT_NEXT_ID)
    tell(mind)
    a = mind.ask(QUESTION)
    every = mind.memory.words()
    order = sorted(every)
    nxt = {i: every[order[(order.index(i) + 1) % len(order)]] for i in order}
    assert a.text_read["words"] == [nxt[r.entry_id] for r in a.recalled] and a.text_read["as"] == [READ_NEXT_ID] * 3
    assert a.text_read["words"] != words_of(mind, a)


def test_the_rotated_mutant_reads_another_memorys_words_and_counts_its_fallback():
    mind = make(text_words=TEXT_ROTATED)
    tell(mind)
    first = mind.ask(QUESTION)
    assert first.text_read["words"] == [ROTATED_NONE_TEXT] * 3 and first.text_read["as"] == [READ_ROTATED_NONE] * 3
    # Asked again over the same memory, its own words are banked now and are still not drawn.
    again = mind.ask(QUESTION)
    assert again.text_read["as"] == [READ_ROTATED_NONE] * 3 and {t for _, t in mind._words_bank} == set(SISTER)
    banked = set(SISTER)
    mind.reset_memory()
    tell(mind, ["My sister moved to Bergen.", "My sister keeps bees."])
    a = mind.ask(QUESTION)
    assert a.text_read["as"] == [READ_ROTATED] * 2 and set(a.text_read["words"]) <= banked
    # ...and never this memory's own words, though it banked them for the next memory.
    assert not set(a.text_read["words"]) & set(words_of(mind, a))
    assert {"My sister moved to Bergen.", "My sister keeps bees."} <= {t for _, t in mind._words_bank}


# ----- the refusals --------------------------------------------------------------------------------------------------

def _base(**kw):
    enc = TopicEncoder()
    return enc, Spy(enc), LatentMemory(enc.d_key, encoder_id=enc.encoder_id), kw


@pytest.mark.parametrize("kw, why", [
    ({"answerer": BRIDGE, "bridge": object()}, "bridge answerer"),
    ({"compose": True}, "composition"),
    ({"consolidate_weights": True}, "weight edits"),
    ({"edit_weights": True}, "weight edits"),
    ({"clarify": True}, "clarify"),
    ({"tools": object()}, "tools"),
    ({"record_think": True}, "think dump"),
])
def test_text_is_refused_beside_every_setting_nobody_measured_it_with(kw, why):
    enc, latent, memory, _ = _base()
    with pytest.raises(ValueError, match=why):
        Mind(enc, latent, memory, reader_form=READER_TEXT, text_reader=Spy(enc, "words"), **kw)


def test_the_other_refusals_hold():
    enc, latent, memory, _ = _base()
    words = Spy(enc, "words")
    with pytest.raises(ValueError, match="reader_form is one of"):
        Mind(enc, latent, memory, reader_form="bytes")
    for kw in ({"text_reader": words}, {"reconstructor": latent}, {"text_reads": TEXT_OWN},
               {"text_words": TEXT_NEXT_ID}, {"checks_read": CHECKS_RECONSTRUCTIONS}):
        with pytest.raises(ValueError, match="only at reader_form='text'"):
            Mind(enc, latent, memory, **kw)
    with pytest.raises(TypeError, match="needs one"):
        Mind(enc, latent, memory, reader_form=READER_TEXT)
    with pytest.raises(ValueError, match="A54a"):
        Mind(enc, latent, memory, reader_form=READER_TEXT, text_reader=words, text_reads=TEXT_OWN)
    # Shape T reads the heads its rule reads: a hop-only text reader may fire at step 0 (A54a's label runs), and the
    # call rule needs a call head.
    hop_only = Spy(enc, "words", queries={QUESTION: "padlock"})
    hop_only.model = SimpleNamespace(cfg=SimpleNamespace(memory_form="text", max_entries=8), query_head=object(),
                                     call_head=None)
    during = dict(reader_form=READER_TEXT, text_reader=hop_only, text_reads=TEXT_OWN, hops="learned",
                  hop_when="during")
    Mind(enc, latent, memory, hop_fire="step:0", **during)
    with pytest.raises(ValueError, match="CallHead"):
        Mind(enc, latent, memory, hop_fire="call:0.5", **during)
    # The call's score-only path reads the hop's reader too: shape T's text reader's call head, not the latent one's.
    called = Spy(enc, "words", queries={QUESTION: "padlock"}, call=True)
    called.model = SimpleNamespace(cfg=SimpleNamespace(memory_form="text", max_entries=8), query_head=object(),
                                   call_head=object())
    bare = Spy(enc)
    bare.model = SimpleNamespace(cfg=SimpleNamespace(max_entries=8), query_head=None, call_head=None)
    assert Mind(enc, bare, memory, **{**during, "text_reader": called}, hop_fire="call:0.5", hop_max=0,
                record_call=True).record_call
    with pytest.raises(TypeError, match="cannot reconstruct"):
        Mind(enc, latent, memory, reader_form=READER_TEXT, text_reader=words, reconstructor=object())
    composing = LatentMemory(enc.d_key, encoder_id=enc.encoder_id, config=MemoryConfig(compose=True))
    with pytest.raises(ValueError, match="composition"):
        Mind(enc, latent, composing, reader_form=READER_TEXT, text_reader=words)
    for name, value in (("text_reads", "both"), ("text_words", "all"), ("checks_read", "neither")):
        with pytest.raises(ValueError, match=f"{name} is one of"):
            Mind(enc, latent, memory, reader_form=READER_TEXT, text_reader=words, **{name: value})
    # A text reader of another form, or reading fewer entries than the latent reader, is refused.
    other = SimpleNamespace(model=SimpleNamespace(cfg=SimpleNamespace(memory_form="latents", max_entries=8)))
    with pytest.raises(ValueError, match="not a text reader"):
        Mind(enc, latent, memory, reader_form=READER_TEXT, text_reader=other)
    narrow = SimpleNamespace(model=SimpleNamespace(cfg=SimpleNamespace(memory_form="text", max_entries=4)))
    wide = Spy(enc)
    wide.model = SimpleNamespace(cfg=SimpleNamespace(max_entries=8))
    with pytest.raises(ValueError, match="entries"):
        Mind(enc, wide, memory, reader_form=READER_TEXT, text_reader=narrow)
    # After construction: composition, tools, a per-call bridge answer, and the text reader's floors at "latents".
    mind = Mind(enc, latent, memory, reader_form=READER_TEXT, text_reader=words)
    with pytest.raises(ValueError, match="composition"):
        mind.set_compose(True)
    assert mind.set_compose(False) is False
    with pytest.raises(ValueError, match="tools"):
        mind.attach_tools()
    mind.bridge = object()
    with pytest.raises(ValueError, match="another mouth"):
        mind.ask(QUESTION, answerer=BRIDGE)
    with pytest.raises(ValueError, match="reads latents"):
        Mind(enc, latent, LatentMemory(enc.d_key, encoder_id=enc.encoder_id)).read_words(["q"], [[]])


def test_read_words_is_the_text_reader_over_what_it_is_handed():
    mind = make()
    assert mind.read_words(["Where?", "And?"], [["a", "b"], []]) == ["read: a | b", IDK]
    assert mind.text_reader.inputs == [("Where?", ["a", "b"]), ("And?", [])] and mind.reader.inputs == []
