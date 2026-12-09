"""Row A52 slices 1-3 inside `system.Mind`, `bridge.TextBridge` and `scripts/chat.py` (`docs/plan/a52-architecture.md`
§§1-3 and 6; decision 44; the registration in `docs/plan/endgame.md`, "A52 slices 1–3, pre-registered 2026-10-06").

Numpy only, on `test_mind_paste`'s stubs: a topic encoder (a text's key is its first topic word's axis plus a little of
its own noise, so a question finds the entries of its topic), a reader whose reconstruction is marked, a bridge over a
function that records every prompt, and a clock injected into the `Mind`. The guard over A1-A3 is `test_a52_guard.py`.

What each test would catch:

* a flag let through without its prerequisite, or one that reaches any path with it off -- a mark, a sidecar, a
  ``last_turn`` or ``Answer`` key, an encode, a prompt;
* marks that tick, date the wrong tick, or are lost by a save or a load, and a file the loader from before them cannot
  open;
* a card not made per paste, with the wrong date, size or key, a paste whose writes change, a store not saved, loaded,
  reset or backfilled, a part that loses its bytes to eviction, an overwrite, a supersession or a repaste, a deletion
  that misses the store or the gist, or one that reaches an overwritten line;
* a document view without its card line and date, a reading task on a turn that does not resolve to a document (a
  told turn's continuation included) or not on one that does, told memories or the self slot left out of it, a
  reference not resolved, rerouted or listed;
* a focus that does not lapse after three turns, on a closing remark or after two hours, or is not refreshed by a
  reading task;
* (A52's dev amendments, 2026-10-06) a reading task on a turn whose recall a told entry tops, a focus kept alive or
  brought back by a plain hit or the chat view it opened, a focus reading without the other documents the recall
  opened or a reference reading with them, a long document seeded with k lines, a margin variant asked by title, and
  a closing turn's later piece noted by the no-focus rule;
* a note not written past the gate, not named in the acknowledgement, not shown newest last with its date, shown to
  its own continuation, kept after it was forgotten, or collapsing its document's lines;
* (the read-only audit, 2026-10-06) a closing remark's turn ending with a focus (from a view its own continuation
  opened, or a reference inside it); "Good morning" in a story making "Good news, ..." a note; a widened window not
  said in the reading task; a reference under the recall floor resolved to a card, moving the focus; a deletion with
  the flags off not reaching a document store on disk (so the line comes back with them on), reaching it for a told
  entry, or touching the memory when the store cannot be read; and, with no store on disk, the flags-off path differing
  in any reply, prompt, deletion or byte of the memory file from the code committed before any A52 code.

Run 2026-10-06 in sandbox copies against these mutants of `system.py`, `memory.py` and `chat.py`: the empty-store
return dropped with an encode made; ``mark_wall`` ticking; the marks' header key always written; never read;
``tell_paste`` marking with the flag off; ``forget``'s store branch dropped; ``_recard`` skipped; the provenance read
after the deletion; a reading task whatever ``about_docs`` says; the focus hit not read; the told list emptied; the
listing dropped; the card head dropped; the focus never counted down; the closing remark and the two-hour gap
ignored; the note's gate kept; ``note_ack`` dropped; the view's note collapse dropped; ``_apart`` without notes;
``doc_cards``' paste-mode check dropped; the reroute by reference dropped; chat.py not passing ``--doc-cards``; and the
audit's: the closing turn's end branch dropped, a closing turn's reference taking the focus, the widened line not shown,
no floor or not the recall floor, no store looked for with the flags off, the store not saved back, ``load_memory`` not
naming the file, a told entry reaching the store -- all caught (57 of 57 with the other A52 test files' mutants).
"""
from __future__ import annotations

import hashlib
import importlib
import json
import random
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_mind_paste import DOOR, RECON, REPLY, SCRIPT, RefuseAll, make, system_of  # noqa: E402

import jepa.mind.docs as D  # noqa: E402
from jepa.mind.bridge import TextBridge  # noqa: E402
from jepa.mind.memory import LatentMemory, MemoryConfig  # noqa: E402
from jepa.mind.system import (ASK, CHAT, PASTE_DOC_MARK, PASTE_NOTE_TEXT, SELF_CHAT_MARK, TELL, Mind,  # noqa: E402
                              local_now, paste_source, said_path)
from jepa.mind.types import Encoded, Recall  # noqa: E402

UTC = timezone.utc
T0 = datetime(2025, 3, 4, 19, 40, tzinfo=UTC)
SLICE1 = {"wall_clock": True, "doc_cards": True}
SLICE12 = {**SLICE1, "doc_refs": True}
SLICE123 = {**SLICE12, "doc_notes": "rule"}
# The memory file the loader from before the marks was committed at (A52's set pinned, before any A52 code).
BEFORE_MARKS = "0fe0878"


class Clock:
    """The injected wall clock: aware, and moved only by the test."""

    def __init__(self, at: datetime = T0) -> None:
        self.now = at

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **kw) -> None:
        self.now += timedelta(**kw)


@pytest.fixture(autouse=True)
def focus_cut(monkeypatch):
    """Amendment 1b's cut at the recall floor, so these tests read the mechanism whatever cut the replay picked
    (`docs.FOCUS_READ_TAU`, pinned to its artefact by `test_a52_replay.py`); the cut itself is read in
    `test_a_focus_reading_needs_a_question_and_the_cut`."""
    monkeypatch.setattr(D, "FOCUS_READ_TAU", 0.5)


def mk(flags=SLICE123, *, clock: Clock | None = None, **kw) -> Mind:
    """`test_mind_paste.make` at ``paste_mode="document"`` with row A52's ``flags`` and a clock."""
    return make("document", **flags, clock=clock or Clock(), **kw)


def header(path) -> dict:
    with np.load(path) as z:
        return json.loads(z["header"].tobytes().decode("utf-8"))


def digest_less_marks(path) -> str:
    """`test_mind_paste.store_digest` with the wall-clock marks left out as well."""
    h = hashlib.sha256()
    with np.load(path) as z:
        for name in sorted(z.files):
            if name == "header":
                head = json.loads(z[name].tobytes().decode("utf-8"))
                head.pop("residence", None)
                head.pop("wall_marks", None)
                h.update(json.dumps(head, sort_keys=True).encode("utf-8"))
            else:
                h.update(name.encode() + np.ascontiguousarray(z[name]).tobytes())
    return h.hexdigest()


# ----- the settings ------------------------------------------------------------------------------------------------

def test_off_by_default_and_each_flag_refused_without_its_prerequisite():
    mind = make("document")
    assert mind.docs is None and mind.focus is None and not mind.wall_clock and mind.doc_cards is None
    assert not mind.doc_refs and mind.doc_notes is None and not {"docs", "wall_clock"} & set(mind.stats())
    refused = [
        (dict(wall_clock=True, doc_cards=True), "verbatim", "paste_mode='document'"),
        (dict(doc_cards=True), "document", "wall_clock=True"),
        (dict(wall_clock=True, doc_cards=True, paste_ask="note"), "document", "paste_ask"),
        (dict(wall_clock=True, doc_cards="rule"), "document", "doc_cards is False"),
        (dict(wall_clock=True, doc_refs=True), "document", "needs doc_cards"),
        (dict(**SLICE12, clarify=True), "document", "clarify"),
        (dict(**SLICE12, tools=object()), "document", "tools"),
        (dict(**SLICE1, doc_notes="rule"), "document", "needs doc_refs"),
        (dict(**SLICE12, doc_notes="sim"), "document", "sim:<tau>"),
        (dict(**SLICE12, doc_notes="rule", tell_voice="on"), "document", "voiced"),
    ]
    for kw, mode, why in refused:
        with pytest.raises(ValueError, match=why):
            make(mode, **kw)
    with pytest.raises(TypeError, match="callable"):
        make("document", wall_clock=True, clock="now")
    from test_mind_paste import TagReader, TopicEncoder
    enc = TopicEncoder()
    for kw in ({**SLICE1, "doc_cards": "model"}, {**SLICE12, "doc_notes": "margin:0"}):
        with pytest.raises(TypeError, match="write_many|choice_margins"):
            Mind(enc, TagReader(enc), LatentMemory(enc.d_key, encoder_id=enc.encoder_id), bridge=SimpleNamespace(),
                 paste_mode="document", **kw)
    with pytest.raises(ValueError, match="toolbox"):
        mk(SLICE12).attach_tools()
    on = mk(SLICE123)
    assert on.stats()["wall_clock"] is True
    assert on.stats()["docs"] == {"doc_cards": "head", "doc_refs": True, "doc_notes": "rule", "focus": None, "cards": 0,
                                  "units": 0, "notes_logged": 0, "backfilled": 0}


def test_the_clock_is_read_as_an_aware_datetime():
    mind = make("document", wall_clock=True, clock=lambda: datetime(2025, 3, 4))
    with pytest.raises(TypeError, match="aware"):
        mind.turn_detail("hello there", assistant=True)
    assert make("document", wall_clock=True).clock is local_now and local_now().tzinfo is not None


# ----- slice 1: wall-clock marks -------------------------------------------------------------------------------------

def test_marks_date_each_turns_ticks_in_both_stores_and_never_move_the_clock():
    clock = Clock()
    mind = mk(SLICE1, clock=clock, self_memory=True)
    mind.turn_detail("My sister lives in Oslo.", assistant=True)            # tick 1, at T0
    clock.advance(minutes=5)
    mind.turn_detail("hello there", assistant=True)                        # no told tick: its mark waits
    clock.advance(minutes=5)
    mind.turn_detail("My wifi is slow on Sundays.", assistant=True)        # tick 2, at T0 + 10 minutes
    later = (T0 + timedelta(minutes=10)).timestamp()
    assert mind.memory.wall_marks == [[1, T0.timestamp()], [2, later]]
    assert mind.memory.wall_at(0) is None and mind.memory.wall_at(1) == T0.timestamp()
    assert mind.memory.wall_at(2) == later and mind.memory.wall_at(99) == later
    assert mind.memory.dates(0) == (T0.timestamp(), T0.timestamp()) and mind.memory.dates(999) is None
    assert mind.said.wall_marks and mind.said.wall_marks[-1][1] == later       # the self store has its own
    now = mind.memory.now
    mind.memory.mark_wall(later + 60)
    assert mind.memory.now == now and mind.memory.wall_marks[-1] == [now + 1, later + 60]
    with pytest.raises(ValueError, match="finite"):
        mind.memory.mark_wall(float("nan"))


def test_marks_are_a_header_key_only_when_there_are_any(tmp_path):
    off, on = make("document"), mk(SLICE1)
    for name, mind in (("off", off), ("on", on)):
        mind.turn_detail("My sister lives in Oslo.", assistant=True)
        mind.save_memory(tmp_path / f"{name}.npz")
    assert "wall_marks" not in header(tmp_path / "off.npz") and header(tmp_path / "on.npz")["wall_marks"] == \
        on.memory.wall_marks
    enc_id = on.memory.encoder_id
    assert LatentMemory.load(tmp_path / "on.npz", encoder_id=enc_id).wall_marks == on.memory.wall_marks
    old = LatentMemory.load(tmp_path / "off.npz", encoder_id=enc_id)
    assert old.wall_marks == [] and old.dates(0) == (None, None)
    # The two files are the same memory but for the key.
    assert digest_less_marks(tmp_path / "off.npz") == digest_less_marks(tmp_path / "on.npz")


def _old_memory_module(tmp_path: Path):
    """``memory.py`` as committed before the marks (`BEFORE_MARKS`), with its three neighbours, as a package of its own."""
    pkg = tmp_path / "a52_before_marks"
    pkg.mkdir()
    for name in ("memory.py", "quant.py", "residence.py", "types.py"):
        got = subprocess.run(["git", "-C", str(ROOT), "show", f"{BEFORE_MARKS}:src/jepa/mind/{name}"],
                             capture_output=True, text=True)
        if got.returncode != 0:
            pytest.skip(f"{BEFORE_MARKS} is not in this clone")
        (pkg / name).write_text(got.stdout, encoding="utf-8")
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    sys.path.insert(0, str(tmp_path))
    try:
        return importlib.import_module("a52_before_marks.memory")
    finally:
        sys.path.remove(str(tmp_path))


def test_a_file_with_marks_opens_in_the_loader_from_before_them_and_the_reverse(tmp_path):
    old = _old_memory_module(tmp_path)
    try:
        assert not hasattr(old.LatentMemory, "mark_wall")
        on = mk(SLICE1)
        on.turn_detail("My sister lives in Oslo.", assistant=True)
        got = on.tell_paste(DOOR)
        on.save_memory(tmp_path / "new.npz")
        back = old.LatentMemory.load(tmp_path / "new.npz", encoder_id=on.memory.encoder_id)
        ids = [0, *got.entry_ids]
        assert back.now == on.memory.now and back.provenance(ids) == on.memory.provenance(ids)
        assert len(back.fast) == len(on.memory.fast) and back.stats()["n_stored"] == on.memory.stats()["n_stored"]
        back.save(tmp_path / "old.npz")                    # written by the loader from before: no marks
        reread = LatentMemory.load(tmp_path / "old.npz", encoder_id=on.memory.encoder_id)
        assert reread.wall_marks == [] and reread.provenance(ids) == on.memory.provenance(ids)
    finally:
        for name in [m for m in sys.modules if m.startswith("a52_before_marks")]:
            del sys.modules[name]


# ----- slice 1: the card -------------------------------------------------------------------------------------------------

def test_one_card_per_paste_dated_by_the_clock_and_the_writes_unchanged():
    clock = Clock()
    mind = mk(SLICE1, clock=clock)
    got = mind.tell_paste(DOOR)
    doc = mind.docs.get(got.paste)
    assert len(mind.docs) == 1 and mind.docs.of_paste(got.paste) is doc and mind.focus is None   # slice 1: no focus
    assert (doc.title, doc.kind, doc.title_from, doc.gist_from) == ("Door codes for the flat", "text", "text", "head")
    assert doc.gist == "The front door code is 1111. The kestrel shed code is 7316."
    assert doc.made_at == T0.timestamp() and doc.units == got.sentences and doc.entry_ids == got.entry_ids
    assert doc.n_words == len(DOOR.split()) and doc.n_tokens == len(" ".join(got.sentences).split())
    assert np.allclose(doc.unit_keys, np.stack([mind.memory.key(i) for i in got.entry_ids]))
    assert np.allclose(doc.card_key, mind.memory._unit(mind.encoder.encode([doc.card()])[0].key))
    assert mind.memory.dates(got.entry_ids[0]) == (T0.timestamp(), T0.timestamp())
    off = make("document")
    off_got = off.tell_paste(DOOR)
    assert [(w.action, w.entry_id) for w in off_got.writes] == [(w.action, w.entry_id) for w in got.writes]
    clock.advance(days=1)
    second = mind.tell_paste("Shed notes\nThe kestrel shed is painted green.")
    assert len(mind.docs) == 2 and mind.docs.get(second.paste).made_at == clock.now.timestamp()
    assert mind.tell_paste("   ").sentences == [] and len(mind.docs) == 2       # nothing pasted, no card


def test_the_store_is_saved_loaded_and_reset_with_the_memory_and_never_without_the_flag(tmp_path):
    mind = mk(SLICE12)
    got = mind.tell_paste(DOOR)
    path = tmp_path / "chat.npz"
    mind.save_memory(path)
    assert D.docs_path(path).is_file() and "wall_marks" in header(path)     # the paste's own mark
    other = mk(SLICE12)
    other.load_memory(path)
    assert [d.record() for d in other.docs] == [d.record() for d in mind.docs] and other.focus is None
    assert all(np.array_equal(a.unit_keys, b.unit_keys) and np.array_equal(a.card_key, b.card_key)
               for a, b in zip(other.docs, mind.docs))
    other.reset_memory()
    assert len(other.docs) == 0 and other.focus is None
    other.save_memory(path)                       # an empty store is saved too: a stale one cannot outlive a reset
    assert len(D.DocStore.load(D.docs_path(path))) == 0
    off = make("document")
    off.tell_paste(DOOR)
    off.save_memory(tmp_path / "off.npz")
    assert not D.docs_path(tmp_path / "off.npz").exists() and off.docs is None
    assert "wall_marks" not in header(tmp_path / "off.npz")
    assert got.paste == mind.docs.get(got.paste).doc_id


def test_a_memory_with_pastes_and_no_sidecar_is_backfilled_on_load(tmp_path):
    old = make("document")
    got = old.tell_paste(DOOR)
    old.tell("My sister lives in Oslo.")
    old.save_memory(tmp_path / "m.npz")
    mind = mk(SLICE1)
    mind.load_memory(tmp_path / "m.npz")
    (doc,) = list(mind.docs)
    assert doc.backfilled and doc.made_at is None and doc.units == got.sentences and doc.entry_ids == got.entry_ids
    assert doc.title == "Door codes for the flat" and np.linalg.norm(doc.card_key) == pytest.approx(1.0)
    plain = make("document")
    plain.tell("My sister lives in Oslo.")
    plain.save_memory(tmp_path / "plain.npz")
    mind.load_memory(tmp_path / "plain.npz")
    assert len(mind.docs) == 0


def test_the_store_keeps_every_part_whatever_the_memory_evicts():
    # Decision 44.3: nothing consolidates and every buffer entry falls under the eviction line at the first sleep.
    mind = mk(SLICE1, config=MemoryConfig(min_count=9, consolidate_on_recall=False, evict_below=50.0))
    got = mind.tell_paste(DOOR)
    assert mind.sleep().evicted == len(got.sentences)
    assert mind.memory.entries_from(paste_source(got.paste)) == []
    doc = mind.docs.get(got.paste)
    assert doc.units == got.sentences and mind.docs.index_lost(doc, mind.memory) == len(got.sentences)


def test_forget_reaches_the_store_and_forget_doc_takes_the_whole_document():
    mind = mk(SLICE123)
    got = mind.tell_paste(DOOR)
    doc = mind.docs.get(got.paste)
    line = got.entry_ids[1]                                    # "The front door code is 1111.", quoted by the gist
    assert mind.forget(line) and line not in doc.entry_ids and len(doc.unit_keys) == len(doc.units) == 4
    assert "1111" not in " ".join(doc.units) and "1111" not in doc.gist and "1111" not in doc.card()
    assert np.allclose(doc.card_key, mind.memory._unit(mind.encoder.encode([doc.card()])[0].key))
    # A pasted line a told sentence has overwritten is that sentence now: forgetting it keeps the pasted words.
    near = mk(SLICE1, spread=0.05)
    pasted = near.tell_paste("Shed notes\nThe kestrel shed code is 7316.")
    (w,) = near.tell("The kestrel shed code is 4242 now.")
    assert w.action == "updated" and w.entry_id == pasted.entry_ids[1]
    assert near.forget(w.entry_id) and near.docs.get(pasted.paste).units == pasted.sentences
    # A whole document: its pasted lines and its notes, out of the memory and the store; the focus with it.
    mind.turn_detail("they changed the kestrel garage code in the latest update", assistant=True)
    (note,) = mind.docs.get(got.paste).notes
    out = mind.forget_doc(got.paste)
    assert out == {"doc_id": got.paste, "title": "Door codes for the flat", "entries": 5}
    assert mind.docs.get(got.paste) is None and mind.focus is None
    assert mind.memory.entries_from(paste_source(got.paste)) == [] and mind.memory.entry(note["entry_id"]) is None
    assert mind.forget_doc(got.paste) is None
    with pytest.raises(ValueError, match="doc_cards"):
        make("document").forget_doc(1)


TOPIC_WORDS = ("kestrel", "wifi", "router", "bees", "sister", "padlock")


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_every_parts_bytes_stay_identical_through_tells_sleeps_overwrites_supersessions_and_pastes(seed):
    """The architecture's property (§3): the original is unchanged by construction. Random sequences of tells at pasted
    addresses (an overwrite in the buffer, a supersession at sleep), sleeps, new pastes and repastes; every part's
    words, entry ids and keys are the bytes they were at its paste. The sequence must have overwritten and superseded
    something, or it proves nothing."""
    rng = random.Random(seed)
    mind = mk(SLICE1, spread=0.05, config=MemoryConfig(min_count=1))
    blocks: list[str] = []
    snaps: dict[int, tuple] = {}

    def snap(doc):
        return ([list(p.units) for p in doc.parts], [list(p.entry_ids) for p in doc.parts], doc.unit_keys.tobytes())

    for step in range(60):
        op = rng.choice(["paste", "tell", "tell", "tell", "sleep", "repaste"]) if blocks else "paste"
        if op == "paste":
            words = rng.sample(TOPIC_WORDS, 3)
            block = "\n".join([f"Notes {step}"] + [f"The {w} value is {rng.randint(100, 999)}." for w in words])
            blocks.append(block)
            got = mind.tell_paste(block)
            snaps[got.paste] = snap(mind.docs.get(got.paste))
        elif op == "repaste":
            got = mind.tell_paste(rng.choice(blocks))
            snaps[got.paste] = snap(mind.docs.get(got.paste))
        elif op == "tell":
            mind.tell(f"The {rng.choice(TOPIC_WORDS)} value is {rng.randint(1000, 9999)} now.")
        else:
            mind.sleep()
        for doc in mind.docs:
            assert snap(doc) == snaps[doc.doc_id], (seed, step, op)
    counts = mind.memory.counts
    assert counts["updated"] > 0 and counts["superseded"] > 0 and counts["strengthened"] > 0
    assert any(mind.docs.index_lost(d, mind.memory) for d in mind.docs)


def test_slice_one_heads_the_chat_views_document_with_its_card_and_today():
    clock = Clock()
    mind = mk(SLICE1, clock=clock)
    got = mind.tell_paste(DOOR)
    clock.advance(days=2)
    _, answers, routes = mind.turn_detail("What is the kestrel shed code?", assistant=True)
    doc = mind.docs.get(got.paste)
    block = "\n".join([PASTE_DOC_MARK, D.card_line(doc, UTC), D.today_line(clock.now), *got.sentences])
    assert routes == [CHAT] and mind.prompts[-1][0]["role"] == "system" and block in system_of(mind)
    assert answers[0].paste["documents"][0]["doc"] == got.paste and "read" not in answers[0].paste
    off = make("document")
    off.tell_paste(DOOR)
    _, off_answers, _ = off.turn_detail("What is the kestrel shed code?", assistant=True)
    assert "\n".join([PASTE_DOC_MARK, *got.sentences]) in system_of(off)
    assert "doc" not in off_answers[0].paste["documents"][0] and "docs" not in off.last_turn


# ----- slice 2: references and focus ----------------------------------------------------------------------------------

def test_a_hit_on_the_focused_document_is_a_reading_task_and_the_told_memories_stay_in_it():
    """Amendment 1 (2026-10-06): a reading task when the focused document is the recall's top hit and no told entry
    outscores it. Under the topic encoder "What is the kestrel garage code?" recalls the told kestrel box above every
    line of the codes (0.78 against 0.75), so it is asked as the shipped line asks it, the focus counting down; "What's
    the kestrel garage code again?" recalls the garage line first (0.80 against 0.70): a reading task, the told
    memory and the self slot in it, and the focus refreshed."""
    clock = Clock()
    mind = mk(SLICE12, clock=clock, self_memory=True, self_verbatim=True, self_chat="verbatim")
    mind.tell("My kestrel box is in the loft.")
    got = mind.tell_paste(DOOR)
    assert mind.focus.doc_id == got.paste and mind.focus.why == "paste"
    _, _, routes = mind.turn_detail("What is the kestrel garage code?", assistant=True)
    rec = mind.last_turn["docs"]
    assert routes == [CHAT] and rec["reading"] == [] and got.paste in rec["hits"]
    assert mind.prompts[-1][0]["role"] == "system" and mind.focus.turns_left == 2      # a hit alone refreshes nothing
    _, answers, routes = mind.turn_detail("What's the kestrel garage code again?", assistant=True)
    (sent,) = mind.prompts[-1]
    doc = mind.docs.get(got.paste)
    text = sent["content"]
    assert routes == [CHAT] and sent["role"] == "user"
    assert text.startswith("\n".join([D.card_line(doc, UTC), D.today_line(clock.now), "", *got.sentences]))
    assert D.TOLD_HEAD in text and f"- {RECON}My kestrel box is in the loft." in text and SELF_CHAT_MARK in text
    assert text.endswith(f"What's the kestrel garage code again?\n\n{PASTE_NOTE_TEXT}") and D.NOTES_TEXT not in text
    read = answers[0].paste["read"]
    assert read["doc"] == got.paste and read["why"] == "focus" and len(read["told"]) == 2 and read["left_out"] == []
    assert read["others"] == [] and read["seeds"] == 4                  # one short document: the recall's k seeds it
    assert read["index_lost"] == 0 and answers[0].from_memory is None
    assert answers[0].reconstructed[0].startswith(D.card_line(doc, UTC))
    rec = mind.last_turn["docs"]
    assert rec["reading"] == [{"piece": "What's the kestrel garage code again?", "doc": got.paste, "why": "focus"}]
    assert rec["hits"] == [got.paste] and rec["focus_after"]["turns_left"] == 3


def test_every_turn_that_does_not_resolve_to_a_document_is_asked_as_with_the_flags_off():
    script = ["My sister lives in Oslo.", "Where does my sister live?", "hello there",
              "can you write a short note about my sister", "what is 12 times 12",
              "My wifi password is Quokka!Lantern9.", "What is my wifi password?"]
    off, on = make("document"), mk(SLICE123)
    for mind in (off, on):
        mind.tell_paste(DOOR)
    for line in script:
        n_off, n_on = len(off.prompts), len(on.prompts)
        r_off, a_off, routes_off = off.turn_detail(line, assistant=True)
        r_on, a_on, routes_on = on.turn_detail(line, assistant=True)
        assert (routes_on, r_on) == (routes_off, r_off), line
        assert on.prompts[n_on:] == off.prompts[n_off:], line
        assert on.last_turn["docs"]["reading"] == [] and all(a["doc"] is None for a in on.last_turn["docs"]["attach"])
        assert [a.paste for a in a_on] == [a.paste for a in a_off], line


def test_a_told_turns_continuation_is_never_a_reading_task():
    """A43 v2's continuation answers a told turn, which is not a question about the document: it is asked as the
    shipped line asks it, with the document's view in its system message, even when its recall hits the focus."""
    mind = mk(SLICE12, answer_tells="v2")
    got = mind.tell_paste(DOOR)
    mind.turn_detail("The kestrel shed is being repainted this week.", assistant=True)
    rec = mind.last_turn["docs"]
    assert mind.last_turn["answer_tells"]["continued"] and got.paste in rec["hits"] and rec["reading"] == []
    assert mind.prompts[-1][0]["role"] == "system" and PASTE_DOC_MARK in system_of(mind)
    # A note's own continuation is not shown the note: it is the message itself (A43's exclusion).
    noted = mk(SLICE123, answer_tells="v2")
    noted.tell_paste(DOOR)
    reply, _, _ = noted.turn_detail(NOTE, assistant=True)
    assert reply.startswith('Noted, about "Door codes for the flat". ') and D.NOTES_HEAD not in system_of(noted)
    assert PASTE_DOC_MARK in system_of(noted) and NOTE not in system_of(noted)      # the view is there, the note not
    noted.turn_detail("What is the kestrel garage code?", assistant=True)
    assert NOTE in noted.prompts[-1][-1]["content"]                 # a later turn reads it


def test_the_focus_lapses_after_three_turns_on_a_closing_remark_and_after_two_hours():
    clock = Clock()
    mind = mk(SLICE12, clock=clock)
    got = mind.tell_paste(DOOR)
    for left in (2, 1):
        mind.turn_detail("hello there", assistant=True)
        assert mind.focus.turns_left == left
    mind.turn_detail("What is the kestrel shed code?", assistant=True)          # a reading task refreshes it
    assert mind.last_turn["docs"]["reading"][0]["why"] == "focus"
    assert mind.focus.turns_left == 3 and mind.focus.doc_id == got.paste
    for _ in range(3):
        mind.turn_detail("hello there", assistant=True)
    assert mind.focus is None and mind.last_turn["docs"]["lapsed"] == "turns"
    closing, plain = mk(SLICE12, clock=clock, answer_tells="v2"), make("document", answer_tells="v2")
    for m in (closing, plain):
        m.tell_paste(DOOR)
    got = closing.turn_detail("nwm, cant talk rn sry", assistant=True)
    assert closing.focus is None and closing.last_turn["docs"]["lapsed"] == "closing"
    assert got[0] == plain.turn_detail("nwm, cant talk rn sry", assistant=True)[0]   # answered as without the flags
    assert closing.prompts == plain.prompts
    gap = mk(SLICE12, clock=clock)
    gap.tell_paste(DOOR)
    clock.advance(hours=2, minutes=1)
    gap.turn_detail("What is the kestrel shed code?", assistant=True)
    rec = gap.last_turn["docs"]
    assert rec["lapsed"] == "gap" and rec["reading"] == [] and gap.prompts[-1][0]["role"] == "system"
    # amendment 1: the chat view the recall opened does not bring the focus back, as it did before
    assert rec["opened"] == [gap.docs.docs[0].doc_id] and gap.focus is None and rec["focus_after"] is None


def test_a_reference_resolves_by_date_goes_to_chat_and_moves_the_focus():
    clock = Clock()
    mind = mk(SLICE12, clock=clock)
    first = mind.tell_paste(DOOR)
    clock.advance(days=6)
    second = mind.tell_paste("Shed notes\nThe kestrel shed is painted green.")
    assert mind.focus.doc_id == second.paste
    clock.advance(days=1)
    question = "Do you remember the kestrel text I pasted a week ago?"     # a kestrel line: the score clears the floor
    _, answers, routes = mind.turn_detail(question, assistant=True)
    rec = mind.last_turn["docs"]
    assert rec["resolved"] == first.paste and rec["ref"]["cue"] == "recall:remember"
    assert rec["resolution"]["candidates"] == 1 and rec["resolution"]["widened"] is False
    assert routes == [CHAT] and answers[0].paste["read"]["why"] == "reference"
    assert mind.focus.doc_id == first.paste and mind.focus.why == "reference"
    (sent,) = mind.prompts[-1]
    assert sent["content"].startswith(D.card_line(mind.docs.get(first.paste), UTC))
    assert rec["rerouted"] in ([], [{"piece": question, "why": "reference"}])


def test_a_question_routed_to_ask_is_sent_to_chat_by_its_reference_and_read_from_the_store():
    """The memory has evicted every line of the paste, so A42's rule finds nothing and the question is asked of the
    reader with the flags off; the reference finds the document in the store and it is read from there."""
    evicting = MemoryConfig(min_count=9, consolidate_on_recall=False, evict_below=50.0)
    question = "Where is the kestrel shed in the doc I pasted?"
    mind = mk(SLICE12, config=evicting)
    got = mind.tell_paste(DOOR)
    assert mind.sleep().evicted == len(got.sentences)
    _, answers, routes = mind.turn_detail(question, assistant=True)
    rec = mind.last_turn["docs"]
    assert rec["resolved"] == got.paste and routes == [CHAT]
    assert rec["rerouted"] == [{"piece": question, "why": "reference"}]
    assert "\n".join(got.sentences) in mind.prompts[-1][-1]["content"] and answers[0].paste["read"]["index_lost"] == 5
    off = make("document", config=evicting)
    off.tell_paste(DOOR)
    off.sleep()
    assert off.turn_detail(question, assistant=True)[2] == [ASK]


def test_a_reference_to_nothing_lists_what_was_pasted_on_the_chat_route():
    clock = Clock()
    mind = mk(SLICE12, clock=clock)
    mind.tell_paste(DOOR)
    clock.advance(days=1)
    _, answers, routes = mind.turn_detail("Do you remember the book I pasted in September?", assistant=True)
    rec = mind.last_turn["docs"]
    assert rec["named_none"] is True and rec["resolved"] is None and routes == [CHAT]
    line = D.NONE_MATCHED.format(listing=mind.docs.listing(UTC))
    assert line in system_of(mind) and answers[0].paste["listing"] is True and "read" not in answers[0].paste
    assert answers[0].reconstructed[-1] == line


# ----- the read-only audit's five fixes (2026-10-06) ----------------------------------------------------------------

STORY_CLOSING = ("The kestrel keeper\nShe climbed to the kestrel loft at dawn.\n"
                 "\"I can't talk now, the kestrel is loose,\" she said.\nShe ran down the stairs.")


def test_a_closing_remarks_lapse_holds_for_its_whole_turn():
    """Fix 1: the turn's own continuation opens the story (its recall finds the quoted line), and still nothing is in
    focus after the turn; a closing turn with no focus before it takes none either."""
    mind = mk(SLICE12, answer_tells="v2")
    got = mind.tell_paste(STORY_CLOSING)
    assert mind.focus.doc_id == got.paste
    mind.turn_detail("nwm, cant talk rn sry, the kestrel needs me", assistant=True)
    rec = mind.last_turn["docs"]
    assert got.paste in rec["opened"] and rec["lapsed"] == "closing"      # the continuation's view opened the story
    assert mind.focus is None and rec["focus_after"] is None                 # ...and it is not in focus after the turn
    assert rec["closing"] is True
    mind.turn_detail("brb, kestrel stuff", assistant=True)
    rec = mind.last_turn["docs"]
    assert got.paste in rec["opened"] and mind.focus is None and rec["closing"] is True
    mind.turn_detail("What is the kestrel keeper doing?", assistant=True)      # an ordinary turn opens its view...
    assert got.paste in mind.last_turn["docs"]["opened"] and mind.focus is None   # ...and no focus (amendment 1)
    mind.turn_detail("Do you remember the kestrel story I pasted?", assistant=True)   # a reference brings it back
    assert mind.focus.doc_id == got.paste and mind.focus.why == "reference"
    # Nor does a reference inside a closing turn give the focus back, even within the turn: the news after it, with an
    # update word, is told as before and not noted on the story.
    noting = mk(SLICE123)
    story = noting.tell_paste(STORY_CLOSING)
    noting.turn_detail("gtg. The kestrel text I pasted got an update.", assistant=True)
    rec = noting.last_turn["docs"]
    assert rec["closing"] is True and rec["resolved"] == story.paste and noting.focus is None
    assert [(a["doc"], a["why"]) for a in rec["attach"]] == [(None, "closing"), (None, "no focus")]
    assert noting.docs.get(story.paste).notes == []


def test_good_morning_in_a_focused_story_does_not_make_good_news_a_note():
    """Fix 2: "Good" opening quoted speech is no name, so "Good news, ..." has no anchor and is told as before."""
    mind = mk(SLICE123)
    got = mind.tell_paste('Chapter One\nShe said, "Good morning." Then Mara left for Varnholm.')
    mind.turn_detail("Good news, my sister had her baby.", assistant=True)
    (a,) = mind.last_turn["docs"]["attach"]
    (w,) = mind.last_turn["writes"]
    assert a["doc"] is None and a["why"] == "life" and mind.docs.get(got.paste).notes == []
    assert mind.memory.provenance([w["entry_id"]])[w["entry_id"]][0] == "told"


def test_a_widened_window_is_said_in_the_reading_task():
    """Fix 3: "3 days ago" holds nothing (the text came 5 days ago), the window widens once, and the view says so."""
    clock = Clock()
    mind = mk(SLICE12, clock=clock)
    got = mind.tell_paste(DOOR)
    clock.advance(days=5)
    _, answers, _ = mind.turn_detail("Do you remember the kestrel text I pasted 3 days ago?", assistant=True)
    rec = mind.last_turn["docs"]
    assert rec["resolution"]["widened"] is True and rec["resolved"] == got.paste
    line = D.WIDENED_LINE.format(when=D.when_text(T0.timestamp(), UTC))
    assert line in mind.prompts[-1][-1]["content"] and answers[0].paste["read"]["widened"] is True
    _, answers, _ = mind.turn_detail("Do you remember the kestrel text I pasted a week ago?", assistant=True)
    assert mind.last_turn["docs"]["resolution"]["widened"] is False and line not in mind.prompts[-1][-1]["content"]
    assert answers[0].paste["read"]["widened"] is False


def test_a_reference_under_the_floor_lists_what_was_pasted_and_moves_nothing():
    """Fix 4: no card scores at the recall floor for "the recipe text", so it names nothing that was pasted: the
    listing, no reading task, the focus where it was."""
    mind = mk(SLICE12)
    got = mind.tell_paste(DOOR)
    mind.turn_detail("hello there", assistant=True)
    _, answers, routes = mind.turn_detail("Do you remember the recipe text I pasted?", assistant=True)
    rec = mind.last_turn["docs"]
    assert rec["named_none"] is True and rec["resolved"] is None
    assert rec["resolution"]["below_floor"] is True and rec["resolution"]["floor"] == 0.5
    assert rec["resolution"]["scores"][0][1] < 0.5 and rec["reading"] == []
    assert routes == [CHAT] and answers[0].paste["listing"] is True and "read" not in answers[0].paste
    assert mind.focus.doc_id == got.paste and mind.focus.why == "paste"


# ----- the dev amendments, 2026-10-06 (phase 2: amendments 1, 4 and 7) ------------------------------------------------

SHED = "Shed notes\nThe kestrel shed is painted green.\nThe kestrel shed key hangs by the back door."


def test_a_focus_reading_shows_every_other_document_the_recall_opened():
    """Amendment 4: the shed notes are in focus and top the recall (0.80 against the codes' 0.76), so the turn is a
    reading task on them; the door codes, which the recall opened too, are shown after them, card and all, and not
    left out. A reading by reference still leaves the others out."""
    clock = Clock()
    mind = mk(SLICE12, clock=clock)
    door = mind.tell_paste(DOOR)
    clock.advance(days=1)
    shed = mind.tell_paste(SHED)
    question = "What colour is the kestrel shed painted?"
    _, answers, _ = mind.turn_detail(question, assistant=True)
    read = answers[0].paste["read"]
    assert read["doc"] == shed.paste and read["why"] == "focus" and read["left_out"] == []
    (sent,) = mind.prompts[-1]
    text = sent["content"]
    door_card, shed_card = (D.card_line(mind.docs.get(p.paste), UTC) for p in (door, shed))
    assert text.startswith(shed_card) and door_card in text and "The kestrel shed code is 7316." in text
    assert text.index(shed_card) < text.index(door_card) < text.index(question)
    assert len(read["others"]) == 1 and any(door_card in s for s in answers[0].reconstructed[1:])
    # by reference (by order, amendment 3): the codes are left out of the same question
    _, answers, _ = mind.turn_detail(f"In the newer one, {question[0].lower()}{question[1:]}", assistant=True)
    rec = mind.last_turn["docs"]
    assert rec["resolved"] == shed.paste and rec["reading"][0]["why"] == "reference"
    assert door_card not in mind.prompts[-1][-1]["content"] and answers[0].paste["read"]["others"] == []
    assert answers[0].paste["read"]["left_out"]                       # the recall opened the codes, and they stay out


def test_a_focus_reading_needs_a_question_and_the_cut(monkeypatch):
    """Amendment 1b (2026-10-07): the focused document on top of the recall reads only a turn that asks something, at a
    best score of at least `docs.FOCUS_READ_TAU`; None turns focus readings off, and a reference still reads. Each
    decision is recorded with its ingredients."""
    mind = mk(SLICE12)
    got = mind.tell_paste(DOOR)
    mind.turn_detail("ok, kestrel stuff later, night!", assistant=True)       # tops the recall, asks nothing
    rec = mind.last_turn["docs"]
    (check,) = rec["focus_checks"]
    assert check["top"] and not check["asks"] and not check["reads"] and rec["reading"] == []
    question = "What is the kestrel shed code?"
    for tau, reads in ((0.99, False), (0.5, True), (None, False)):     # the reading at 0.5 keeps the focus alive
        monkeypatch.setattr(D, "FOCUS_READ_TAU", tau)
        mind.turn_detail(question, assistant=True)
        (check,) = mind.last_turn["docs"]["focus_checks"]
        assert check["top"] and check["asks"] and check["tau"] == tau and check["reads"] is reads, tau
        assert (mind.last_turn["docs"]["reading"] != []) is reads and check["best"] > 0.5
    monkeypatch.setattr(D, "FOCUS_READ_TAU", None)
    mind.turn_detail(f"Do you remember the door codes I pasted? {question}", assistant=True)
    reading = mind.last_turn["docs"]["reading"]
    assert reading and all((r["doc"], r["why"]) == (got.paste, "reference") for r in reading)


def test_with_nothing_in_focus_the_rule_notes_the_one_document_a_piece_names_in_a_turn():
    """Amendment 5 inside the Mind: once the focus has lapsed, a told piece naming one document's title words is noted
    on it ("named:"), and the note brings the focus back; a piece naming no document is told as before."""
    mind = mk(SLICE123)
    got = mind.tell_paste(DOOR)
    for _ in range(3):
        mind.turn_detail("hello there", assistant=True)
    assert mind.focus is None
    mind.turn_detail("The door codes for the flat changed, the kestrel garage code is 4242 now.", assistant=True)
    (a,) = mind.last_turn["docs"]["attach"]
    assert a["doc"] == got.paste and a["why"].startswith("named:") and mind.docs.get(got.paste).notes
    assert mind.focus.doc_id == got.paste and mind.focus.why == "note"
    other = mk(SLICE123)
    other.tell_paste(DOOR)
    for _ in range(3):
        other.turn_detail("hello there", assistant=True)
    other.turn_detail("The bees are back in the garden.", assistant=True)
    assert [x["doc"] for x in other.last_turn["docs"]["attach"]] == [None] and other.focus is None


def test_a_long_document_seeds_its_reading_view_with_eight_lines():
    """Amendment 7: a document longer than its view (1,000 tokens) is seeded with its 8 best-matching lines, not the
    recall's k; one that fits is shown whole and seeded with k."""
    mind = mk(SLICE12)
    hives = "\n".join(f"The bees of hive {n} gave {n * 3} jars of honey in the summer of year {n}." for n in range(150))
    mind.tell_paste(hives)
    _, answers, _ = mind.turn_detail("How many jars did the bees of hive 70 give?", assistant=True)
    read = answers[0].paste["read"]
    assert read["why"] == "focus" and read["seeds"] == D.LONG_SEED_LINES == 8
    assert len(read["document"]["hits"]) == 8 and not read["document"]["whole"]
    small = mk(SLICE12)
    small.tell_paste(DOOR)
    _, answers, _ = small.turn_detail("What is the kestrel shed code?", assistant=True)
    assert answers[0].paste["read"]["seeds"] == small.k and answers[0].paste["read"]["document"]["whole"]


def test_a_forget_with_the_flags_off_reaches_the_sidecar_so_the_line_cannot_come_back(tmp_path):
    """Fix 5: a memory saved with a document store, opened with the flags off; forgetting a pasted line takes its words
    out of the store on disk, so a later load with the flags on does not bring them back. A told entry forgotten the
    same way leaves the store as it was."""
    path = tmp_path / "chat.npz"
    on = mk(SLICE1)
    on.tell("My sister lives in Oslo.")
    got = on.tell_paste(DOOR)
    on.save_memory(path)
    before = D.DocStore.load(D.docs_path(path)).get(got.paste).record()
    off = make("document")
    off.load_memory(path)
    assert off.forget(0) and D.DocStore.load(D.docs_path(path)).get(got.paste).record() == before   # a told entry
    line = got.entry_ids[1]                                          # "The front door code is 1111."
    assert off.forget(line) and off.docs is None and off.memory.entry(line) is None
    kept = D.DocStore.load(D.docs_path(path)).get(got.paste)
    assert "The front door code is 1111." not in kept.units and line not in kept.entry_ids and "1111" not in kept.gist
    off.save_memory(path)
    again = mk(SLICE1)
    again.load_memory(path)
    assert "The front door code is 1111." not in again.docs.get(got.paste).units
    assert again.docs.get(got.paste).units == [u for u in got.sentences if "1111" not in u]


def test_a_store_that_cannot_be_read_refuses_a_pasted_lines_deletion_whole_and_a_told_one_never_reads_it(tmp_path):
    """Fix 5's order: the store is read before the memory is touched, so a store of another backbone refuses the
    deletion of a pasted line with the memory unchanged; a told entry's deletion never reads the store at all."""
    from jepa.mind.memory import EncoderMismatch

    path = tmp_path / "chat.npz"
    on = mk(SLICE1)
    on.tell("My sister lives in Oslo.")
    got = on.tell_paste(DOOR)
    on.save_memory(path)
    other = D.DocStore.load(D.docs_path(path))
    other.key_id = "another-backbone|cls"
    other.save(D.docs_path(path))
    off = make("document")
    off.load_memory(path)
    with pytest.raises(EncoderMismatch):
        off.forget(got.entry_ids[1])
    assert off.memory.entry(got.entry_ids[1]) is not None
    assert off.forget(0) and off.memory.entry(0) is None


def test_chat_forget_with_the_flags_off_reaches_the_sidecar(tmp_path, monkeypatch):
    path = tmp_path / "chat.npz"
    on = mk(SLICE1)
    got = on.tell_paste(DOOR)
    on.save_memory(path)
    chat = DocChat(tmp_path, monkeypatch)
    report, _ = chat(*BRIDGE, "--memory", str(path), lines=[f"/forget {got.entry_ids[1]}"])
    assert report["transcript"][0]["reply"] == f"  entry #{got.entry_ids[1]} is gone" and chat.mind.docs is None
    assert "The front door code is 1111." not in D.DocStore.load(D.docs_path(path)).get(got.paste).units


def _base_package(tmp_path: Path):
    """`src/jepa` as committed before any A52 code (`BEFORE_MARKS`), as a package of its own name."""
    import io
    import tarfile

    got = subprocess.run(["git", "-C", str(ROOT), "archive", "--format=tar", BEFORE_MARKS, "src/jepa"],
                         capture_output=True)
    if got.returncode != 0:
        pytest.skip(f"{BEFORE_MARKS} is not in this clone")
    with tarfile.open(fileobj=io.BytesIO(got.stdout)) as tar:
        tar.extractall(tmp_path, filter="data")
    (tmp_path / "src" / "jepa").rename(tmp_path / "a52_base_jepa")
    sys.path.insert(0, str(tmp_path))
    try:
        return (importlib.import_module("a52_base_jepa.mind.system"), importlib.import_module("a52_base_jepa.mind.memory"),
                importlib.import_module("a52_base_jepa.mind.bridge"))
    finally:
        sys.path.remove(str(tmp_path))


def _off_session(system, memory, bridge, path: Path) -> dict:
    """One flags-off session, on whichever code is handed in: tells, a paste, questions, a save (which names the file),
    three forgets (a pasted line, a told entry, an id nobody holds), another question and a save."""
    from test_mind_paste import TagReader, TopicEncoder, store_digest, words

    enc, prompts = TopicEncoder(), []

    def generate(messages):
        prompts.append(messages)
        return REPLY

    mind = system.Mind(enc, TagReader(enc), memory.LatentMemory(enc.d_key, encoder_id=enc.encoder_id),
                       bridge=bridge.TextBridge(model_id="fake/instruct", generate_fn=generate, count_tokens=words),
                       paste_mode="document")
    out = [mind.turn_detail("My sister lives in Oslo.", assistant=True)[0]]
    got = mind.tell_paste(DOOR)
    out.append(mind.turn_detail("What is the kestrel shed code?", assistant=True)[0])
    mind.save_memory(path)
    out.append([mind.forget(got.entry_ids[1]), mind.forget(0), mind.forget(999)])
    out.append(mind.turn_detail("What is the kestrel garage code?", assistant=True)[0])
    mind.save_memory(path)
    return {"out": out, "prompts": prompts, "store": store_digest(path),
            "files": sorted(p.name for p in path.parent.iterdir())}


def test_with_no_sidecar_the_flags_off_path_is_the_code_before_a52(tmp_path):
    """Fix 5's other half: with no document store on disk, a forget with the flags off is the call it always was --
    the same replies, prompts, forgets and memory file as the code committed before any A52 code, and no file more."""
    base = _base_package(tmp_path / "base_code")
    try:
        (tmp_path / "old").mkdir()
        (tmp_path / "new").mkdir()
        old = _off_session(*base, tmp_path / "old" / "chat.npz")
        import jepa.mind.bridge as bridge_now
        import jepa.mind.memory as memory_now
        import jepa.mind.system as system_now

        new = _off_session(system_now, memory_now, bridge_now, tmp_path / "new" / "chat.npz")
        assert new == old and new["files"] == ["chat.npz"] and new["out"][2] == [True, True, False]
    finally:
        for name in [m for m in sys.modules if m.startswith("a52_base_jepa")]:
            del sys.modules[name]


def replay(mind: Mind, tmp_path: Path, name: str) -> dict:
    """`test_mind_paste.SCRIPT` as chat.py runs it, and everything it leaves, with the marks apart."""
    history, out, records = [], [], []
    for line in SCRIPT:
        reply, answers, routes = mind.turn_detail(line, history=history[-6:], assistant=True)
        if any(r != TELL for r in routes):
            history.append((line, reply))
        out.append((reply, routes, sorted(k for k in mind.last_turn if k != "docs"),
                    [(a.route, a.text, a.reconstructed, a.bridge_collapsed, a.from_memory, a.paste) for a in answers]))
        if "docs" in mind.last_turn:
            records.append(mind.last_turn["docs"])
    path = tmp_path / f"{name}.npz"
    mind.save_memory(path)
    side = D.docs_path(path)
    return {"turns": out, "prompts": list(mind.prompts), "encodes": mind.encoder.calls,
            "reader": (list(mind.reader.answered), mind.reader.reconstructed), "store": digest_less_marks(path),
            "said": digest_less_marks(said_path(path)) if mind.said is not None else None,
            "marks": "wall_marks" in header(path), "sidecar": len(D.DocStore.load(side)) if side.exists() else None,
            "records": records, "stats": sorted(mind.stats())}


@pytest.mark.parametrize("kw", [{}, {"whole_turn": "v1.2", "answer_tells": "v2"},
                                {"self_memory": True, "self_verbatim": True, "self_chat": "verbatim"}])
@pytest.mark.parametrize("flags", [SLICE1, SLICE12, SLICE123])
def test_with_the_flags_on_and_no_paste_every_turn_is_the_turn_it_was_and_nothing_more_is_encoded(tmp_path, kw, flags):
    off = replay(make("document", **kw), tmp_path, "off")
    on = replay(mk(flags, **kw), tmp_path, "on")
    for k in ("turns", "prompts", "encodes", "reader", "store", "said"):
        assert on[k] == off[k], k
    assert on["marks"] and not off["marks"] and on["sidecar"] == 0 and off["sidecar"] is None
    assert off["records"] == [] and set(on["stats"]) - set(off["stats"]) == {"docs", "wall_clock"}
    assert len(on["records"]) == (len(SCRIPT) if "doc_refs" in flags else 0)
    for rec in on["records"]:
        assert rec["store"] == 0 and rec["focus_before"] is None and rec["focus_after"] is None and rec["ref"] is None
        assert not (rec["hits"] or rec["opened"] or rec["reading"] or rec["attach"] or rec["rerouted"])


# ----- slice 3: notes ----------------------------------------------------------------------------------------------------

NOTE = "they changed the kestrel garage code in the latest update, it is 4242 now."


def test_a_told_piece_about_the_focused_document_is_a_note_past_the_gate_named_in_the_acknowledgement():
    clock = Clock()
    mind = mk(SLICE123, clock=clock, gate=RefuseAll())
    got = mind.tell_paste(DOOR)
    clock.advance(minutes=3)
    reply, answers, routes = mind.turn_detail(NOTE, assistant=True)
    assert reply == 'Noted, about "Door codes for the flat".' and routes == [TELL] and answers == []
    (w,) = mind.last_turn["writes"]
    eid = w["entry_id"]
    assert (w["action"], w["route"], w["sentence"]) == ("stored", TELL, NOTE)
    assert mind.memory.provenance([eid]) == {eid: (D.note_source(got.paste), NOTE)}
    assert mind.docs.get(got.paste).notes == [{"entry_id": eid, "at": clock.now.timestamp(),
                                               "at_iso": clock.now.isoformat()}]
    assert mind.last_turn["docs"]["attach"] == [{"piece": NOTE, "doc": got.paste, "why": "anchor:update",
                                                "score": None, "entry_id": eid}]
    # A piece with no anchor is told as it always was, and the gate refuses it.
    _, _, routes = mind.turn_detail("My sister lives in Oslo.", assistant=True)
    assert routes == [CHAT] and mind.last_turn["docs"]["attach"][0]["why"] == "life"
    # With the flags off, the gate refuses the note too.
    off = make("document", gate=RefuseAll())
    off.tell_paste(DOOR)
    assert off.turn_detail(NOTE, assistant=True)[2] == [CHAT]


def test_the_view_shows_the_newest_note_on_each_topic_dated_last_with_the_registered_sentence():
    clock = Clock()
    mind = mk(SLICE123, clock=clock, spread=0.05)
    got = mind.tell_paste(DOOR)
    said = {}
    for note in ("the bees chapter got an update: three hives now.", "another update, the bees are down to two hives.",
                 "the router chapter was updated as well."):
        clock.advance(hours=1)
        mind.turn_detail(note, assistant=True)
        said[note] = (mind.last_turn["writes"][0]["entry_id"], clock.now)
    _, answers, _ = mind.turn_detail("What is the kestrel garage code?", assistant=True)
    text = mind.prompts[-1][-1]["content"]
    (bees_old, _), (bees, bees_at), (router, router_at) = said.values()
    assert bees_old == bees                       # the second note on the bees changed the first in place
    notes = [D.NOTES_HEAD, f"- {D.when_text(bees_at.timestamp(), UTC)}: another update, the bees are down to two hives.",
             f"- {D.when_text(router_at.timestamp(), UTC)}: the router chapter was updated as well."]
    assert "\n".join(notes) in text and "three hives" not in text
    assert text.endswith(f"{PASTE_NOTE_TEXT}\n\n{D.NOTES_TEXT}")
    assert answers[0].paste["read"]["notes"] == [bees, router]
    assert [n["entry_id"] for n in mind.docs.get(got.paste).notes] == [bees, router]
    # A forgotten note leaves the card the next time it is read.
    mind.forget(router)
    mind.turn_detail("What is the kestrel garage code?", assistant=True)
    assert "router chapter" not in mind.prompts[-1][-1]["content"]
    assert [n["entry_id"] for n in mind.docs.get(got.paste).notes] == [bees]
    # Two notes on one topic at two addresses (key cosine 0.92: under the write rule's 0.95, over sleep's 0.90): the
    # view's own collapse shows the newer alone.
    doc, axis = mind.docs.get(got.paste), np.eye(32, dtype=np.float32)
    first, second = axis[20], (axis[20] + 0.43 * axis[21]) / np.linalg.norm(axis[20] + 0.43 * axis[21])
    assert 0.9 <= float(first @ second) < 0.95
    for text, key, seed in (("the first ending was cut.", first, 1), ("the final ending: Mara lives.", second, 2)):
        clock.advance(hours=1)
        mind._tell_note(text, doc, Encoded(key, np.random.default_rng(seed).normal(size=(2, 8)).astype(np.float16)))
    mind.turn_detail("What is the kestrel garage code?", assistant=True)
    text = mind.prompts[-1][-1]["content"]
    assert "the final ending: Mara lives." in text and "the first ending was cut." not in text


def test_a_note_is_grouped_with_its_documents_lines_and_never_collapses_them():
    mind = mk(SLICE123)
    got = mind.tell_paste(DOOR)
    mind.turn_detail(NOTE, assistant=True)
    note = mind.last_turn["writes"][0]["entry_id"]
    z = np.zeros((2, 8), np.float16)
    recalls = [Recall(entry_id=i, sim=1.0, store="fast", latents=z, t_first=0, t_last=0)
               for i in (got.entry_ids[2], note)]
    assert mind._apart(recalls) == {got.entry_ids[2]: got.paste, note: got.paste}
    assert make("document")._apart(recalls[:1]) == {}


def test_the_sim_and_margin_variants_attach_at_their_cut():
    sim = mk({**SLICE12, "doc_notes": "sim:0.6"})
    got = sim.tell_paste(DOOR)
    sim.turn_detail("the kestrel lock was swapped last night.", assistant=True)
    (a,) = sim.last_turn["docs"]["attach"]
    assert a["doc"] == got.paste and a["why"] == "sim" and a["score"] > 0.6
    sim.turn_detail("the bees are back.", assistant=True)
    assert sim.last_turn["docs"]["attach"][0]["why"] == "below"
    sim.turn_detail("My sister lives in Oslo.", assistant=True)
    assert sim.last_turn["docs"]["attach"][0]["why"] == "life"
    # amendment 5: the margin variant asks one choice among the candidates' card lines, read by choice_margins
    clock = Clock()
    margin = mk({**SLICE12, "doc_notes": "margin:0"}, clock=clock)
    got = margin.tell_paste(DOOR)
    asked = []

    def choice(text, labels):
        asked.append((text, list(labels)))
        return [1.0 if "kestrel" in text.split("Now they wrote this message:")[1] else -1.0 for _ in labels]

    margin.bridge.choice_margins = choice
    margin.turn_detail("the kestrel lock was swapped last night.", assistant=True)
    assert margin.last_turn["docs"]["attach"][0]["doc"] == got.paste
    doc = margin.docs.get(got.paste)
    assert asked[-1] == D.attach_question("the kestrel lock was swapped last night.", [doc], UTC)
    assert D.card_line(doc, UTC)[1:-1] in asked[-1][0]
    margin.turn_detail("the bees are back.", assistant=True)
    assert margin.last_turn["docs"]["attach"][0]["why"] == "below"


# ----- the bridge -----------------------------------------------------------------------------------------------------

def test_the_model_gist_is_one_unclocked_call_at_its_budget_and_a_failure_keeps_the_rule_card():
    mind = mk({**SLICE1, "doc_cards": "model"})
    seen = []
    plain = mind.bridge.generate_fn

    def generate(messages):
        b = mind.bridge
        seen.append((b.max_new_tokens, b.max_seconds, b.batch_size))
        return plain(messages)

    mind.bridge.generate_fn = generate
    mind.bridge.max_seconds = 1.8
    got = mind.tell_paste(DOOR)
    doc = mind.docs.get(got.paste)
    assert seen == [(D.GIST_NEW_TOKENS, None, 1)] and mind.bridge.max_seconds == 1.8
    assert (doc.gist, doc.gist_from, doc.title_from) == (REPLY, "model", "text")
    assert mind.prompts[-1] == [{"role": "user", "content": D.GIST_PROMPT.format(what="all of",
                                                                                 text="\n".join(got.sentences))}]
    assert np.allclose(doc.card_key, mind.memory._unit(mind.encoder.encode([doc.card()])[0].key))
    mind.bridge.generate_fn = lambda messages: "Title: The flat's codes\nGist: Door codes for a flat."
    long = mind.tell_paste("The front door code is 1111 and the kestrel shed code is 7316 and more besides.")
    card = mind.docs.get(long.paste)
    assert (card.title, card.title_from, card.gist) == ("The flat's codes", "model", "Door codes for a flat.")

    def broken(messages):
        raise RuntimeError("no model")

    mind.bridge.generate_fn = broken
    kept = mind.docs.get(mind.tell_paste("Shed notes\nThe kestrel shed is green.").paste)
    assert (kept.gist, kept.gist_from) == ("The kestrel shed is green.", "head")


class ChoiceTok:
    """A tokenizer that records how the choice's prompt was rendered, writes each digit as one token id (its value plus
    100), as Qwen's does, and any other text as one id a word."""

    def __init__(self) -> None:
        self.rendered: list = []

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kw):
        self.rendered.append((messages, add_generation_prompt, kw))
        return "PROMPT:" + messages[-1]["content"]

    def __call__(self, text, add_special_tokens=False, **kw):
        text = str(text)
        return {"input_ids": [100 + int(c) for c in text] if text.isdigit() else [1] * len(text.split())}


def test_the_choice_margins_read_each_label_on_one_prompt_with_thinking_off(monkeypatch):
    """Amendment 5: the attach question's answer read as each candidate number's first-token margin, the question the
    user's turn, no tools, thinking off whatever the bridge's own setting; a label that is not one token, a prompt past
    the cap, and a bridge with no model are refused."""
    import jepa.mind.bridge as B
    import jepa.mind.lm_state as L

    read: list = []

    def margin(model, prompt, token_id):
        read.append((prompt, token_id))
        return {101: 2.5, 102: -1.0}[token_id]

    monkeypatch.setattr(L, "first_token_margin", margin)
    bridge = TextBridge(model_id="stub", generate_fn=lambda m: "")
    tok = ChoiceTok()
    bridge._model, bridge._tokenizer = object(), tok
    bridge.think = True
    assert bridge.choice_margins("Which document?", ["1", "2"]) == [2.5, -1.0]
    ((messages, gen, kw),) = tok.rendered
    assert messages == [{"role": "user", "content": "Which document?"}] and gen is True
    assert kw == {"enable_thinking": False}
    assert read == [("PROMPT:Which document?", 101), ("PROMPT:Which document?", 102)]
    with pytest.raises(ValueError, match="one token"):
        bridge.choice_margins("Which document?", ["10"])
    with pytest.raises(B.HeadInputTooLong):
        bridge.choice_margins("word " * (B.CALL_MARGIN_MAX_LEN + 1), ["1"])
    with pytest.raises(ValueError, match="loaded model"):
        TextBridge(model_id="stub", generate_fn=lambda m: "").choice_margins("Which?", ["1"])


# ----- scripts/chat.py --------------------------------------------------------------------------------------------------

class DocChat:
    """`chat.main` with `Mind.load` stood in by a `test_mind_paste` stub built with the flags it was given (as
    `test_chat_paste.Chat` does) and a fixed clock; ``calls`` keeps every chat call."""

    def __init__(self, tmp_path: Path, monkeypatch):
        torch = SimpleNamespace(get_num_threads=lambda: 1, set_num_threads=lambda n: None,
                                cuda=SimpleNamespace(is_available=lambda: False))
        utils = ModuleType("transformers.utils")
        utils.logging = SimpleNamespace(disable_progress_bar=lambda: None)
        monkeypatch.setitem(sys.modules, "torch", torch)
        monkeypatch.setitem(sys.modules, "transformers", ModuleType("transformers"))
        monkeypatch.setitem(sys.modules, "transformers.utils", utils)
        from test_chat_paste import CH, TagReader, TopicEncoder

        self.ch, self.tmp, self.loads, self.calls, self.mind = CH, tmp_path, [], [], None

        def generate(messages):
            self.calls.append(messages)
            return REPLY

        def load(cls, checkpoint, **kwargs):
            self.loads.append(kwargs)
            enc = TopicEncoder()
            keep = ("paste_mode", "wall_clock", "doc_cards", "doc_refs", "doc_notes")
            self.mind = Mind(enc, TagReader(enc), LatentMemory(enc.d_key, encoder_id=enc.encoder_id),
                             bridge=TextBridge(model_id="fake/instruct", generate_fn=generate), clock=Clock(),
                             **{k: v for k, v in kwargs.items() if k in keep})
            if kwargs.get("memory_path") and Path(kwargs["memory_path"]).is_file():
                # As `Mind.load` opens the file it is given, with its self store and document store.
                self.mind.load_memory(kwargs["memory_path"])
            return self.mind

        monkeypatch.setattr(Mind, "load", classmethod(load))

    def __call__(self, *argv: str, lines) -> tuple[dict, str]:
        script, metrics, transcript = self.tmp / "run.txt", self.tmp / "run.json", self.tmp / "run.md"
        script.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
        assert self.ch.main(["--checkpoint", "stub.pt", "--script", str(script), "--metrics", str(metrics),
                             "--transcript", str(transcript), "--quiet", *argv]) == 0
        return json.loads(metrics.read_text(encoding="utf-8")), transcript.read_text(encoding="utf-8")


BRIDGE = ("--bridge-lm", "fake/instruct", "--paste-mode", "document")


@pytest.mark.parametrize("argv, why", [
    (("--doc-cards",), "--paste-mode document"),
    (("--bridge-lm", "fake/instruct", "--paste-mode", "verbatim", "--wall-clock", "--doc-cards"),
     "--paste-mode document"),
    ((*BRIDGE, "--doc-cards"), "--wall-clock"),
    ((*BRIDGE, "--wall-clock", "--doc-refs"), "--doc-cards"),
    ((*BRIDGE, "--wall-clock", "--doc-cards", "--doc-refs", "--tools"), "not with --clarify or --tools"),
    ((*BRIDGE, "--wall-clock", "--doc-cards", "--doc-notes", "rule"), "--doc-refs"),
    ((*BRIDGE, "--wall-clock", "--doc-cards", "--doc-refs", "--doc-notes", "sim"), "sim:<tau>"),
])
def test_chat_refuses_each_flag_without_its_prerequisite_before_the_load(tmp_path, monkeypatch, capsys, argv, why):
    chat = DocChat(tmp_path, monkeypatch)
    with pytest.raises(SystemExit) as refused:
        chat(*argv, lines=["hello there"])
    assert refused.value.code == 2 and why in capsys.readouterr().err and chat.loads == []


def test_chat_names_the_title_lists_the_documents_and_forgets_a_whole_one(tmp_path, monkeypatch):
    chat = DocChat(tmp_path, monkeypatch)
    lines = ["/paste", *DOOR.splitlines(), "/end", "/docs", "What is the kestrel shed code?", "/forget doc 1",
             "/docs", "/help"]
    report, text = chat(*BRIDGE, "--wall-clock", "--doc-cards", "--doc-refs", "--doc-notes", "rule", lines=lines)
    flags = ("wall_clock", "doc_cards", "doc_refs", "doc_notes")
    assert {k: chat.loads[-1][k] for k in flags} == {"wall_clock": True, "doc_cards": "head", "doc_refs": True,
                                                       "doc_notes": "rule"}
    paste, listing, asked, forgot, empty, helped = report["transcript"]
    assert paste["reply"] == 'Kept what you pasted, word for word: "Door codes for the flat", 5 entries (paste 1).'
    assert paste["paste"]["doc"]["title"] == "Door codes for the flat"
    assert '#1 "Door codes for the flat" -- text, pasted Tuesday 4 March 2025, 19:40, 5 lines' in listing["reply"]
    assert "in focus: #1 (paste" in listing["reply"]
    assert asked["docs"]["reading"][0]["doc"] == 1 and chat.calls[-1][-1]["role"] == "user"
    assert forgot["reply"] == '  document #1 "Door codes for the flat" is gone, with 5 entries'
    assert empty["reply"] == "  no document has been pasted" and "/forget doc <id>" in helped["reply"]
    config = report["config"]
    assert config["wall_clock"] is True and config["doc_cards"] == "head" and config["docs"]["cards"] == 0


def test_chat_without_the_flags_has_no_docs_command_and_records_nothing_new(tmp_path, monkeypatch):
    chat = DocChat(tmp_path, monkeypatch)
    report, _ = chat(*BRIDGE, lines=["/paste", *DOOR.splitlines(), "/end", "/docs", "/forget doc 1",
                                     "What is the kestrel shed code?"])
    paste, docs, forgot, asked = report["transcript"]
    assert paste["reply"] == "Kept what you pasted, word for word: 5 entries (paste 1)." and "doc" not in paste["paste"]
    assert docs["reply"] == "  unknown command /docs; /help lists them"
    assert forgot["reply"] == "  /forget needs an entry id, got 'doc 1'" and "docs" not in asked
    assert not {"wall_clock", "doc_cards", "docs"} & set(report["config"])
    assert not {"wall_clock", "doc_cards", "doc_refs", "doc_notes"} & set(chat.loads[-1])
