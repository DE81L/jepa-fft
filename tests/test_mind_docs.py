"""Row A52's document store and its rules (`jepa.mind.docs`; `docs/plan/a52-architecture.md` §§1-3; decision 44).

Numpy only: the store, the card rules, the reference rule, the resolver, the attach rule and the views, on hand-made
keys and on a `LatentMemory` built here. The hooks in `system.Mind` are `test_mind_docs_hooks.py`'s.

What each test would catch:

* a card rule read wrong: the kind's shares, a story's chapters and dialogue, the title's order ("Title:", a heading,
  a def, a short first line, the cut head), a gist that repeats the title or runs past its cap;
* the store losing a part's words or keys through a save, a load, a backfill or a deletion; a deletion that misses a
  copy (a unit shared by two documents, or in a document's second part) or reaches an unrelated unit; a store from
  another backbone opened;
* the resolver ignoring the window, widening twice or not at all, matching kind hard, ranking by the card alone or the
  units alone, or breaking a tie toward the older;
* the reference rule firing on a hand-over not said to the assistant, on "remember" said of oneself, on a date with no
  "from", or missing a registered cue;
* the attach rule linking a closing remark, linking with no focus or no anchor, a tie not going to nothing, a cut not
  read;
* the notes view showing a superseded note, a retired one, or the newest not last;
* (the read-only audit, 2026-10-06) a reference resolved to a card under the recall floor; a capital that belongs to
  the sentence read as a name -- opening quoted speech, after a colon, a table's header cell, a code literal, a common
  word ("Good morning" making "Good news, ..." a note) -- or a common word kept as a title word; a possessive name
  ("Mara's") not anchoring.

Run 2026-10-06 in sandbox copies against the mutants of this file's kinds -- the key slice off by one,
``forget_unit`` stopping at a document's first part, the key_id check dropped, the resolver ignoring the window, the
hand-over "you" check dropped, the date cue without "from", a closing remark attaching, the rule attaching with no
focus, a tie not going to nothing, live notes sorted newest first; and the audit's: no floor, the opening-quote and
colon rules dropped, header cells, common capitals and common title words read again, the anchor read with
apostrophes dropped -- all caught (57 of 57 with the other A52 test files' mutants).
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import jepa.mind.docs as D  # noqa: E402
from jepa.mind.memory import EncoderMismatch, LatentMemory  # noqa: E402
from jepa.mind.system import PASTE_DOC_MARK, PASTE_GAP, PASTE_NOTE_TEXT, paste_document, paste_units  # noqa: E402
from jepa.mind.types import Encoded  # noqa: E402

UTC = timezone.utc
NOW = datetime(2025, 3, 11, 8, 15, tzinfo=UTC)
D_KEY = 8


def unit(v) -> np.ndarray:
    v = np.asarray(v, np.float32)
    return v / np.linalg.norm(v)


def axis(i: int, d: int = D_KEY) -> np.ndarray:
    return np.eye(d, dtype=np.float32)[i]


def doc_of(text: str, *, paste: int = 1, when: datetime | None = NOW, keys=None, d_key: int = D_KEY) -> D.Doc:
    units = paste_units(text)
    keys = np.stack([axis(i % d_key, d_key) for i in range(len(units))]) if keys is None else keys
    return D.new_doc(paste=paste, text=text, units=units, entry_ids=list(range(paste, paste + len(units))), keys=keys,
                     when=when, count=lambda t: len(str(t).split()), d_key=d_key)


STORY = ("Chapter One\nThe lighthouse keeper woke before dawn.\n\"Mara,\" he called, \"the lamp is out.\"\n"
         "She climbed the stairs with the oil can.\n\"It will hold till morning,\" said Mara.")
CODE = ("import os\n\ndef parse_when(text, now):\n    found = PATTERN.search(text)\n    if not found:\n"
        "        return None\n    return Window(found)\n")
TABLE = "Team | Played | Points\nKestrel Rovers | 14 | 33\nKestrel Athletic | 13 | 29\nKestrel United | 12 | 20"
LIST = "- tents and stoves\n- maps and a compass\n- hats and gloves\n- the first aid kit"
NOTES = ("Budget plan for the flat\nThe budget is thirty thousand pounds. Painting starts in May.\n"
         "The kitchen is done by Halvorsen Builders. The bathroom waits until autumn.")


# ----- small names -----------------------------------------------------------------------------------------------

def test_note_sources_and_the_sidecar_path():
    assert D.note_source(17) == "note:17" and D.note_of("note:17") == 17
    assert D.note_of("paste:17") is None and D.note_of("told") is None and D.note_of("note:x") is None
    assert D.docs_path("runs/chat.npz") == Path("runs/chat.docs.npz")
    assert D.docs_path("runs/chat") == Path("runs/chat.docs")


def test_dates_are_said_in_english_in_the_clocks_zone():
    east = timezone(timedelta(hours=2))
    assert D.when_text(NOW.timestamp(), UTC) == "Tuesday 11 March 2025, 08:15"
    assert D.when_text(NOW.timestamp(), east) == "Tuesday 11 March 2025, 10:15"
    assert D.when_text(None) == D.UNDATED
    assert D.today_line(NOW) == "(Today is Tuesday 11 March 2025, 08:15.)"


# ----- slice 1: the card ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text, kind", [(STORY, "story"), (CODE, "code"), (TABLE, "table"), (LIST, "list"),
                                        (NOTES, "text"), ("", "text"),
                                        ("CHAPTER IV\nIt rained all week.\nNobody came.", "story")])
def test_the_kind_rule(text, kind):
    assert D.doc_kind(text) == kind


@pytest.mark.parametrize("text, kind, title, source", [
    ("Title: The Glass Orchard\nIt was spring.", "text", "The Glass Orchard", "text"),
    ("# Release notes\nVersion two is out.", "text", "Release notes", "text"),
    ("Notes, May\n## Budget\nThirty thousand.", "text", "Budget", "text"),
    (CODE, "code", "def parse_when", "text"),
    ("# utils.py\nclass Window:\n    pass", "code", "class Window", "text"),
    ("Door codes for the flat\nThe front door code is 1111.", "text", "Door codes for the flat", "text"),
    ("The front door code is 1111 and the shed code is 7316 and the gate code is 2468 too.", "text",
     "The front door code is 1111 and the ...", "head"),
    ("Short line.\nMore.", "text", "Short line.", "head"),
    ("", "text", "", "head"),
])
def test_the_title_rule(text, kind, title, source):
    assert D.doc_title(text, kind) == (title, source)


def test_the_gist_is_the_first_two_sentences_without_the_title_and_capped():
    units = paste_units(NOTES)
    assert D.head_gist(units, "Budget plan for the flat") == "The budget is thirty thousand pounds. Painting starts in May."
    assert D.head_gist(["Title: X", "One.", "Two.", "Three."], "X") == "One. Two."
    long = ["word " * 50, "more " * 30]
    gist = D.head_gist(long, "")
    assert len(gist.split()) == D.GIST_MAX_WORDS + 1 and gist.endswith(" ...")


def test_a_card_is_built_by_rule_with_its_date_size_and_keys():
    doc = doc_of(NOTES, paste=40)
    assert (doc.doc_id, doc.pastes, doc.title, doc.title_from, doc.kind) == (40, [40], "Budget plan for the flat",
                                                                              "text", "text")
    assert doc.gist_from == "head" and doc.made_at == NOW.timestamp() and doc.made_iso == NOW.isoformat()
    assert doc.n_units == len(paste_units(NOTES)) == len(doc.unit_keys) and doc.n_words == len(NOTES.split())
    assert doc.n_tokens == len("\n".join(doc.units).split())
    assert doc.entry_ids == list(range(40, 40 + doc.n_units)) and not doc.card_key.any()
    assert np.allclose(np.linalg.norm(doc.unit_keys, axis=1), 1.0)
    assert D.card_text(doc.kind, doc.title, doc.gist) == ("A text the person pasted: Budget plan for the flat. The budget "
                                                          "is thirty thousand pounds. Painting starts in May.")
    assert D.card_text("article", "News.", "") == "An article the person pasted: News."
    line = D.card_line(doc, UTC)
    assert line == ('(The person pasted this text on Tuesday 11 March 2025, 08:15: "Budget plan for the flat", '
                    f'{doc.n_words} words. It opens: {doc.gist})')
    doc.made_at = None
    assert "before dates were kept" in D.card_line(doc)
    # Names are capitals inside a sentence: not a sentence's first word ("Painting"), not the calendar's ("May").
    assert {"halvorsen", "builders"} <= doc.names() and not {"painting", "may", "budget"} & doc.names()
    assert doc.title_words() == {"budget", "plan", "flat"}


def test_a_document_view_is_headed_after_its_mark_and_refused_otherwise():
    view, _ = paste_document(["a b", "c d"], [0], lambda t: len(t.split()))
    got = D.with_head(view, ["CARD", "TODAY"], ["NOTES"])
    assert got == "\n".join([PASTE_DOC_MARK, "CARD", "TODAY", "a b", "c d", "NOTES"])
    with pytest.raises(ValueError, match="not a document view"):
        D.with_head("(From a block) x", ["CARD"])


# ----- the store ---------------------------------------------------------------------------------------------------

def test_the_store_finds_by_id_paste_and_source_and_refuses_a_twin_or_a_wrong_width():
    store = D.DocStore(D_KEY, "bb|cls")
    a, b = store.add(doc_of(NOTES, paste=1)), store.add(doc_of(STORY, paste=30))
    assert len(store) == 2 and list(store) == [a, b] and store.get(30) is b and store.of_paste(1) is a
    assert store.of_source("paste:30") is b and store.of_source("note:1") is a and store.of_source("told") is None
    assert store.of_source("note:99") is None and store.get(99) is None
    with pytest.raises(ValueError, match="already holds"):
        store.add(doc_of(NOTES, paste=1))
    with pytest.raises(ValueError, match="dimensional"):
        store.add(doc_of(NOTES, paste=50, keys=np.eye(16, dtype=np.float32)[:6], d_key=16))
    assert store.delete(1) is a and store.delete(1) is None and len(store) == 1


def test_a_deletion_reaches_every_copy_and_nothing_else():
    store = D.DocStore(D_KEY)
    a = store.add(doc_of(NOTES, paste=1))
    b = store.add(doc_of("Line one.\nLine two.", paste=10))
    b.parts[0].entry_ids = [3, 11]            # entry 3 is a line of both (a later paste relabelled it)
    keys_a = a.unit_keys.copy()
    changed = store.forget_unit(3, lambda t: len(t.split()))
    assert changed == [a, b]
    assert 3 not in a.entry_ids and 3 not in b.entry_ids and b.units == ["Line two."]
    assert np.array_equal(a.unit_keys, np.delete(keys_a, 2, axis=0)) and a.n_units == len(a.units) == len(a.unit_keys)
    assert store.forget_unit(999) == []
    store.forget_unit(11)
    assert store.get(10) is None and len(store) == 1     # a document with no unit left is gone
    # A document of two parts (a later paste of it, slice 3b's shape): a unit of the second part is reached too, and
    # its key is the right row.
    a.parts.append(D.Part(60, None, None, ["Later part one.", "Later part two."], [61, 62]))
    a.unit_keys = np.concatenate([a.unit_keys, np.stack([axis(6), axis(7)])])
    assert store.forget_unit(62) == [a] and a.units[-1] == "Later part one." and np.array_equal(a.unit_keys[-1], axis(6))


def test_a_save_and_a_load_give_back_every_word_key_and_record(tmp_path):
    store = D.DocStore(D_KEY, "bb|cls")
    store.add(doc_of(NOTES, paste=1)).card_key = unit(np.arange(D_KEY) + 1.0)
    second = store.add(doc_of(STORY, paste=30, when=None))
    second.notes.append({"entry_id": 77, "at": NOW.timestamp(), "at_iso": NOW.isoformat()})
    path = tmp_path / "chat.docs.npz"
    store.save(path)
    assert path.is_file() and not (tmp_path / "chat.docs.npz.tmp").exists()
    back = D.DocStore.load(path, key_id="bb|cls")
    assert [d.record() for d in back] == [d.record() for d in store]
    for d0, d1 in zip(store, back):
        assert np.array_equal(d0.unit_keys, d1.unit_keys) and np.array_equal(d0.card_key, d1.card_key)
    assert D.DocStore.load(path).key_id == "bb|cls"
    with pytest.raises(EncoderMismatch):
        D.DocStore.load(path, key_id="other|cls")
    empty = D.DocStore(D_KEY, "bb|cls")
    empty.save(tmp_path / "empty.npz")
    assert len(D.DocStore.load(tmp_path / "empty.npz")) == 0
    head = json.loads(np.load(path)["header"].tobytes().decode("utf-8"))
    assert head["format"] == D.DOCS_FORMAT and len(head["docs"]) == 2


def memory_with(sources_texts, d_key: int = D_KEY) -> tuple[LatentMemory, list[int]]:
    mem = LatentMemory(d_key, encoder_id="bb|cls|x")
    ids = []
    for i, (source, text) in enumerate(sources_texts):
        z = np.random.default_rng(i).normal(size=(2, 3)).astype(np.float16)
        w = mem.observe(Encoded(axis(i % d_key, d_key), z), source=source, kept_text=text,
                        debug_text=text)
        ids.append(w.entry_id)
    return mem, ids


def test_a_backfill_cards_the_pasted_lines_still_held_with_no_date():
    mem, ids = memory_with([("paste:1", "Door codes"), ("paste:1", "The shed code is 7316."), ("told", None),
                            ("paste:4", "Second paste."), ("paste:9", None)])
    store = D.DocStore.backfill(mem, d_key=D_KEY, key_id="bb|cls", count=None)
    assert [d.doc_id for d in store] == [1, 4]          # paste 9 kept no words: nothing to card
    first = store.get(1)
    assert first.units == ["Door codes", "The shed code is 7316."] and first.entry_ids == ids[:2]
    assert first.backfilled and first.made_at is None and first.title == "Door codes" and first.n_tokens is None
    assert np.allclose(first.unit_keys, np.stack([axis(0), axis(1)]))


def test_live_notes_follow_their_entries_and_prune_the_log():
    mem, ids = memory_with([("note:1", "they changed the ending"), ("note:1", "the sequel is out"), ("note:2", "x"),
                            ("told", "unrelated")])
    mem.mark_wall(NOW.timestamp())        # the next tick: none is taken, so the notes predate it
    store = D.DocStore(D_KEY)
    doc = store.add(doc_of(NOTES, paste=1))
    for i in (*ids[:2], 999):
        doc.notes.append({"entry_id": i, "at": 1.0, "at_iso": "x"})
    rows = store.live_notes(doc, mem)
    assert [r["entry_id"] for r in rows] == ids[:2] and [r["text"] for r in rows] == ["they changed the ending",
                                                                                       "the sequel is out"]
    assert [n["entry_id"] for n in doc.notes] == ids[:2]   # 999 is not live: pruned
    assert rows[0]["at"] == 1.0                              # no mark before it: the logged date
    mem.forget(ids[0])
    mem.retire(ids[1])
    assert store.live_notes(doc, mem) == [] and doc.notes == []


def test_the_notes_view_keeps_the_newest_on_each_topic_and_puts_it_last():
    rows = [{"entry_id": 1, "t_last": 1, "key": axis(0), "text": "old ending", "at": NOW.timestamp()},
            {"entry_id": 2, "t_last": 2, "key": unit([1, 0.1, 0, 0, 0, 0, 0, 0]), "text": "new ending", "at": None},
            {"entry_id": 3, "t_last": 3, "key": axis(3), "text": "sequel", "at": None}]
    kept = D.collapse_notes(rows, 0.9)
    assert [r["entry_id"] for r in kept] == [2, 3]
    assert D.notes_lines(kept, UTC) == [D.NOTES_HEAD, f"- {D.UNDATED}: new ending", f"- {D.UNDATED}: sequel"]
    assert D.notes_lines([], UTC) == []


# ----- slice 2: references --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text, noun, kind, cue", [
    ("do you remember the book I pasted a week ago?", "book", "story", "recall:remember"),
    ("Remember the story?", "story", "story", "recall:remember"),
    ("can you recall that article", "article", "article", "recall:recall"),
    ("the spreadsheet I uploaded", "spreadsheet", "table", "handover:uploaded"),
    ("the one I sent you on Monday", "one", None, "handover:sent"),
    ("that thing I showed you", "thing", None, "handover:showed"),
    ("the document I shared with you", "document", None, "handover:shared"),
    ("the one from last week", "one", None, "date"),
    ("that article about the dam", "article", "article", "about"),
    ("the thing about the book I pasted", "book", "story", "handover:pasted"),
])
def test_a_reference_is_read_with_its_noun_kind_and_cue(text, noun, kind, cue):
    got = D.doc_reference(text, NOW)
    assert (got.noun, got.kind, got.cue) == (noun, kind, cue)


@pytest.mark.parametrize("text", [
    "I sent the email to my boss yesterday", "one of my friends sent me a link", "I remember the book my dad read me",
    "my sister's book club met yesterday", "I'm reading a book about whales", "nwm, cant talk rn sry",
    "what is the kestrel shed code?", "they changed the ending, Mara dies", "the recipe I sent you on Monday",
])
def test_no_reference_where_nothing_is_handed_to_the_assistant(text):
    assert D.doc_reference(text, NOW) is None


def test_a_references_date_phrase_is_its_window():
    got = D.doc_reference("do you remember the book I pasted a week ago?", NOW)
    assert (got.window.lo, got.window.hi) == (NOW - timedelta(days=10), NOW - timedelta(days=4))
    assert got.record()["window"]["phrase"] == "a week ago"
    assert D.doc_reference("remember the book?", NOW).window is None


@pytest.mark.parametrize("text, noun, kind, cue, order", [
    # amendment 3 (2026-10-06): a document named by its order or version, and plan, draft, version and itinerary as
    # kind nouns -- dev's RS and DL probes, which no cue read before
    ("in the first version of the plan, how long was the write freeze?", "version", None, "order:first", "first"),
    ("what was the rollback window in the original plan?", "plan", None, "order:original", "original"),
    ("in the revised plan, what instance size did they go for?", "plan", None, "order:revised", "revised"),
    ("in the newer plan, which side of the sink does the dishwasher go?", "plan", None, "order:newer", "newer"),
    ("and in the earlier one, how soon did they think the road would reopen?", "one", None, "order:earlier",
     "earlier"),
    ("going back to the very first article, how much did they think it would cost?", "article", "article",
     "order:first", "first"),
    ("where does the family live in the second book?", "book", "story", "order:second", "second"),
    ("and in that first draft, what time was everyone supposed to join?", "draft", None, "order:first", "first"),
    ("in the updated plan, where's the Saturday day trip?", "plan", None, "order:updated", "updated"),
    ("in the new plan, what colour are the doors?", "plan", None, "order:new", "new"),
    ("what's in the latest itinerary?", "itinerary", None, "order:latest", "latest"),
    ("what happens in the third Agnes book?", "book", "story", "order:third", "third"),
    ("what was the budget on the february draft again?", "draft", None, "order:february", "february"),
    # an order word is kept beside another cue
    ("the first article I sent you, what was it called?", "article", "article", "handover:sent", "first"),
    ("do you remember the plan I sent you?", "plan", None, "recall:remember", None),
])
def test_a_reference_by_order_or_version(text, noun, kind, cue, order):
    got = D.doc_reference(text, NOW)
    assert (got.noun, got.kind, got.cue, got.order) == (noun, kind, cue, order)
    assert got.record()["order"] == order


@pytest.mark.parametrize("text", [
    "I did my first parkrun yesterday", "the second chapter was slow", "I got the new one yesterday",
    "at last the plan worked", "that may one day help", "the plan is to go to Lisbon", "a second one, please",
    "the last thing I need is rain", "my first book club meeting is tonight",
])
def test_no_reference_by_order_where_nothing_pasted_is_named(text):
    assert D.doc_reference(text, NOW) is None


def test_a_month_named_version_reads_the_month_as_its_window():
    got = D.doc_reference("what was the budget on the february draft again?", NOW)
    assert got.window.phrase == "in february"
    assert (got.window.lo, got.window.hi) == (datetime(2025, 2, 1, tzinfo=UTC), datetime(2025, 3, 1, tzinfo=UTC))


@pytest.mark.parametrize("text, asks", [
    # amendment 1b (2026-10-07): only a turn that asks something is a focus reading. Dev's own turns:
    ("what was the budget on the february draft again?", True), ("and what year is it set in?", True),
    ("in the barque one, how many tons was the ship?", True), ("remind me, where are we having lunch on the Monday?",
                                                               True),
    ("ok bedtime, night!", False), ("anyway, bbq time, later", False), ("thanks, that's me sorted for now", False),
    ("ok, Red Lion next week then. thanks!", False),
    # requests to read the document, the line's own and the two it lacked
    ("summarise the article", True), ("check the date in the plan", True), ("show me the budget section", True),
    ("list the characters", True), ("find the bit about the ferry", True), ("tell me what happens at the end", True),
    ("read me the first paragraph", True), ("can you quote the line about the dog", True),
    ("what does the plan say about the floor", True),
    # statements and news ask nothing
    ("the ending was sad", False), ("ugh the ferry to the island got cancelled again today", False),
])
def test_a_turn_asks_something(text, asks):
    assert D.asks_something(text) is asks


@pytest.mark.parametrize("text, closing", [("nwm, cant talk rn sry", True), ("ok gtg", True), ("brb", True),
                                           ("bye for now", True), ("I can't talk now", True), ("ttyl!", True),
                                           ("Nvm.", True), ("goodbye", False), ("we talked about bytes", False),
                                           ("they changed the ending", False)])
def test_closing_remarks(text, closing):
    assert D.closing_remark(text) is closing


def store_for_resolve() -> D.DocStore:
    store = D.DocStore(D_KEY)
    old = store.add(doc_of(STORY, paste=1, when=NOW - timedelta(days=7)))
    old.card_key = axis(0)
    new = store.add(doc_of(NOTES, paste=50, when=NOW - timedelta(days=1)))
    new.card_key = axis(5)
    return store


NO_FLOOR = -1.0     # the ranking alone, for the tests of what the floor is applied to


def test_the_resolver_filters_by_date_matches_kind_softly_and_ranks_by_the_key():
    store = store_for_resolve()
    ref = D.doc_reference("do you remember the book I pasted a week ago?", NOW)
    got = store.resolve(ref, axis(5), NOW, floor=NO_FLOOR)   # the key points at the newer one, the window at the older
    assert got["doc"] == 1 and got["candidates"] == 1 and not got["widened"] and not got["named_none"]
    ref = D.doc_reference("do you remember the book I pasted?", NOW)
    got = store.resolve(ref, axis(5), NOW, floor=NO_FLOOR)   # no window: kind "story" matches only the older one
    assert got["doc"] == 1 and got["kind_matched"] is True
    ref = D.doc_reference("do you remember the email I pasted?", NOW)
    got = store.resolve(ref, axis(5), NOW, floor=NO_FLOOR)   # no email: the kind is soft, and the key decides
    assert got["doc"] == 50 and got["kind_matched"] is False
    assert got["scores"][0] == [50, 1.0]


def test_the_window_widens_once_and_a_reference_to_nothing_is_named_none():
    store = store_for_resolve()
    ref = D.doc_reference("the one I pasted 3 days ago", NOW)      # 2.1 to 3.9 days back: nothing; widened: 7 too
    got = store.resolve(ref, axis(0), NOW, floor=NO_FLOOR)
    assert got["widened"] is True and got["window"]["widened"] is True and got["doc"] in (1, 50)
    ref = D.doc_reference("the one I pasted in September", NOW)
    got = store.resolve(ref, axis(0), NOW, floor=NO_FLOOR)
    assert got["doc"] is None and got["named_none"] is True and got["widened"] is True and got["scores"] == []
    assert store.listing(UTC).startswith('"Chapter One" (a story, ')


def test_the_score_is_the_better_of_the_card_and_the_best_unit_and_ties_go_to_the_newer():
    store = D.DocStore(D_KEY)
    a = store.add(doc_of("One line.", paste=1, when=NOW - timedelta(days=2), keys=axis(1)[None]))
    a.card_key = axis(2)
    b = store.add(doc_of("Two line.", paste=9, when=NOW - timedelta(days=1), keys=axis(3)[None]))
    b.card_key = axis(4)
    ref = D.Ref("one", None, "handover:pasted", None)
    assert store.resolve(ref, axis(1), NOW, floor=NO_FLOOR)["doc"] == 1           # a's unit
    assert store.resolve(ref, axis(2), NOW, floor=NO_FLOOR)["doc"] == 1           # a's card
    assert store.resolve(ref, axis(4), NOW, floor=NO_FLOOR)["doc"] == 9
    assert store.resolve(ref, axis(6), NOW, floor=NO_FLOOR)["doc"] == 9           # a tie at 0: the newer


def test_a_best_card_under_the_floor_is_no_match():
    """Audit fix 4 (2026-10-06): a reference resolves only to a card scoring at the recall floor or above. Under it, the
    reference names nothing that was pasted (PH's mechanism): no document, the scores kept for the record."""
    store = store_for_resolve()
    ref = D.doc_reference("do you remember the recipe text I pasted?", NOW)
    q = unit([0.3, 0, 0, 0, 0, 0, 0, 1.0])              # cosine 0.29 to the best card and unit: under 0.5
    got = store.resolve(ref, q, NOW, floor=0.5)
    assert got["doc"] is None and got["named_none"] is True and got["below_floor"] is True and got["floor"] == 0.5
    assert got["scores"][0][1] == pytest.approx(0.287, abs=1e-3) and got["candidates"] == 2
    over = store.resolve(ref, axis(5), NOW, floor=0.5)
    assert over["doc"] == 50 and over["below_floor"] is False and not over["named_none"]
    with pytest.raises(TypeError):
        store.resolve(ref, axis(5), NOW)                 # the floor is the caller's to name, never a default


def store_for_order() -> D.DocStore:
    """Three pastes, oldest first: a story (id 1), notes (50), a story (90); each card keyed on its own axis."""
    store = D.DocStore(D_KEY)
    for paste, text, days, ax in ((1, STORY, 20, 0), (50, NOTES, 9, 5), (90, STORY, 1, 6)):
        store.add(doc_of(text, paste=paste, when=NOW - timedelta(days=days))).card_key = axis(ax)
    return store


def test_a_reference_by_order_takes_the_place_in_paste_order_within_the_kind():
    """Amendment 3: the order word decides, not the key (which points elsewhere here); "first" and "second" count
    within the kind when any card is of it; a place past the last names none; the floor still reads the best score."""
    store = store_for_order()

    def doc(text, q=axis(5)):
        return store.resolve(D.doc_reference(text, NOW), q, NOW, floor=NO_FLOOR)

    assert doc("in the first one, what year was it?")["doc"] == 1
    assert doc("in the revised plan, how much?")["doc"] == 90 and doc("and in the earlier one?")["doc"] == 1
    got = doc("where does the family live in the second book?")     # the second story is the third paste
    assert got["doc"] == 90 and got["kind_matched"] is True and got["order"] == {"word": "second", "index": 1, "of": 2,
                                                                                  "past": False}
    assert doc("in the second version, how much?")["doc"] == 50          # no kind: the second paste
    past = doc("what happens in the third book?")                        # two stories: there is no third
    assert past["doc"] is None and past["named_none"] is True and past["order"]["past"] is True
    under = store.resolve(D.doc_reference("in the first one?", NOW), axis(7), NOW, floor=0.5)   # no card, no unit
    assert under["doc"] is None and under["below_floor"] is True       # nothing pasted matches: none, whatever order
    plain = store.resolve(D.doc_reference("do you remember the book I pasted?", NOW), axis(6), NOW, floor=NO_FLOOR)
    assert plain["doc"] == 90 and plain["order"] is None                 # no order word: the key decides, as before


def test_a_month_named_version_takes_the_card_pasted_nearest_the_month():
    """"the february draft": February holds no paste, so the window widens to both drafts, and the one pasted nearest
    February is taken (1 March), though the key points at the later one (10 March)."""
    now = datetime(2025, 3, 19, 21, 0, tzinfo=UTC)
    store = D.DocStore(D_KEY)
    store.add(doc_of(NOTES, paste=1, when=datetime(2025, 3, 1, 20, 10, tzinfo=UTC))).card_key = axis(0)
    store.add(doc_of(NOTES, paste=9, when=datetime(2025, 3, 10, 19, 45, tzinfo=UTC))).card_key = axis(1)
    ref = D.doc_reference("what was the budget on the february draft again?", now)
    got = store.resolve(ref, axis(1), now, floor=NO_FLOOR)
    assert got["widened"] is True and got["doc"] == 1 and got["order"]["nearest"] == 1
    assert got["order"]["gap_days"] == pytest.approx(20 / 24 + 10 / 1440, abs=1e-3)
    later = D.doc_reference("what was the budget on the march draft again?", now)   # both in March: the key decides
    assert store.resolve(later, axis(1), now, floor=NO_FLOOR)["doc"] == 9


# ----- slice 3: attaching ------------------------------------------------------------------------------------------

def test_the_notes_setting():
    assert D.doc_notes_setting(None) is None and D.doc_notes_setting("rule") == ("rule", None)
    assert D.doc_notes_setting("sim:0.62") == ("sim", 0.62) and D.doc_notes_setting("margin:-1.5") == ("margin", -1.5)
    for bad in ("sim", "margin", "rule:1", "sim:x", "sim:nan", "both", ""):
        with pytest.raises(ValueError):
            D.doc_notes_setting(bad)


def test_ordinary_capitals_are_not_names_or_title_words():
    """Audit fix 2 (2026-10-06): a capital that belongs to the sentence, not to a person or a place, is no name -- a word
    opening quoted speech or following a colon, a table's header cell, a code literal, a common capitalised word -- and
    a common word is no title word. A name inside a sentence, or after a closing quote, still is."""
    prose = doc_of('The keeper woke early.\nShe said, "Good morning." Then she left with Mara.\n'
                   '"Hello," Odile answered.\nHe waved and said Thanks to Varnholm.\nNote: Tomorrow brings rain.\n'
                   'He shouted, "Fire in the hall!" and ran to Brask.\nWarning: Flooding is expected near the docks.')
    names = prose.names()
    assert {"mara", "odile", "varnholm", "brask"} <= names
    assert not {"good", "hello", "thanks", "tomorrow", "brings", "note"} & names
    assert not {"fire", "flooding"} & names          # opening quoted speech, after a colon: the sentence's capitals
    table = doc_of(TABLE)
    assert {"rovers", "athletic", "united"} <= table.names() and not {"team", "played", "points"} & table.names()
    code = doc_of("def check(x):\n    if x is None:\n        return True\n    return False\nWindow = Pane")
    assert not {"none", "true", "false"} & code.names() and "pane" in code.names()
    greeting = doc_of("Good morning everyone\nThe Varnholm ferry leaves at nine.")
    assert greeting.title == "Good morning everyone" and greeting.title_words() == {"everyone"}


def test_good_morning_in_the_text_does_not_anchor_good_news_and_a_possessive_name_does():
    focus = doc_of('Chapter One\nShe said, "Good morning." Then Mara left for Varnholm.')
    rule = dict(variant="rule", tau=None, candidates=[], life=True)
    assert D.attach("Good news, my sister had her baby.", focus=focus, **rule)[:2] == (None, "life")
    assert D.attach("Mara's brother gets the house", focus=focus, **rule)[:2] == (focus, "anchor:mara")
    sim = dict(variant="sim", tau=0.6, focus=None, life=True)
    assert D.attach("Good news, my sister had her baby.", candidates=[(focus, 0.9)], **sim)[:2] == (None, "life")


def test_the_rule_attaches_an_anchored_piece_to_the_focus_and_nothing_else():
    focus = doc_of(STORY + "\nThe keeper's daughter Odile left for Varnholm.")
    rule = dict(variant="rule", tau=None, candidates=[], life=False)
    assert D.attach("yeah, they just dropped a new chapter and the protagonist dies", focus=focus, **rule)[:2] == \
        (focus, "anchor:dropped")
    assert D.attach("and Odile gets the house", focus=focus, **rule)[:2] == (focus, "anchor:odile")
    assert D.attach("the sequel came out", focus=focus, **rule)[1] == "anchor:sequel"
    assert D.attach("the lighthouse is lovely", focus=focus, **rule)[:2] == (None, "no anchor")   # not a name
    assert D.attach("the first one was better", focus=focus, **rule)[:2] == (focus, "anchor:one")  # a title word
    assert D.attach("nwm, cant talk rn sry, new chapter later", focus=focus, **rule)[:2] == (None, "closing")
    assert D.attach("they dropped a new chapter", focus=None, **rule)[:2] == (None, "no focus")
    assert D.attach("my dentist moved to Thursday", focus=focus, variant="rule", tau=None, candidates=[],
                    life=True)[:2] == (None, "life")
    assert D.update_anchor("the release came out") == "release" and D.doc_anchor("no names here", focus) is None


def test_with_no_focus_the_rule_attaches_to_the_one_document_the_piece_names():
    """Amendment 5: nothing in focus (20 of dev's 42 missed notes opened a session), the rule attaches to the one
    document of the store whose name or title word the piece holds; two named, or none, attach nothing, and an update
    word names no document by itself."""
    a = doc_of(STORY + "\nThe keeper's daughter Odile left for Varnholm.", paste=1)
    b = doc_of(NOTES, paste=9)
    rule = dict(variant="rule", tau=None, focus=None, candidates=[], life=False, store=[a, b])
    assert D.attach("Odile gets the lighthouse in the new ending", **rule)[:2] == (a, "named:odile")
    assert D.attach("Halvorsen Builders pulled out of the kitchen", **rule)[:2] == (b, "named:halvorsen")
    assert D.attach("Odile hired Halvorsen Builders", **rule)[:2] == (None, "two named")
    assert D.attach("they dropped a new chapter", **rule)[:2] == (None, "no focus")       # an update word alone
    assert D.attach("Odile gets the lighthouse", variant="rule", tau=None, focus=None, candidates=[],
                    life=False)[:2] == (None, "no focus")                                   # no store given: as before
    assert D.attach("nwm, Odile, gtg", **rule)[:2] == (None, "closing")


def test_the_choice_question_shows_every_candidates_card_line_and_none():
    """Amendment 5: the margin variant asks one question, the candidates' card lines numbered in paste order with 0 for
    none, and reads each candidate's margin on its number; the best at or above the cut attaches, a tie to nothing.
    Same-title twins differ by their card lines (date, gist), which the title-only question could not show."""
    older = doc_of(NOTES, paste=1, when=NOW - timedelta(days=9))
    newer = doc_of(NOTES.replace("thirty", "forty"), paste=9, when=NOW - timedelta(days=1))
    assert older.title == newer.title
    asked = []

    def choose(text, labels):
        asked.append((text, labels))
        return [-2.0, 3.0]

    got = D.attach("the budget went up again", variant="margin", tau=0.0, focus=None, life=False,
                   candidates=[(newer, 0.9), (older, 0.8)], choose=choose, tz=UTC)
    assert got == (newer, "margin", 3.0)
    ((text, labels),) = asked
    assert labels == ["1", "2"]
    one, two = D.card_line(older, UTC)[1:-1], D.card_line(newer, UTC)[1:-1]
    assert f"\n1. {one}\n2. {two}\n" in text and one != two
    assert text.endswith("Reply with its number only, or 0 if it is about none of them.")
    assert "the budget went up again" in text
    assert D.attach("x", variant="margin", tau=5.0, focus=None, life=False, candidates=[(newer, 0.9), (older, 0.8)],
                    choose=choose)[:2] == (None, "below")
    assert D.attach("x", variant="margin", tau=0.0, focus=None, life=False, candidates=[(newer, 0.9), (older, 0.8)],
                    choose=lambda t, l: [1.0, 1.0])[:2] == (None, "tie")
    with pytest.raises(ValueError, match="margins"):
        D.attach("x", variant="margin", tau=0.0, focus=None, life=False, candidates=[(newer, 0.9)],
                 choose=lambda t, l: [1.0, 2.0])
    # past nine candidates: the focus and the best by cosine are shown, in paste order
    many = [(doc_of(NOTES, paste=p), 0.1 * k) for k, p in enumerate(range(10, 21))]
    focus = many[0][0]
    shown = D.attach_shown(many, focus)
    ids = [d.doc_id for d in shown]
    assert len(shown) == D.ATTACH_CHOICES and shown[0] is focus and ids == sorted(ids) and 11 not in ids
    with pytest.raises(ValueError):
        D.attach_question("x", [d for d, _ in many])


def test_sim_and_margin_take_the_best_candidate_at_their_cut_and_ties_go_to_nothing():
    a, b = doc_of(NOTES, paste=1), doc_of(STORY, paste=9)
    sim = dict(variant="sim", tau=0.6, focus=None, life=False)
    assert D.attach("budget is forty thousand now", candidates=[(a, 0.7), (b, 0.5)], **sim) == (a, "sim", 0.7)
    assert D.attach("budget is forty thousand now", candidates=[(a, 0.55)], **sim) == (None, "below", 0.55)
    assert D.attach("budget is forty thousand now", candidates=[(a, 0.7), (b, 0.7)], **sim) == (None, "tie", 0.7)
    assert D.attach("anything", candidates=[], **sim)[:2] == (None, "no candidate")
    assert D.attach("I moved house", candidates=[(a, 0.9)], variant="sim", tau=0.6, focus=None, life=True)[:2] == \
        (None, "life")
    asked = []

    def choose(text, labels):
        asked.append(labels)
        return [2.0, -1.0]                    # numbered in paste order: a (1), then b (9)

    got = D.attach("budget's forty thousand now", candidates=[(a, 0.1), (b, 0.9)], variant="margin", tau=0.0,
                   focus=None, life=False, choose=choose)
    assert got == (a, "margin", 2.0) and asked == [["1", "2"]]
    with pytest.raises(ValueError):
        D.attach("x", candidates=[(a, 1.0)], variant="sim", tau=None, focus=None, life=False)
    with pytest.raises(ValueError, match="choose"):
        D.attach("x", candidates=[(a, 1.0)], variant="margin", tau=0.0, focus=None, life=False)


# ----- what the model is shown ------------------------------------------------------------------------------------------

def test_the_reading_task_is_the_card_the_lines_the_notes_the_told_the_message_and_the_sentences():
    got = D.doc_ask_text(["CARD", "TODAY"], f"a\n{PASTE_GAP}\nb", ["NOTES", "- n1"], ["told one", "told two"], " Q? ")
    assert got == ("CARD\nTODAY\n\na\n...\nb\n\nNOTES\n- n1\n\nThings the person told you:\n- told one\n- told two\n\n"
                   f"Q?\n\n{PASTE_NOTE_TEXT}\n\n{D.NOTES_TEXT}")
    plain = D.doc_ask_text(["CARD", "TODAY"], "a", [], [], "Q?")
    assert plain == f"CARD\nTODAY\n\na\n\nQ?\n\n{PASTE_NOTE_TEXT}" and D.NOTES_TEXT not in plain
    # amendment 4: a focus reading's other documents, each its own block after the notes and before the told memories
    more = D.doc_ask_text(["CARD"], "a", ["NOTES"], ["told"], "Q?", others=["OTHER ONE", "OTHER TWO"])
    assert more == f"CARD\n\na\n\nNOTES\n\nOTHER ONE\n\nOTHER TWO\n\nThings the person told you:\n- told\n\nQ?\n\n" \
                   f"{PASTE_NOTE_TEXT}\n\n{D.NOTES_TEXT}"
    assert D.NOTES_TEXT == ("Answer from the text and the later notes above; where a note changes what the text says, "
                            "give both with their dates.")


def test_the_acknowledgement_names_the_documents():
    assert D.note_ack(["The Glass Orchard"]) == 'Noted, about "The Glass Orchard".'
    assert D.note_ack(["A", "B", "A"]) == 'Noted, about "A" and "B".'


def test_the_model_gists_prompt_and_reply():
    doc = doc_of(NOTES)
    prompt, need = D.gist_prompt(doc, lambda t: len(t.split()))
    assert not need and "all of" in prompt and doc.units[0] in prompt and "Reply with those sentences only" in prompt
    doc.title_from = "head"
    long = doc_of("\n".join(f"Line {i} of a long text goes on." for i in range(600)))
    long.title_from = "head"
    prompt, need = D.gist_prompt(long, lambda t: len(t.split()))
    assert need and "the beginning and the end of" in prompt and "\n...\n" in prompt and "Line 599" in prompt
    assert D.read_gist("It is a plan.\n", False) == (None, "It is a plan.")
    assert D.read_gist('Title: "Flat budget"\nGist: A plan for the flat.', True) == ("Flat budget", "A plan for the flat.")
    assert D.read_gist("no lines", True) == (None, None) and D.read_gist(None, False) == (None, None)
