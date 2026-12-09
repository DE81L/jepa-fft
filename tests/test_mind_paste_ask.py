"""Row A50b's setting: a question about a paste asked as a reading task (``Mind(paste_ask=...)``;
`docs/plan/endgame.md`, "A50b, pre-registered 2026-10-05 before any code", decision 41).

Numpy only, on `test_mind_paste`'s stubs: a topic encoder (a question finds the entries of its topic), a reader whose
reconstruction is marked ``[reconstructed]``, and a bridge over a function that records every prompt.

What each test would catch, and the mutant of `system.py` it was run against:

* the setting reaching a call that shows no document, with or without a paste in memory -- a prompt, a route, a
  store or an answer record otherwise (mutant: every call that shows anything read as a task, `test_..._can_fail`);
* the reading turn not the view's lines and the message, the mark kept, the gap marks lost, the note missing or
  reworded, a system message left in, the history dropped (mutants: ``partition`` taking the mark as a line; the
  note appended at "bare"; ``no_system_when_empty`` not passed; ``[history or ()]`` replaced by ``[()]``);
* a told memory, a pasted line's words or the self slot left in the call, or not recorded as left out (mutants:
  ``documents`` taken as every ``said``; ``left_out`` not written);
* a setting accepted where it would do nothing or beside what needs a system message (mutants: each refusal
  removed in turn), and a toolbox offered to the reading call (the ``box`` check removed);
* the setting never read at all (mutant: `_paste_reading` not called).

Run 2026-10-05 against those mutants in a sandbox copy: all caught.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_mind_paste import DOOR, RECON, SCRIPT, make, store_digest, words  # noqa: E402

import jepa.mind.system as S  # noqa: E402
from jepa.mind.system import (CHAT, PASTE_ASK_BARE, PASTE_ASK_NOTE, PASTE_ASKS, PASTE_DOC_MARK, PASTE_GAP,  # noqa: E402
                              PASTE_NOTE_TEXT, SELF_CHAT_MARK, SHOWN_DOCUMENT, SHOWN_IN_DOCUMENT, SHOWN_RECONSTRUCTED,
                              SHOWN_SELF, paste_ask_setting, paste_ask_text, paste_document)

QUESTION = "What is the kestrel shed code?"
SELF_V5 = {"self_memory": True, "self_verbatim": True, "self_chat": "verbatim"}


# ----- the setting -----------------------------------------------------------------------------------------------

def test_the_note_is_the_registered_sentence_and_the_values_are_two():
    assert PASTE_NOTE_TEXT == "Answer from the text above; if it does not say, say so."
    assert PASTE_ASKS == ("bare", "note") == (PASTE_ASK_BARE, PASTE_ASK_NOTE)


def test_off_by_default_on_only_at_document_and_refused_beside_what_needs_a_system_message():
    mind = make("document")
    assert mind.paste_ask is None and "paste_ask" not in mind.stats()
    for value in PASTE_ASKS:
        on = make("document", paste_ask=value)
        assert on.paste_ask == value and on.stats()["paste_ask"] == value
        assert paste_ask_setting(value, "document") == value
    assert paste_ask_setting(None, None) is None and paste_ask_setting(None, "verbatim") is None
    for mode in (None, "verbatim", "latent"):
        with pytest.raises(ValueError, match="only paste_mode='document' shows"):
            make(mode, paste_ask="bare")
    for bad in ("Bare", "on", "", True, 1, ("bare",)):
        with pytest.raises(ValueError, match="paste_ask is None or one of"):
            make("document", paste_ask=bad)
    with pytest.raises(ValueError, match="paste_ask and clarify"):
        make("document", paste_ask="note", clarify=True)
    with pytest.raises(ValueError, match="with tools attached"):
        make("document", paste_ask="note", tools=object())
    # Set on a loaded Mind (as a harness does), it is held to the same rule at the call.
    loose = make("verbatim")
    loose.tell_paste(DOOR)
    loose.paste_ask = "bare"
    with pytest.raises(ValueError, match="only paste_mode='document' shows"):
        loose.turn_detail(QUESTION, assistant=True)
    # And with no paste mode at all, where no paste view is made: refused, not a setting that silently does nothing.
    bare = make(None)
    bare.paste_ask = "note"
    with pytest.raises(ValueError, match="only paste_mode='document' shows"):
        bare.turn_detail("can you write a short note about my sister", assistant=True)


def test_the_reading_turn_is_the_views_lines_without_their_mark():
    one = "\n".join([PASTE_DOC_MARK, "a b", PASTE_GAP, "c d"])
    two = "\n".join([PASTE_DOC_MARK, "e f"])
    assert paste_ask_text([one], "Q?", "bare") == "a b\n...\nc d\n\nQ?"
    assert paste_ask_text([one, two], "Q?", "note") == ("a b\n...\nc d\n\ne f\n\nQ?\n\n"
                                                         "Answer from the text above; if it does not say, say so.")
    with pytest.raises(ValueError, match="not a document view"):
        paste_ask_text(["(From a block the person pasted, word for word:) x"], "Q?", "bare")
    with pytest.raises(ValueError, match="needs a document view"):
        paste_ask_text([], "Q?", "bare")
    with pytest.raises(ValueError, match="paste_ask is one of"):
        paste_ask_text([one], "Q?", "loud")


# ----- the reading task --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("ask", PASTE_ASKS)
def test_a_question_that_shows_a_document_is_asked_with_no_system_message_and_the_lines_first(ask):
    mind = make("document", paste_ask=ask)
    got = mind.tell_paste(DOOR)
    _, answers, routes = mind.turn_detail(QUESTION, assistant=True)
    want = ("Door codes for the flat\nThe front door code is 1111.\nThe kestrel shed code is 7316.\n"
            "The back gate code is 2468.\nThe kestrel garage code is 9090.\n\nWhat is the kestrel shed code?")
    if ask == PASTE_ASK_NOTE:
        want += "\n\nAnswer from the text above; if it does not say, say so."
    assert routes == [CHAT] and mind.prompts[-1] == [{"role": "user", "content": want}]
    view = answers[0].paste
    assert view["asked"] == ask and view["left_out"] == []
    # What the model was shown is the document, and the bridge was handed no entries to label the reply against.
    assert answers[0].reconstructed == ["\n".join([PASTE_DOC_MARK, *got.sentences])]
    assert answers[0].from_memory is None and mind.bridge.n_no_system == 1


def test_the_history_rides_in_front_of_the_reading_turn():
    mind = make("document", paste_ask="bare")
    mind.tell_paste(DOOR)
    history = [("hello there", "Hi."), ("what can you do?", "Read things.")]
    mind.turn_detail(QUESTION, history=history, assistant=True)
    sent = mind.prompts[-1]
    assert [m["role"] for m in sent] == ["user", "assistant", "user", "assistant", "user"]
    assert [m["content"] for m in sent[:4]] == ["hello there", "Hi.", "what can you do?", "Read things."]
    assert sent[-1]["content"].endswith(f"\n\n{QUESTION}")


def test_a_document_over_its_budget_is_read_with_its_gap_marks():
    lines = [f"Entry {k} of the long list is the value V{k:04d} here." for k in range(300)]
    lines[150] = "The kestrel shed code is 7316."
    mind = make("document", paste_ask="bare")
    got = mind.tell_paste("\n".join(lines))
    _, answers, _ = mind.turn_detail(QUESTION, assistant=True)
    ids = [w.entry_id for w in got.writes]
    hits = sorted(ids.index(r.entry_id) for r in answers[0].recalled if r.entry_id in ids)
    view, _ = paste_document(got.sentences, hits, words)
    assert view.startswith(f"{PASTE_DOC_MARK}\n{PASTE_GAP}\n") and view.endswith(f"\n{PASTE_GAP}")
    assert mind.prompts[-1] == [{"role": "user", "content": view.split("\n", 1)[1] + f"\n\n{QUESTION}"}]
    # The budgeted view (row A50's) is a document too, and read the same way.
    mind.paste_budget = 200
    _, answers, _ = mind.turn_detail(QUESTION, assistant=True)
    assert answers[0].paste["asked"] == "bare" and answers[0].paste["documents"][0]["ranked"] > 0
    assert mind.prompts[-1][0]["content"] == answers[0].reconstructed[0].split("\n", 1)[1] + f"\n\n{QUESTION}"


def _kestrel_turns(mind):
    """A told line and a paste on one topic, then a question whose reply the self store keeps, then the question
    asked: its recall shows the paste's document, the told line and the self slot."""
    mind.tell("My kestrel box is in the loft.")
    mind.tell_paste(DOOR)
    mind.turn_detail(QUESTION, assistant=True)
    return mind.turn_detail("What is the kestrel garage code?", assistant=True)


def test_every_other_shown_entry_is_left_out_of_the_reading_task():
    off, on = make("document", **SELF_V5), make("document", paste_ask="bare", **SELF_V5)
    _, a_off, _ = _kestrel_turns(off)
    _, a_on, _ = _kestrel_turns(on)
    shown = a_off[0].paste["shown"]
    assert sorted(s["as"] for s in shown) == sorted([SHOWN_DOCUMENT, SHOWN_IN_DOCUMENT, SHOWN_RECONSTRUCTED, SHOWN_SELF])
    system = off.prompts[-1][0]["content"]
    assert RECON + "My kestrel box is in the loft." in system and SELF_CHAT_MARK in system
    # The same recall and the same view; only the call differs.
    assert a_on[0].paste["shown"] == shown
    (sent,) = on.prompts[-1]
    assert sent["role"] == "user" and "loft" not in sent["content"] and SELF_CHAT_MARK not in sent["content"]
    assert a_on[0].paste["left_out"] == [s["id"] for s in shown if s["as"] in (SHOWN_RECONSTRUCTED, SHOWN_SELF)]
    assert len(a_on[0].reconstructed) == 1 and a_on[0].reconstructed[0].startswith(PASTE_DOC_MARK)


def test_two_pastes_shown_together_are_read_one_after_the_other():
    mind = make("document", paste_ask="note")
    first = mind.tell_paste(DOOR)
    second = mind.tell_paste("Shed notes\nThe kestrel shed is painted green.")
    _, answers, _ = mind.turn_detail(QUESTION, assistant=True)
    docs = answers[0].reconstructed
    assert len(docs) == 2 and {d.split("\n", 1)[1] for d in docs} == {"\n".join(first.sentences),
                                                                         "\n".join(second.sentences)}
    assert mind.prompts[-1] == [{"role": "user", "content": paste_ask_text(docs, QUESTION, "note")}]


def test_a_toolbox_offered_to_the_reading_call_is_refused():
    mind = make("document", paste_ask="bare")
    mind.tell_paste(DOOR)
    with pytest.raises(ValueError, match="toolbox's schemas"):
        mind.converse(QUESTION, toolbox=object())
    mind.tools = object()
    assert mind.converse(QUESTION, offer_tools=False).paste["asked"] == "bare"


# ----- every other call, byte for byte --------------------------------------------------------------------------

def replay(mind, tmp_path: Path, name: str, script=SCRIPT) -> dict:
    """``script`` as chat.py runs it (a model-answered turn enters the window), and everything a turn leaves: the
    replies, routes, each answer's route, text, what it was shown, its label and its paste record, the prompts, the
    store, the encoder's batches, what the reader was asked and made, and the bridge's bare calls."""
    history: list = []
    out = []
    for line in script:
        reply, answers, routes = mind.turn_detail(line, history=history[-6:], assistant=True)
        if any(r != "tell" for r in routes):
            history.append((line, reply))
        out.append((reply, routes, [(a.route, a.text, a.reconstructed, a.bridge_collapsed, a.from_memory, a.paste)
                                    for a in answers]))
    mind.save_memory(tmp_path / f"{name}.npz")
    return {"turns": out, "prompts": list(mind.prompts), "encodes": mind.encoder.calls,
            "store": store_digest(tmp_path / f"{name}.npz"),
            "reader": (list(mind.reader.answered), mind.reader.reconstructed), "bare": mind.bridge.n_no_system}


@pytest.mark.parametrize("kw", [
    {},
    {"whole_turn": "v1.2"},
    {"whole_turn": "v1.2", "no_system_on_tasks": "impersonal"},                       # A38 step 9's bare tasks
    {"answer_tells": "v2"},                                                           # A43 v2's continuation
    SELF_V5,                                                                          # A33 v5's self slot
])
@pytest.mark.parametrize("ask", PASTE_ASKS)
def test_with_no_paste_every_call_is_the_call_it_was(tmp_path, kw, ask):
    off = replay(make("document", **kw), tmp_path, "off")
    on = replay(make("document", paste_ask=ask, **kw), tmp_path, "on")
    assert on == off
    assert off["prompts"] and any(m["role"] == "system" for p in off["prompts"] for m in p)


def test_the_comparison_can_fail(tmp_path, monkeypatch):
    """The mutant: every call that shows anything read as a task, a document or not. Then a memory with no paste
    changes what the model is shown, and the comparison above sees it."""
    def leaky(self, text, said, view, box):
        if getattr(self, "paste_ask", None) is None or not said:
            return None
        return paste_ask_text([f"{PASTE_DOC_MARK}\n" + "\n".join(said)], text, self.paste_ask), said

    monkeypatch.setattr(S.Mind, "_paste_reading", leaky)
    off = replay(make("document"), tmp_path, "off")
    on = replay(make("document", paste_ask="bare"), tmp_path, "on")
    assert on["prompts"] != off["prompts"] and on["bare"] > off["bare"]


def test_beside_a_paste_only_a_call_that_shows_its_document_changes():
    script = ["My sister lives in Oslo.", "can you write a short note about my sister", QUESTION, "hello there",
              "Where does my sister live?", "What is the kestrel garage code?"]
    off, on = make("document"), make("document", paste_ask="bare")
    for mind in (off, on):
        mind.tell_paste(DOOR)
    changed, kept = 0, 0
    for line in script:
        n_off, n_on = len(off.prompts), len(on.prompts)
        r_off, a_off, routes_off = off.turn_detail(line, assistant=True)
        r_on, a_on, routes_on = on.turn_detail(line, assistant=True)
        assert routes_on == routes_off and r_on == r_off
        shows = any(s["as"] == SHOWN_DOCUMENT for a in a_off if a.paste for s in a.paste["shown"])
        if shows:
            changed += 1
            assert len(on.prompts[-1]) == 1 and on.prompts[-1][0]["role"] == "user"
            assert off.prompts[-1][0]["role"] == "system"
        else:
            kept += len(off.prompts) > n_off
            assert on.prompts[n_on:] == off.prompts[n_off:]
            assert all("asked" not in (a.paste or {}) for a in a_on)
    assert changed == 2 and kept >= 2
