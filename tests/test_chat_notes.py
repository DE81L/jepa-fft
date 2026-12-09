"""P5 (decision 64's next step): a chat call shown the exchange store's words in place of the latent memory's
reconstructions of what was told (`Mind._simple_notes`, ``chat_notes="simple"``), and only those. numpy only: the
paste tests' stub encoder, reader and bridge (`tests/test_mind_paste.py`), and a stub key for the store.

Run 2026-10-26 against these mutants in a sandbox copy, each caught: the notes shown beside the reconstructions
instead of in their place; the reconstruction of an entry told before the archive dropped too; the self slot
replaced; notes given to a call that showed no told reconstruction; the notes keeping the window's rows; the
setting ignored by `converse`."""
from __future__ import annotations

import importlib.util
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(Path(__file__).resolve().parent)]

from test_mind_paste import RECON, make, system_of  # noqa: E402

from jepa.mind import simple as M  # noqa: E402
from jepa.mind.system import (CHAT, CHAT_NOTES_SIMPLE, SELF_ID_BASE, SHOWN_DOCUMENT, SHOWN_IN_DOCUMENT,  # noqa: E402
                              SHOWN_RECONSTRUCTED, Mind)
from jepa.mind.types import Recall  # noqa: E402

AT = datetime(2026, 3, 4, 9, 0, tzinfo=timezone.utc)
NOTE = f"On {M.when(AT)}: My sister lives in Oslo."


def _keys(texts):
    return np.array([[1.0, 0.0] if "sister" in t.lower() else [0.0, 1.0] for t in texts])


def _told(mind, lines, *, notes=True):
    """``lines`` told to ``mind`` and kept in an exchange store as chat.py keeps them, with the simple route attached
    and asked in a later session, so nothing told is in the chat window."""
    store = M.ExchangeStore()
    for line in lines:
        mind.tell(line)
        store.add(line, "Noted.", at=AT)
    store.session = 1
    mind.simple = M.SimpleAnswerer(store, _keys, None)
    if notes:
        mind.chat_notes = CHAT_NOTES_SIMPLE
    return store


def test_a_chat_turn_is_shown_what_was_told_in_the_persons_own_words():
    for mode in (None, "document"):                      # the plain path and the shipped line's paste path
        mind = make(mode, keep_told_text=True)
        _told(mind, ["My sister lives in Oslo.", "The wifi password is Quokka."])
        _, _, routes = mind.turn_detail("Write a short poem about my sister.", assistant=True)
        shown = system_of(mind)
        assert routes == [CHAT] and NOTE in shown and RECON + "My sister lives in Oslo." not in shown, mode
    # Off, the default: the reconstruction, as before.
    mind = make("document", keep_told_text=True)
    _told(mind, ["My sister lives in Oslo."], notes=False)
    mind.turn_detail("Write a short poem about my sister.", assistant=True)
    assert RECON + "My sister lives in Oslo." in system_of(mind) and NOTE not in system_of(mind)


def _recall(i: int) -> Recall:
    return Recall(entry_id=i, sim=0.8, store="fast", latents=np.zeros((2, 3), np.float16), t_first=i, t_last=i)


class _Words:
    """The memory's `words`: the told sentence of an entry told with the archive on, None for one told before it."""

    def __init__(self, words: dict):
        self._w = words

    def words(self, ids):
        return {int(i): self._w.get(int(i)) for i in ids}


def test_only_reconstructions_of_entries_the_store_holds_are_replaced():
    mind = object.__new__(Mind)                           # no encoder, no reader: anything else would fail
    store = M.ExchangeStore()
    store.add("My sister lives in Oslo.", "Noted.", at=AT)
    store.session = 1
    mind.simple = M.SimpleAnswerer(store, _keys, None)
    me = SELF_ID_BASE + 1
    # Entry 2 was told before the archive; a self entry is never replaced, even were words kept under its id.
    mind.memory = _Words({1: "My sister lives in Oslo.", me: "hello"})
    shown, said = [_recall(1), _recall(2), _recall(me)], ["[r] sister", "[r] older", "you said: hello"]
    assert mind._simple_notes("my sister?", shown, said, {me: "self"}, None) == [NOTE, "[r] older", "you said: hello"]
    # The paste path's marks: a document, what is inside it and a listing after the shown strings are left alone.
    view = {"shown": [{"id": 1, "as": SHOWN_RECONSTRUCTED}, {"id": 5, "as": SHOWN_IN_DOCUMENT},
                      {"id": 6, "as": SHOWN_DOCUMENT}]}
    assert mind._simple_notes("my sister?", [_recall(1), _recall(6)], ["[r] sister", "DOC", "LISTING"], {}, view) \
        == [NOTE, "DOC", "LISTING"]
    # Nothing the store holds is reconstructed here, or the store is empty: the call is as it was.
    assert mind._simple_notes("my sister?", [_recall(2)], ["[r] older"], {}, None) == ["[r] older"]
    mind.simple = M.SimpleAnswerer(M.ExchangeStore(), _keys, None)
    assert mind._simple_notes("my sister?", shown, said, {me: "self"}, None) == said


def test_the_notes_are_r3s_picks_without_the_window_and_without_the_replies():
    store = M.ExchangeStore()
    store.add("My sister lives in Oslo.", "How lovely, Oslo in winter!", at=AT)
    store.session = 1
    store.add("My sister's cat is called Miso.", "Noted.", at=AT)     # this session's: in the chat window already
    assert M.SimpleAnswerer(store, _keys, None).notes("my sister?") == [NOTE]
    seeded = M.ExchangeStore()
    seeded.seed({"entries": [{"text": "My sister lives in Oslo.", "retired": False}]}, AT)
    assert M.SimpleAnswerer(seeded, _keys, None).notes("my sister?") == [f"Before {M.when(AT)}: My sister lives in Oslo."]
    assert M.SimpleAnswerer(M.ExchangeStore(), _keys, None).notes("my sister?") == []


def test_chat_py_refuses_the_notes_without_the_simple_route(capsys):
    spec = importlib.util.spec_from_file_location("chat_notes_chat", ROOT / "scripts" / "chat.py")
    chat = sys.modules["chat_notes_chat"] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(chat)
    with pytest.raises(SystemExit):
        chat.main(["--checkpoint", "checkpoints/none.pt", "--chat-notes", "simple"])
    assert "--chat-notes simple shows a chat turn the simple route's store" in capsys.readouterr().err
