"""Row A42 v2: a pasted block kept as a document (`Mind(paste_mode=...)`, `Mind.tell_paste`;
`docs/plan/endgame.md`, "A42 v2, pre-registered 2026-10-02 before any code", decision 36).

Numpy only. A topic encoder (a text's key is the unit vector of its first topic word plus a little of its
own hashed noise, so a question finds the entries of its topic and nothing else; its latents name the text
in a registry), a reader whose reconstruction is marked ``[reconstructed]`` (so a shown reconstruction and
shown words can never be confused), and a bridge over a function that records every prompt.

What each test would catch, and the mutant of `system.py` / `memory.py` it was run against:

* the setting reaching a path with it off, or a paste mode reading a memory that holds no paste -- an
  extra encode, a recall, a changed prompt or store, A43's continuation or A33 v5's self slot shown
  otherwise (mutants: the ``has_source`` short cut removed from `_paste_hit`; `_paste_words` reconstructing
  self entries at ``self_chat="verbatim"``; the reconstruction batch taken per entry);
* a paste kept without its words or its id, or through the gate, or the gate left bypassed (mutants:
  ``kept_text`` not passed to ``observe``; the config swap removed; the ``finally`` restore removed);
* a table row stored without its header, or prose read as a table (mutants: `find_tables` returning
  nothing; the comma header's three-cell and list-item rules removed);
* a recalled pasted entry reconstructed instead of shown as its words, or shown without its mark
  (mutants: ``as_text`` empty; `PASTE_MARK` dropped from `paste_text`);
* the chat-route rule firing on a question that recalls no paste, or not firing on one that does, or its
  probe touching what it reads (mutants: the rule's ``_paste_hit`` condition replaced by True, by False;
  ``touch=False`` removed from the probe);
* the document not the paste's lines in order, over its budget, or without the recalled line (mutants: the
  budget check removed; the neighbours ordered from the start instead of from the hits);
* two lines of one paste collapsing each other (mutant: ``apart`` not passed to `collapse`);
* a paste's words lost by a save and a load, or a file with no paste changing layout (mutants: the save's
  ``kept_text`` block removed; written at every save);
* two lines of one paste filed at one address, or superseded or merged by each other at sleep, or the
  exception reaching another paste or a told entry (manager's decision, 2026-10-02; mutants listed above
  `test_the_same_address_rule_never_files_a_line_at_another_line_of_its_paste`).

Run 2026-10-02 against 53 mutants of those kinds (with `test_chat_paste` and `test_eval_piles_v2`) in a
sandbox copy: all caught.
"""
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jepa.mind.bridge import TextBridge  # noqa: E402
from jepa.mind.memory import LatentMemory, MemoryConfig  # noqa: E402
from jepa.mind.system import (ASK, CHAT, PASTE_DOC_MARK, PASTE_DOC_TOKENS, PASTE_GAP, PASTE_MARK,  # noqa: E402
                              PASTE_MODES, SHOWN_DOCUMENT, SHOWN_IN_DOCUMENT, SHOWN_RECONSTRUCTED, SHOWN_TEXT, Mind,
                              PasteResult, paste_document, paste_mode_setting, paste_of, paste_source, paste_units,
                              split_sentences)
from jepa.mind.types import Encoded  # noqa: E402

TOPICS = {w: i for i, w in enumerate("wifi sister padlock kestrel router bees".split())}
RECON = "[reconstructed] "
REPLY = "Here is a reply."


class TopicEncoder:
    """Keys by topic (see the module docstring); ``calls`` counts its batches, so a path that encodes
    where it should not is seen. Latents: the text's own hashed noise in slot 0 (so two texts never
    agree in content) and its registry index in slot 1 (so the reader can name it)."""

    d_key, K, d_lat = 32, 2, 8
    encoder_id = "topic/1"

    def __init__(self, spread: float = 0.6):
        self.spread = spread
        self.texts: list[str] = []
        self.calls = 0

    def _noise(self, text: str, width: int) -> np.ndarray:
        seed = int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)
        v = np.random.default_rng(seed).normal(size=width)
        return v / np.linalg.norm(v)

    def encode(self, texts, *, as_query: bool = False):
        self.calls += 1
        out = []
        for text in texts:
            topic = next((TOPICS[w] for w in re.findall(r"[a-z]+", text.lower()) if w in TOPICS), None)
            if topic is None:
                key = self._noise(text, self.d_key)
            else:
                key = np.eye(self.d_key)[topic] + self.spread * self._noise(text, self.d_key)
            if text not in self.texts:
                self.texts.append(text)
            z = np.zeros((self.K, self.d_lat), np.float32)
            z[0] = self._noise("|lat|" + text, self.d_lat)
            z[1, 0] = self.texts.index(text) + 1
            out.append(Encoded(key=(key / np.linalg.norm(key)).astype(np.float32), latents=z.astype(np.float16)))
        return out

    def text_of(self, z) -> str:
        return self.texts[int(round(float(np.asarray(z, np.float32)[1, 0]))) - 1]


class TagReader:
    """Answers a span; reconstructs an entry as its registry text, marked, and counts both."""

    def __init__(self, enc: TopicEncoder):
        self.enc = enc
        self.answered: list[str] = []
        self.reconstructed = 0

    def answer(self, question, memories, *, max_new_tokens: int = 24) -> str:
        self.answered.append(question)
        return "a span"

    def reconstruct(self, latents, *, max_new_tokens: int = 48) -> str:
        self.reconstructed += 1
        return RECON + self.enc.text_of(latents)


class RefuseAll:
    """A write gate that refuses everything: what a paste must get past and a tell must not."""

    d = TopicEncoder.d_key
    meta = {"encoder_id": TopicEncoder.encoder_id}

    def predict(self, keys):
        return np.full(len(np.atleast_2d(keys)), 0.1)


def words(text: str) -> int:
    return len(str(text).split())


def make(paste_mode=None, *, gate=None, config=None, spread: float = 0.6, **kw) -> Mind:
    enc = TopicEncoder(spread)
    prompts: list = []

    def generate(messages):
        prompts.append(messages)
        return REPLY

    bridge = TextBridge(model_id="fake/instruct", generate_fn=generate, count_tokens=words)
    memory = LatentMemory(enc.d_key, encoder_id=enc.encoder_id, worth=gate, config=config or MemoryConfig())
    mind = Mind(enc, TagReader(enc), memory, bridge=bridge, paste_mode=paste_mode, **kw)
    mind.prompts = prompts
    return mind


def system_of(mind: Mind) -> str:
    """The system message of the last chat call: where the memories are listed."""
    return mind.prompts[-1][0]["content"]


ROUTER = "Router settings for the flat\nThe wifi password is Quokka!Lantern9.\nThe padlock code is 7316."


# ----- the setting ----------------------------------------------------------------------------------

def test_off_by_default_and_a_mode_needs_a_bridge():
    mind = make()
    assert mind.paste_mode is None and "paste_mode" not in mind.stats()
    with pytest.raises(ValueError, match="paste_mode None"):
        mind.tell_paste("A line.")
    for mode in PASTE_MODES:
        assert make(mode).stats()["paste_mode"] == mode and paste_mode_setting(mode) == mode
    assert make("document").stats()["paste_doc_tokens"] == PASTE_DOC_TOKENS == 1000
    for bad in ("on", "Verbatim", True, 1, ""):
        with pytest.raises(ValueError):
            paste_mode_setting(bad)
    enc = TopicEncoder()
    with pytest.raises(ValueError, match="needs a bridge"):
        Mind(enc, TagReader(enc), LatentMemory(enc.d_key, encoder_id=enc.encoder_id), paste_mode="verbatim")
    assert paste_of(paste_source(17)) == 17 and paste_of("told") is None and paste_of("inferred") is None


# ----- a paste kept with its words and its id, the gate bypassed ---------------------------------------

def test_a_paste_is_kept_with_its_words_and_its_id_and_the_gate_bypassed():
    mind = make("verbatim", gate=RefuseAll())
    cut = mind.memory.config.worth_reject
    told = mind.tell_many(["My sister lives in Oslo."])[0]
    assert [w.action for w in told.writes] == ["rejected"]
    got = mind.tell_paste(ROUTER)
    assert isinstance(got, PasteResult) and got.sentences == paste_units(ROUTER) == ROUTER.splitlines()
    # Every line stored though the gate refuses each, its worth still scored and kept; the gate back after.
    assert [w.action for w in got.writes] == ["stored"] * 3 and all(w.worth == pytest.approx(0.1) for w in got.writes)
    assert mind.memory.config.worth_reject == cut and mind.n_told == 1 + 3
    assert mind.tell_many(["My sister lives in Oslo."])[0].writes[0].action == "rejected"
    # Every entry marked with the paste's id and keeping its words, word for word.
    prov = mind.memory.provenance(got.entry_ids)
    assert prov == {i: (paste_source(got.paste), unit) for i, unit in zip(got.entry_ids, got.sentences)}
    assert mind.pasted(got.entry_ids) == {i: {"paste": got.paste, "text": u} for i, u in zip(got.entry_ids, got.sentences)}
    # A second paste is another id; a told sentence is neither marked nor kept in words.
    again = mind.tell_paste("The router is in the hall cupboard.")
    assert again.paste > got.paste
    open_mind = make("verbatim")
    (w,) = open_mind.tell("My sister lives in Oslo.")
    assert open_mind.memory.provenance([w.entry_id]) == {w.entry_id: ("told", None)} and not open_mind.pasted([0])


def test_the_latent_mode_marks_the_paste_and_keeps_no_words():
    mind = make("latent")
    got = mind.tell_paste(ROUTER)
    assert {src for src, _ in mind.memory.provenance(got.entry_ids).values()} == {paste_source(got.paste)}
    assert all(text is None for _, text in mind.memory.provenance(got.entry_ids).values())
    # Given units are written as given: breakdown-v2's lines.
    units = mind.tell_paste(units=["Kestrel Rovers have 33 points.", "  ", "The wifi password is Quokka."])
    assert units.sentences == ["Kestrel Rovers have 33 points.", "The wifi password is Quokka."]


# ----- a table row carries its header ------------------------------------------------------------------

@pytest.mark.parametrize("block, units", [
    # The pre-registration's example.
    ("Team | Played | Won | Drawn | Lost | Points\nFenwick Harriers | 14 | 7 | 5 | 2 | 26",
     ["Team | Played | Won | Drawn | Lost | Points", "Fenwick Harriers: Played 14, Won 7, Drawn 5, Lost 2, Points 26"]),
    # Markdown, outer pipes and a rule line (dropped); an empty cell left out.
    ("| Name | Phone | Room |\n|---|:---:|---|\n| Orla Mbeki |  | G01 |\n| Yusra Qadir | 2219 | B206 |",
     ["| Name | Phone | Room |", "Orla Mbeki: Room G01", "Yusra Qadir: Phone 2219, Room B206"]),
    # CSV, a quoted cell holding a comma, two rows.
    ('item,in_stock,supplier\nflour,14,"Pellow Mills, Ltd"\nsugar,22,Dunmore',
     ["item,in_stock,supplier", "flour: in_stock 14, supplier Pellow Mills, Ltd", "sugar: in_stock 22, supplier Dunmore"]),
    # Tabs.
    ("Name\tExtension\nOrla\t1000", ["Name\tExtension", "Orla: Extension 1000"]),
    # Prose and a table between it: the prose split as the tell path splits it.
    ("Calloway directory. Updated in May.\n\nName | Extension\nOrla | 1000\n\nCall reception first.",
     ["Calloway directory.", "Updated in May.", "Name | Extension", "Orla: Extension 1000", "Call reception first."]),
])
def test_a_table_row_carries_its_header(block, units):
    assert paste_units(block) == units


@pytest.mark.parametrize("block", [
    "We met at 7, ate at 8, and left at 9.\nThen we went home, tired, happy and full.",   # prose with commas
    "- tents, stoves, pots\n- maps, compass, torch\n- hats, gloves, socks",                 # a list, not a table
    "a,b,c\n1,2,3",                                                                         # a comma table of one row
    "Hello there, Sam\nThanks again, see you soon\nBest wishes, Ann",                       # one comma a line is prose
    "Totals | 2024\n14 | 15",                                                               # a header of values
])
def test_text_that_is_not_a_table_is_split_as_the_tell_path_splits_it(block):
    assert paste_units(block) == split_sentences(block)


def test_the_dev_piles_are_the_lines_arm_s_units_but_for_their_table_rows():
    """On A42's dev set (the test set is not read): every prose and list pile is exactly A42 ``lines``'
    units, and every table row has its header."""
    import json

    for line in (ROOT / "configs" / "a42-piles-dev.jsonl").read_text(encoding="utf-8").splitlines():
        pile = json.loads(line)
        units, plain = paste_units(pile["pile"]), split_sentences(pile["pile"])
        assert len(units) == len(plain)
        changed = [(u, p) for u, p in zip(units, plain) if u != p]
        if pile["cell"] == "table":
            assert len(changed) == len(plain) - 2   # the title and the header line are as they were
            assert all(":" in u and "|" not in u for u, _ in changed)
        else:
            assert changed == []


# ----- a recalled pasted entry is shown as its words -----------------------------------------------------

def test_a_recalled_pasted_entry_is_shown_as_its_words_with_the_mark_and_a_told_one_reconstructed():
    mind = make("verbatim")
    mind.tell("My wifi is slow on Sundays.")
    mind.tell_paste(ROUTER)
    reader = mind.reader
    before = reader.reconstructed
    reply, answers, routes = mind.turn_detail("What is the wifi password?", assistant=True)
    assert routes == [CHAT] and reply == REPLY
    shown = system_of(mind)
    assert f"{PASTE_MARK} The wifi password is Quokka!Lantern9." in shown
    assert RECON + "The wifi password" not in shown
    # The told entry beside it is the reader's reconstruction, and the only one reconstructed.
    assert RECON + "My wifi is slow on Sundays." in shown and reader.reconstructed == before + 1
    view = answers[0].paste
    assert view["rerouted"] is False and view["mode"] == "verbatim" and len(view["pastes"]) == 1
    assert sorted(s["as"] for s in view["shown"]) == [SHOWN_RECONSTRUCTED, SHOWN_TEXT]
    # ``reconstructed`` is what the model was shown: the words, marked, beside the reconstruction.
    assert sorted(answers[0].reconstructed) == [f"{PASTE_MARK} The wifi password is Quokka!Lantern9.",
                                                RECON + "My wifi is slow on Sundays."]


def test_without_a_paste_mode_the_same_memory_is_reconstructed():
    """The same paste, written and then read with the setting off: what the setting changes is the view."""
    mind = make("verbatim")
    mind.tell_paste(ROUTER)
    mind.paste_mode = None
    _, answers, _ = mind.turn_detail("What is the wifi password?", assistant=True)
    assert PASTE_MARK not in system_of(mind) and RECON + "The wifi password is Quokka!Lantern9." in system_of(mind)
    assert answers[0].paste is None


# ----- the chat-route rule ----------------------------------------------------------------------------------

def test_the_chat_route_rule_fires_on_a_pasted_hit_and_only_there():
    mind = make("verbatim")
    mind.tell("My sister lives in Oslo.")
    mind.tell_paste("Router notes\nMy wifi password is Quokka!Lantern9.")
    reader = mind.reader
    # An A1-A3 question: its recall holds no pasted entry, so it is asked as it always was.
    _, answers, routes = mind.turn_detail("Where does my sister live?", assistant=True)
    assert routes == [ASK] and answers[0].route == ASK and answers[0].paste is None
    assert reader.answered[-1] == "Where does my sister live?"
    asked = len(reader.answered)
    # A question routed to ask whose recall hits the paste: answered on the chat route, the words shown.
    _, answers, routes = mind.turn_detail("What is my wifi password?", assistant=True)
    assert routes == [CHAT] and answers[0].route == CHAT and answers[0].paste["rerouted"] is True
    assert len(reader.answered) == asked and f"{PASTE_MARK} My wifi password is Quokka!Lantern9." in system_of(mind)
    # The rule is what moved it: with the setting off the same question is asked.
    mind.paste_mode = None
    _, _, routes = mind.turn_detail("What is my wifi password?", assistant=True)
    assert routes == [ASK]


def test_the_rule_s_look_touches_nothing_and_a_memory_with_no_paste_is_not_looked_at():
    mind = make("verbatim")
    mind.tell("My wifi is slow on Sundays.")
    calls = mind.encoder.calls
    assert mind._paste_hit("What is my wifi password?") is False and mind.encoder.calls == calls
    mind.tell_paste(ROUTER)
    used = [m.recalled for m in mind.memory.fast.meta]
    assert mind._paste_hit("What is my wifi password?") is True
    assert [m.recalled for m in mind.memory.fast.meta] == used
    assert mind._paste_hit("Where does my sister live?") is False


def test_the_two_route_chat_never_reroutes():
    mind = make("verbatim")
    mind.tell_paste(ROUTER)
    _, _, routes = mind.turn_detail("What is my wifi password?", assistant=False)
    assert routes == [ASK]


# ----- the document ---------------------------------------------------------------------------------------

DOOR = ("Door codes for the flat\nThe front door code is 1111.\nThe kestrel shed code is 7316.\n"
        "The back gate code is 2468.\nThe kestrel garage code is 9090.")


def test_document_mode_shows_the_whole_paste_in_order_once():
    mind = make("document")
    mind.tell("My sister lives in Oslo.")
    got = mind.tell_paste(DOOR)
    _, answers, routes = mind.turn_detail("What is the kestrel shed code?", assistant=True)
    shown = system_of(mind)
    block = "\n".join([PASTE_DOC_MARK, *got.sentences])
    assert block in shown and shown.count(PASTE_DOC_MARK) == 1 and RECON not in shown
    # Both kestrel lines were recalled: the first opens the document, the second is inside it.
    view = answers[0].paste
    assert sorted(s["as"] for s in view["shown"]) == [SHOWN_DOCUMENT, SHOWN_IN_DOCUMENT]
    assert view["documents"] == [{"paste": got.paste, "lines": 5, "shown_lines": 5, "hits": [2, 4],
                                  "tokens": sum(words(u) + 1 for u in got.sentences), "whole": True}]


def test_a_document_over_its_budget_keeps_the_recalled_lines_and_their_neighbours_in_order():
    lines = [f"Entry {k} of the long list is the value V{k:04d} here." for k in range(300)]   # 11 words each
    text, record = paste_document(lines, [250], words)
    body = text.split("\n")
    assert body[0] == PASTE_DOC_MARK and body[1] == PASTE_GAP
    kept = [b for b in body[1:] if b != PASTE_GAP]
    assert lines[250] in kept and record["tokens"] <= PASTE_DOC_TOKENS and record["whole"] is False
    assert sum(words(b) + 1 for b in kept) == record["tokens"]
    # In order, one contiguous window around the hit, its neighbours first.
    at = [lines.index(b) for b in kept]
    assert at == sorted(at) and at == list(range(at[0], at[-1] + 1)) and at[0] <= 250 <= at[-1]
    assert record["shown_lines"] == len(kept) == PASTE_DOC_TOKENS // (words(lines[0]) + 1)
    # Two hits far apart: both kept, a gap between them.
    text, _ = paste_document(lines, [10, 290], words)
    assert lines[10] in text and lines[290] in text and f"\n{PASTE_GAP}\n" in text
    # A recalled line alone over the budget is shown cut.
    text, record = paste_document(["word " * 2000], [0], words)
    assert record["shown_lines"] == 1 and not record["whole"] and words(text) < 1100


# ----- one paste's lines never collapse each other ---------------------------------------------------------

def test_one_paste_s_lines_do_not_collapse_each_other_and_told_ones_still_do():
    config = MemoryConfig(topic_sim=0.3, dup_key_sim=0.99)
    rows = ["Kestrel Rovers: Played 14, Points 33", "Kestrel Athletic: Played 13, Points 29"]
    told = make("verbatim", config=config)
    told.tell_many(rows)
    _, answers, _ = told.turn_detail("How many points do Kestrel Rovers have?", assistant=True)
    assert len(answers[0].bridge_collapsed) == 1 and RECON + rows[0] not in system_of(told)
    pasted = make("verbatim", config=config)
    pasted.tell_paste("\n".join(rows))
    _, answers, _ = pasted.turn_detail("How many points do Kestrel Rovers have?", assistant=True)
    assert answers[0].bridge_collapsed == [] and all(f"{PASTE_MARK} {r}" in system_of(pasted) for r in rows)
    # A told line after the paste still collapses the paste's line at its topic, as recency says.
    pasted.tell("Kestrel Rovers now have 36 points.")
    _, answers, _ = pasted.turn_detail("How many points do Kestrel Rovers have?", assistant=True)
    assert len(answers[0].bridge_collapsed) == 2


# ----- the memory: kept words survive a save, and follow the same-address rules ------------------------------

def test_a_paste_s_words_survive_a_save_and_a_file_without_one_is_the_layout_it_was(tmp_path):
    import json

    mind = make("verbatim")
    mind.tell("My sister lives in Oslo.")
    got = mind.tell_paste(ROUTER)
    mind.save_memory(tmp_path / "m.npz")
    other = make("verbatim")
    other.load_memory(tmp_path / "m.npz")
    ids = [0, *got.entry_ids]
    assert other.memory.provenance(ids) == mind.memory.provenance(ids)
    plain = make()
    plain.tell("My sister lives in Oslo.")
    plain.save_memory(tmp_path / "plain.npz")
    for path, has in ((tmp_path / "m.npz", True), (tmp_path / "plain.npz", False)):
        with np.load(path) as z:
            header = json.loads(z["header"].tobytes().decode("utf-8"))
        assert ("kept_text" in header) is has


def test_a_change_at_a_pasted_address_replaces_its_words_and_a_pasted_repeat_relabels():
    mem = LatentMemory(4, encoder_id="t")
    key = np.array([1, 0, 0, 0], np.float32)
    z1, z2 = (np.random.default_rng(s).normal(size=(2, 3)).astype(np.float16) for s in (1, 2))
    w = mem.observe(Encoded(key, z1), source="paste:1", kept_text="Wifi: Quokka")
    assert mem.provenance([w.entry_id]) == {w.entry_id: ("paste:1", "Wifi: Quokka")}
    # A told change at the address: its content and its words go, as the content does.
    assert mem.observe(Encoded(key, z2), source="told").action == "updated"
    assert mem.provenance([w.entry_id]) == {w.entry_id: ("told", None)}
    # A pasted repeat of what is stored: the same statement, now in the user's words.
    assert mem.observe(Encoded(key, z2), source="paste:5", kept_text="Wifi: Lantern").action == "strengthened"
    assert mem.provenance([w.entry_id]) == {w.entry_id: ("paste:5", "Wifi: Lantern")}
    # A told repeat leaves the words where they are.
    assert mem.observe(Encoded(key, z2), source="told").action == "strengthened"
    assert mem.provenance([w.entry_id]) == {w.entry_id: ("paste:5", "Wifi: Lantern")}
    assert mem.entries_from("paste:5") == [(w.entry_id, "Wifi: Lantern")] and mem.has_source("paste:")


# ----- one paste's lines are never one address, never superseded or merged by each other --------------------
# (manager, 2026-10-02.) Mutants caught: the ``apart`` look removed from ``observe``; ``_consolidate``'s own
# rows not left out; its twins read on every row; either rule widened to every paste (``startswith`` for
# ``==``); the same-address exception applied to told sources too.

def unit(v) -> np.ndarray:
    v = np.asarray(v, np.float32)
    return v / np.linalg.norm(v)


def latents(seed: int) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=(2, 3)).astype(np.float16)


def test_the_same_address_rule_never_files_a_line_at_another_line_of_its_paste():
    key = unit([1, 0, 0, 0])
    mem = LatentMemory(4, encoder_id="t")
    a = mem.observe(Encoded(key, latents(1)), source="paste:1", kept_text="Kestrel Rovers: Points 33")
    # Another line of the same paste at the very same key: stored as its own entry, whatever its content.
    b = mem.observe(Encoded(key, latents(2)), source="paste:1", kept_text="Kestrel Athletic: Points 29")
    c = mem.observe(Encoded(key, latents(1)), source="paste:1", kept_text="Kestrel Rovers: Points 33")
    assert [w.action for w in (a, b, c)] == ["stored"] * 3 and len({a.entry_id, b.entry_id, c.entry_id}) == 3
    # Another paste, or a told sentence, at that address: today's rules (a repeat strengthens, a change
    # updates), and against the nearest entry of any paste but its own.
    assert mem.observe(Encoded(key, latents(1)), source="paste:2", kept_text="x").action == "strengthened"
    assert mem.observe(Encoded(key, latents(3)), source="told").action == "updated"
    told = LatentMemory(4, encoder_id="t")
    told.observe(Encoded(key, latents(1)), source="told")
    assert told.observe(Encoded(key, latents(2)), source="told").action == "updated"


def test_sleep_never_supersedes_or_merges_two_lines_of_one_paste_and_still_does_across_pastes():
    near = unit([1, 0.42, 0, 0])      # key cosine 0.92 to [1, 0, 0, 0]: above topic_sim, below dup_key_sim
    config = MemoryConfig(min_count=1)

    def slept(sources, keys, contents) -> tuple[LatentMemory, object]:
        mem = LatentMemory(4, encoder_id="t", config=config)
        for source, key, seed in zip(sources, keys, contents):
            mem.observe(Encoded(key, latents(seed)), source=source,
                        kept_text=f"line {seed}" if source.startswith("paste:") else None)
        return mem, mem.sleep()

    key = unit([1, 0, 0, 0])
    assert float(key @ near) >= config.topic_sim and float(key @ near) < config.dup_key_sim
    mem, report = slept(["paste:1", "paste:1"], [key, near], [1, 2])
    assert (report.superseded, report.merged, len(mem.slow)) == (0, 0, 2)
    # Twins of one paste (same key, same content: a line pasted twice in one block) are not folded either.
    mem, report = slept(["paste:1", "paste:1"], [key, key], [1, 1])
    assert (report.superseded, report.merged, len(mem.slow)) == (0, 0, 2)
    # Across two pastes, and between told entries, the newer still supersedes the older, as ever.
    for sources in (["paste:1", "paste:2"], ["told", "told"], ["paste:1", "told"]):
        mem, report = slept(sources, [key, near], [1, 2])
        assert (report.superseded, len(mem.slow)) == (1, 1), sources


TABLE = "Team | Played | Points\nKestrel Rovers | 14 | 33\nKestrel Athletic | 13 | 29\nKestrel United | 12 | 20"


def test_a_table_whose_rows_share_an_address_survives_a_sleep_and_a_repaste_row_by_row():
    mind = make("verbatim", spread=0.05, config=MemoryConfig(min_count=1))
    got = mind.tell_paste(TABLE)
    rows = got.entry_ids[1:]
    keys = [mind.memory.key(i) for i in rows]
    cos = [float(a @ b) for i, a in enumerate(keys) for b in keys[i + 1:]]
    assert min(cos) >= mind.memory.config.dup_key_sim   # every pair above 0.95, so above topic_sim too
    assert [w.action for w in got.writes] == ["stored"] * 4
    report = mind.sleep()
    assert (report.consolidated, report.superseded, report.merged) == (4, 0, 0) and len(mind.memory.slow) == 4
    assert [t for _, t in mind.memory.entries_from(paste_source(got.paste))] == got.sentences
    # The same table pasted again: each line is another paste's, so each strengthens its own copy and the
    # four rows are still four entries, now the new paste's.
    again = mind.tell_paste(TABLE)
    assert [w.action for w in again.writes] == ["strengthened"] * 4 and again.entry_ids == got.entry_ids
    assert [t for _, t in mind.memory.entries_from(paste_source(again.paste))] == got.sentences
    mind.sleep()
    assert len(mind.memory.slow) == 4 and not mind.memory.entries_from(paste_source(got.paste))
    # A told update at a row's address still updates, and sleep then lets it supersede that row.
    (w,) = mind.tell("Kestrel Rovers now have 36 points.")
    assert w.action == "updated"
    report = mind.sleep()
    assert report.superseded == 1 and len(mind.memory.slow) == 4
    assert len(mind.memory.entries_from(paste_source(again.paste))) == 3   # the header and two rows
    assert mind.memory.provenance([w.entry_id]) == {w.entry_id: ("told", None)}


# ----- off, and on with no paste in the memory, every path is what it was -----------------------------------

SCRIPT = ["My sister lives in Oslo.", "Where does my sister live?", "hello there",
          "can you write a short note about my sister", "My wifi password is Quokka!Lantern9.",
          "What is my wifi password?", "I keep bees now. Where does my sister live?",
          "What did you tell me about my sister?", "The padlock code is 7316 and the router is upstairs."]


def store_digest(path: Path) -> str:
    """The sha256 of a saved store's arrays and header, less the header's read counters and timings
    (``residence``), which count reads and wall time and are no part of what is stored (A43's digest)."""
    import json

    h = hashlib.sha256()
    with np.load(path) as z:
        for name in sorted(z.files):
            if name == "header":
                head = json.loads(z[name].tobytes().decode("utf-8"))
                head.pop("residence", None)
                h.update(json.dumps(head, sort_keys=True).encode("utf-8"))
            else:
                h.update(name.encode() + np.ascontiguousarray(z[name]).tobytes())
    return h.hexdigest()


def replay(mind: Mind, tmp_path: Path, name: str) -> dict:
    """``SCRIPT`` as chat.py runs it (a model-answered turn enters the window), and everything a turn
    leaves: replies, routes, answers' routes, the prompts, the store, the encoder's batches and what the
    reader was asked and made."""
    history: list = []
    out = []
    for line in SCRIPT:
        reply, answers, routes = mind.turn_detail(line, history=history[-6:], assistant=True)
        if any(r != "tell" for r in routes):
            history.append((line, reply))
        out.append((reply, routes, [(a.route, a.text, a.reconstructed, a.bridge_collapsed) for a in answers]))
    mind.save_memory(tmp_path / f"{name}.npz")
    return {"turns": out, "prompts": list(mind.prompts), "encodes": mind.encoder.calls,
            "store": store_digest(tmp_path / f"{name}.npz"),
            "reader": (list(mind.reader.answered), mind.reader.reconstructed)}


@pytest.mark.parametrize("kw", [
    {},
    {"whole_turn": "v1.1"},
    {"answer_tells": True},                                                           # A43's path
    {"self_memory": True, "self_verbatim": True, "self_chat": "verbatim"},           # A33 v5's path
    {"self_memory": True},                                                            # A33's reconstructed slot
])
@pytest.mark.parametrize("mode", PASTE_MODES)
def test_a_paste_mode_on_a_memory_with_no_paste_changes_nothing(tmp_path, kw, mode):
    off = replay(make(None, **kw), tmp_path, "off")
    on = replay(make(mode, **kw), tmp_path, "on")
    assert on == off
    assert off["prompts"] and off["turns"][1][1] == [ASK]
