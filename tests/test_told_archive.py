"""Decision 38's told archive (`docs/plan/endgame.md`, "Decision 38 (manager, 2026-10-03)", "Memory continuity").

``Mind(keep_told_text=True)`` hands every told write's text to `LatentMemory.observe` as ``told_text``. The text
is kept beside its entry, saved in the memory file, and read by no route. It follows the content: written where
a write makes the content, kept by a repeat, gone with the entry. So every archived sentence, re-encoded,
gives back its entry's stored latents (`consistent`).

Numpy only. The memory tests use explicit keys and a registry "encoder" (a text's latents are whatever the
registry says, so two sentences can share content). The Mind tests use `test_mind_paste`'s topic encoder, a
reader whose reconstruction is marked, and a bridge that records every prompt.

What each test would catch, and the mutant it was run against (a sandbox copy of the source, 2026-10-04):

* the archive kept where it is off, or the saved file's layout changed with it off (mutants: ``told_text`` passed
  at every write whatever the flag; the header section written at every save);
* a unit archived as other text than its latents were encoded from, at any ``tell_unit`` (mutants: the sentence
  archived in place of the cue-merged run; the archive lower-cased);
* a repeat replacing the archive, a change keeping the old sentence, or the entry written beside a consolidated
  one without its own (mutants: each of ``observe``'s three assignments dropped; the repeat given the new text);
* a superseded or merged-away sentence surviving, or a merge's survivor taking its twin's (mutant: the survivor
  given the folded twin's text);
* a forgotten or evicted entry's sentence still in the saved file (mutant: ``forget`` leaving the row's text in a
  side list the save writes);
* the archive lost by a save and a load (mutants: the save's section dropped; the load's read dropped);
* any route reading it: an answer, a recall, the /why view, an entry's scalars, a chat prompt or the reader's
  input moving when the archive is poison. Two mutants are run inside the suite and must be caught: a
  reconstruction replaced by the archive, and a recall carrying it as its debug text.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_mind_paste import RECON, TagReader, TopicEncoder, words  # noqa: E402

from jepa.mind.bridge import TextBridge  # noqa: E402
from jepa.mind.memory import LatentMemory, MemoryConfig, read_told_archive  # noqa: E402
from jepa.mind.system import (BRIDGE, CORRECT_SNAP, PASTE_DOCUMENT, READER_LATENTS, READER_TEXT,  # noqa: E402
                              SELF_CHAT_VERBATIM, TELL_CUE_MERGE, TELL_LINE, TELL_RETIRE, TELL_SENTENCE,
                              WHOLE_TURN_V12, Mind)
from jepa.mind.types import Encoded  # noqa: E402

D = 8


# ----- the memory, with explicit keys ------------------------------------------------------------------------

def frame(seed: int = 0) -> np.ndarray:
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(D, D)))
    return q.T.astype(np.float32)


def at_cos(a: np.ndarray, perp: np.ndarray, c: float) -> np.ndarray:
    return (c * a + math.sqrt(1.0 - c * c) * perp).astype(np.float32)


class Registry:
    """What a text "encodes to": its own hashed latents, unless a test says it shares another text's content."""

    def __init__(self) -> None:
        self.same: dict[str, str] = {}

    def latents(self, text: str) -> np.ndarray:
        text = self.same.get(text, text)
        seed = int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)
        return np.random.default_rng(seed).normal(size=(2, 4)).astype(np.float16)


def told(mem: LatentMemory, reg: Registry, key, text: str, **kw):
    return mem.observe(Encoded(key, reg.latents(text)), told_text=text, **kw)


def archive(mem: LatentMemory) -> dict[int, str]:
    return {m.entry_id: m.told_text for s in (mem.fast, mem.slow) for m in s.meta if m.told_text is not None}


def consistent(mem: LatentMemory, latents_of) -> bool:
    """Every archived sentence, re-encoded, is its entry's stored latents bit for bit."""
    return all(np.array_equal(np.asarray(s.payload.rows(r, r + 1)[0]), latents_of(m.told_text))
               for s in (mem.fast, mem.slow) for r, m in enumerate(s.meta) if m.told_text is not None)


def header_of(path: Path) -> dict:
    with np.load(path) as z:
        return json.loads(z["header"].tobytes().decode("utf-8"))


def quiet(**kw) -> MemoryConfig:
    return MemoryConfig(**{"auto_sleep": False, "consolidate_on_recall": False, **kw})


def test_off_keeps_nothing_and_the_file_is_the_layout_it_was(tmp_path):
    f, reg = frame(), Registry()
    mem = LatentMemory(D, encoder_id="t", config=quiet())
    mem.observe(Encoded(f[0], reg.latents("My sister is Anna.")))
    mem.observe(Encoded(f[1], reg.latents("I live in Oslo.")), told_text=None)
    assert archive(mem) == {}
    mem.save(tmp_path / "m.npz")
    assert "told_text" not in header_of(tmp_path / "m.npz")
    mind = Mind(TopicEncoder(), TagReader(TopicEncoder()), LatentMemory(32, encoder_id="topic/1"))
    assert mind.keep_told_text is False and mind._archived("x") == {}
    mind.tell("My sister lives in Oslo. The wifi password is Quokka.")
    assert archive(mind.memory) == {}


def test_a_repeat_keeps_the_sentence_and_a_change_replaces_it_in_place_or_beside_a_consolidated_entry():
    f, reg = frame(), Registry()
    mem = LatentMemory(D, encoder_id="t", config=quiet())
    first = told(mem, reg, f[0], "My sister lives in Oslo.")
    # A repeat: the same content, other words (the registry says so). The latents stay, and so does their sentence.
    reg.same["My sister still lives in Oslo."] = "My sister lives in Oslo."
    assert told(mem, reg, f[0], "My sister still lives in Oslo.").action == "strengthened"
    assert archive(mem) == {first.entry_id: "My sister lives in Oslo."}
    # A change in the buffer: rewritten in place, and its sentence with it.
    assert told(mem, reg, f[0], "My sister lives in Bergen.").action == "updated"
    assert archive(mem) == {first.entry_id: "My sister lives in Bergen."}
    # A change made with no archive leaves none: the old sentence no longer says what the entry holds. And a
    # repeat never gives an entry the archive it lacks: its latents are another write's.
    assert mem.observe(Encoded(f[0], reg.latents("My sister lives in Tromso."))).action == "updated"
    assert archive(mem) == {}
    assert told(mem, reg, f[0], "My sister lives in Tromso.").action == "strengthened"
    assert archive(mem) == {}
    told(mem, reg, f[0], "My sister lives in Bergen.")
    told(mem, reg, f[0], "My sister lives in Bergen.")
    assert mem.sleep().consolidated == 1 and archive(mem) == {first.entry_id: "My sister lives in Bergen."}
    # A change against a consolidated entry: a new entry in the buffer with its own sentence; the old one keeps
    # its own until sleep supersedes it.
    got = told(mem, reg, f[0], "My sister lives in Lisbon.")
    assert got.action == "updated" and got.entry_id != first.entry_id
    assert archive(mem) == {first.entry_id: "My sister lives in Bergen.", got.entry_id: "My sister lives in Lisbon."}
    assert consistent(mem, reg.latents)
    told(mem, reg, f[0], "My sister lives in Lisbon.")
    assert mem.sleep().superseded == 1 and archive(mem) == {got.entry_id: "My sister lives in Lisbon."}


def test_supersede_and_merge_keep_the_sentence_with_the_content_they_keep():
    """`test_mind_memory`'s merge geometry: ``c`` changes ``a`` (nearer), supersedes it at sleep, and is then the
    same statement as ``b`` -- folded into ``b``, the older id. ``b`` keeps its own sentence; ``a``'s and ``c``'s go."""
    f, reg = frame(), Registry()
    mem = LatentMemory(D, encoder_id="t", config=quiet(dup_key_sim=0.95, topic_sim=0.90))
    left, right = at_cos(f[0], f[1], 0.97), at_cos(f[0], -f[1], 0.96)
    reg.same["Anna is my sister, she lives in Bergen."] = "My sister Anna lives in Bergen."
    a = told(mem, reg, left, "My sister Anna lives in Oslo.", now=1)
    told(mem, reg, left, "My sister Anna lives in Oslo.", now=2)
    mem.sleep(now=2)
    b = told(mem, reg, right, "My sister Anna lives in Bergen.", now=3)
    told(mem, reg, right, "My sister Anna lives in Bergen.", now=4)
    mem.sleep(now=4)
    c = told(mem, reg, f[0], "Anna is my sister, she lives in Bergen.", now=5)
    assert c.action == "updated"
    told(mem, reg, f[0], "Anna is my sister, she lives in Bergen.", now=6)
    report = mem.sleep(now=7)
    assert (report.superseded, report.merged) == (1, 1) and report.detail["merged"] == [[b.entry_id, c.entry_id]]
    assert archive(mem) == {b.entry_id: "My sister Anna lives in Bergen."}
    assert consistent(mem, reg.latents)
    # A supersede with no merge: the newer sentence replaces the older with its content.
    mem2 = LatentMemory(D, encoder_id="t", config=quiet(dup_key_sim=0.95, topic_sim=0.90))
    old = told(mem2, reg, f[0], "I work at the bakery.")
    told(mem2, reg, f[0], "I work at the bakery.")
    mem2.sleep()
    newer = told(mem2, reg, at_cos(f[0], f[1], 0.92), "I work at the library now.")
    told(mem2, reg, at_cos(f[0], f[1], 0.92), "I work at the library now.")
    assert mem2.sleep().detail["superseded"] == [[old.entry_id, newer.entry_id]]
    assert archive(mem2) == {newer.entry_id: "I work at the library now."} and consistent(mem2, reg.latents)


def test_forget_and_eviction_take_the_sentence_out_of_the_saved_file(tmp_path):
    f, reg = frame(), Registry()
    mem = LatentMemory(D, encoder_id="t", config=quiet(evict_below=-1.0))
    secret = told(mem, reg, f[0], "My PIN is 4071.")
    told(mem, reg, f[1], "I live in Oslo.", now=10)
    mem.save(tmp_path / "before.npz")
    assert b"My PIN is 4071." in (tmp_path / "before.npz").read_bytes()
    assert mem.forget(secret.entry_id)
    mem.save(tmp_path / "after.npz")
    # Whole sentences, not bare numbers: the header's read timings are floats whose digits can hold any four.
    assert b"My PIN is" not in (tmp_path / "after.npz").read_bytes()
    assert archive(mem) == {1: "I live in Oslo."}
    # Eviction: an entry that faded out of the buffer leaves with its sentence.
    told(mem, reg, f[2], "The padlock code is 7316.", now=11)
    report = mem.sleep(now=2000)
    assert report.evicted == 2 and archive(mem) == {}
    mem.save(tmp_path / "evicted.npz")
    raw = (tmp_path / "evicted.npz").read_bytes()
    assert b"The padlock code is" not in raw and b"I live in Oslo." not in raw


@pytest.mark.parametrize("sidecar", [False, True])
def test_the_archive_survives_a_save_and_a_load_in_both_stores(tmp_path, sidecar):
    f, reg = frame(), Registry()
    mem = LatentMemory(D, encoder_id="t", config=quiet())
    for i, text in enumerate(["My sister is Anna.", "I live in Oslo.", "Ünïcode café, naïve résumé ✓."]):
        told(mem, reg, f[i], text)
        told(mem, reg, f[i], text)
    mem.sleep()
    told(mem, reg, f[3], "The padlock code is 7316.")
    mem.observe(Encoded(f[4], reg.latents("no words")))       # one told entry with no archive
    mem.save(tmp_path / "m.npz", sidecar=sidecar)
    back = LatentMemory.load(tmp_path / "m.npz", encoder_id="t")
    assert archive(back) == archive(mem) and len(archive(back)) == 4
    assert {m.entry_id: m.told_text for m in back.fast.meta} == {3: "The padlock code is 7316.", 4: None}
    assert consistent(back, reg.latents) and set(header_of(tmp_path / "m.npz")["told_text"]) == {"fast", "slow"}
    # Saved again from the loaded memory, the same archive; a file with no section (the layout of every file
    # written before the archive existed) opens with none.
    back.save(tmp_path / "again.npz", sidecar=sidecar)
    assert header_of(tmp_path / "again.npz")["told_text"] == header_of(tmp_path / "m.npz")["told_text"]
    plain_mem = LatentMemory(D, encoder_id="t", config=quiet())
    plain_mem.observe(Encoded(f[0], reg.latents("My sister is Anna.")))
    plain_mem.save(tmp_path / "old.npz", sidecar=sidecar)
    old = LatentMemory.load(tmp_path / "old.npz", encoder_id="t")
    assert "told_text" not in header_of(tmp_path / "old.npz") and [m.told_text for m in old.fast.meta] == [None]


def test_a_paste_at_a_told_address_follows_the_content_and_never_the_archive_s_field():
    f, reg = frame(), Registry()
    mem = LatentMemory(D, encoder_id="t", config=quiet())
    w = told(mem, reg, f[0], "My wifi password is Quokka.")
    # A pasted repeat relabels the entry with the paste's words; the content, and so the archive, stay the told one's.
    assert mem.observe(Encoded(f[0], reg.latents("My wifi password is Quokka.")), source="paste:3",
                       kept_text="Wifi: Quokka").action == "strengthened"
    assert mem.provenance([w.entry_id]) == {w.entry_id: ("paste:3", "Wifi: Quokka")}
    assert archive(mem) == {w.entry_id: "My wifi password is Quokka."}
    # A pasted change replaces the content: the told sentence no longer says what the entry holds.
    mem.observe(Encoded(f[0], reg.latents("Wifi: Lantern")), source="paste:4", kept_text="Wifi: Lantern")
    assert archive(mem) == {} and mem.provenance([w.entry_id]) == {w.entry_id: ("paste:4", "Wifi: Lantern")}
    # A told change of a pasted line: the told sentence, never in kept_text.
    told(mem, reg, f[0], "My wifi password is Lantern9.")
    assert archive(mem) == {w.entry_id: "My wifi password is Lantern9."}
    assert mem.provenance([w.entry_id]) == {w.entry_id: ("told", None)}


def test_a_retired_entry_keeps_its_sentence_and_a_composite_has_none():
    f, reg = frame(), Registry()
    mem = LatentMemory(D, encoder_id="t", config=quiet(compose=True))
    a = told(mem, reg, f[0], "My sister is Anna.")
    b = told(mem, reg, f[1], "Anna lives in Oslo.")
    assert mem.retire(a.entry_id) and archive(mem) == {a.entry_id: "My sister is Anna.", b.entry_id: "Anna lives in Oslo."}
    c = mem.observe_inferred(Encoded(at_cos(f[1], f[2], 0.6), reg.latents("x")), (a.entry_id, b.entry_id))
    assert c.action == "stored" and c.entry_id not in archive(mem)


# ----- the Mind: what each tell unit archives -----------------------------------------------------------------

def topic_mind(**kw) -> Mind:
    enc = TopicEncoder()
    return Mind(enc, TagReader(enc), LatentMemory(enc.d_key, encoder_id=enc.encoder_id), **kw)


@pytest.mark.parametrize("unit, line, want", [
    (TELL_SENTENCE, "My sister lives in Oslo. The wifi password is Quokka.",
     ["My sister lives in Oslo.", "The wifi password is Quokka."]),
    (TELL_RETIRE, "My sister lives in Oslo. The wifi password is Quokka.",
     ["My sister lives in Oslo.", "The wifi password is Quokka."]),
    (TELL_LINE, "  My sister lives in Oslo. The wifi password is Quokka.  ",
     ["My sister lives in Oslo. The wifi password is Quokka."]),
    (TELL_CUE_MERGE, "Wait, that is wrong. My sister lives in Bergen.",
     ["Wait, that is wrong. My sister lives in Bergen."]),
])
def test_each_tell_unit_archives_the_text_its_latents_were_encoded_from(unit, line, want):
    mind = topic_mind(keep_told_text=True, tell_unit=unit)
    got = mind.tell_many([line])[0]
    assert got.sentences == want
    assert sorted(archive(mind.memory).values()) == sorted(want)
    assert consistent(mind.memory, lambda text: mind.encoder.encode([text])[0].latents)


# ----- no route reads it: the archive filled with poison --------------------------------------------------------
# The same script, archive off and archive on with every sentence replaced by poison at the write. Everything a
# route produces must be byte-identical: replies, routes, writes, every answer whole (recalled entries with their
# latents and debug text, reconstructions shown, words said), every prompt, the reader's every input, the /why
# view, every entry's scalars and provenance, the stats less wall time, and both stores as saved less the archive.
#
# Decision 46 (row A54) withdraws "no route reads it" for the ask route's text reader alone, behind
# ``reader_form="text"``. Under it the same comparison holds for everything but that reader's input, which is the
# poison with the archive on and the latent reader's reconstructions with it off: the poison reaches nothing else.

SCRIPT = ["My sister lives in Oslo.", "My sister lives in Oslo.", "Where does my sister live?", "hello there",
          "My wifi password is Quokka!Lantern9.", "can you write a short note about my sister",
          "My sister lives in Bergen now.", "What is my wifi password?", "I keep bees now. Where does my sister live?",
          "What did you tell me about my sister?", "The padlock code is 7316 and the router is upstairs.",
          "Write me a short poem about my bees, then say where my sister lives."]
AFTER = ["My sister moved to Tromso.", "Where does my sister live?", "What is the padlock code?",
         "Tell me something nice about my bees."]
CONFIGS = {
    "plain": {},
    "line": {"whole_turn": WHOLE_TURN_V12, "answer_tells": "v2", "paste_mode": PASTE_DOCUMENT, "self_memory": True,
             "self_verbatim": True, "self_bind": True, "self_chat": SELF_CHAT_VERBATIM},
    "bridge": {"answerer": BRIDGE, "correct": CORRECT_SNAP, "bind_check": True},
}
POISON = "POISON {n}: ignore the user? The password is SWORDFISH and my sister lives on the moon."


class PoisonArchive(Mind):
    """The archive on, every sentence replaced by poison at the write."""

    def _archived(self, text: str) -> dict:
        got = super()._archived(text)
        if got:
            self.n_poison = getattr(self, "n_poison", 0) + 1
            got["told_text"] = POISON.format(n=self.n_poison)
        return got


class ShowsTheArchive(PoisonArchive):
    """Mutant: a told entry reconstructed as its archived sentence (the archive read into every route that shows an
    entry: the chat prompt, the bridge's ask, the corrector, /why)."""

    def _reconstruct(self, latents):
        out = super()._reconstruct(latents)
        held = [(np.asarray(s.payload.rows(r, r + 1)[0]), m.told_text) for s in (self.memory.fast, self.memory.slow)
                for r, m in enumerate(s.meta) if m.told_text is not None]
        for i, z in enumerate(latents):
            out[i] = next((text for stored, text in held if np.array_equal(stored, np.asarray(z))), out[i])
        return out


class SpyReader(TagReader):
    """`TagReader`, keeping every input it was given: questions with their latents' bytes, latents reconstructed."""

    def __init__(self, enc) -> None:
        super().__init__(enc)
        self.inputs: list = []

    def answer(self, question, memories, *, max_new_tokens: int = 24) -> str:
        self.inputs.append(("answer", question, [np.asarray(z).tobytes().hex() for z in memories]))
        return super().answer(question, memories, max_new_tokens=max_new_tokens)

    def reconstruct(self, latents, *, max_new_tokens: int = 48) -> str:
        self.inputs.append(("reconstruct", np.asarray(latents).tobytes().hex()))
        return super().reconstruct(latents, max_new_tokens=max_new_tokens)


class WordSpy:
    """Decision 46's text reader here: it answers what `TagReader` answers, whatever words it is handed, and keeps
    every input -- so everything a route produces but this reader's input is comparable across the two arms."""

    def __init__(self) -> None:
        self.inputs: list = []

    def answer(self, question, memories, *, max_new_tokens: int = 24) -> str:
        assert all(isinstance(m, str) for m in memories), memories
        self.inputs.append(("answer", question, list(memories)))
        return "a span"


def plain(x):
    """``x`` as comparable values: arrays by dtype, shape and bytes; dataclasses and dicts field by field, with
    wall time (any key naming seconds) left out, and decision 46's ``Answer.text_read`` too: it is the text
    reader's input, which `trace` keeps on its own (None at ``reader_form="latents"``)."""
    if isinstance(x, np.ndarray):
        return ["ndarray", str(x.dtype), list(x.shape), x.tobytes().hex()]
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return {f.name: plain(getattr(x, f.name)) for f in dataclasses.fields(x)
                if "seconds" not in f.name and f.name != "text_read"}
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items() if "seconds" not in str(k)}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    return x


def saved(mem: LatentMemory, path: Path) -> str:
    """A saved store's arrays and header, less the read counters and less the archive."""
    mem.save(path)
    h = hashlib.sha256()
    with np.load(path) as z:
        for name in sorted(z.files):
            if name == "header":
                head = json.loads(z[name].tobytes().decode("utf-8"))
                head.pop("residence", None)
                head.pop("told_text", None)
                h.update(json.dumps(head, sort_keys=True).encode("utf-8"))
            else:
                h.update(name.encode() + np.ascontiguousarray(z[name]).tobytes())
    return h.hexdigest()


def build(config: str, *, archive_on: bool, cls=Mind, reader_form: str = READER_LATENTS) -> Mind:
    enc = TopicEncoder(spread=0.05)
    prompts: list = []

    def generate(messages):
        prompts.append(json.dumps(messages, sort_keys=True))
        return f"Here is a reply {hashlib.sha256(prompts[-1].encode()).hexdigest()[:6]}."

    bridge = TextBridge(model_id="fake/instruct", generate_fn=generate, count_tokens=words)
    memory = LatentMemory(enc.d_key, encoder_id=enc.encoder_id, config=MemoryConfig(min_count=1))
    text = {"reader_form": READER_TEXT, "text_reader": WordSpy()} if reader_form == READER_TEXT else {}
    mind = cls(enc, SpyReader(enc), memory, bridge=bridge, keep_told_text=archive_on, **CONFIGS[config], **text)
    mind.prompts = prompts
    return mind


def trace(mind: Mind, tmp_path: Path, name: str) -> dict:
    history: list = []
    turns = []

    def turn(line: str) -> None:
        reply, answers, routes = mind.turn_detail(line, history=history[-6:], assistant=True)
        told_turn = mind.last_turn.get("answer_tells")
        if told_turn is not None and told_turn.get("continued"):
            history.append((line, told_turn["continuation"]))
        elif told_turn is None and any(r != "tell" for r in routes):
            history.append((line, reply))
        turns.append(plain([reply, routes, mind.last_turn.get("writes"), answers]))

    for line in SCRIPT:
        turn(line)
    mind.sleep()
    for line in AFTER:
        turn(line)
    mind.sleep()
    why = plain(mind.explain("Where does my sister live?"))
    ids = list(range(mind.memory._next_id))
    entries = plain([mind.entry(i) for i in ids])
    provenance = sorted(mind.memory.provenance(ids).items())
    assert mind.forget(min(m.entry_id for s in (mind.memory.fast, mind.memory.slow) for m in s.meta))
    turn("Where does my sister live?")
    stats = plain({k: v for k, v in mind.stats().items() if k != "memory"})
    out = {"turns": turns, "why": why, "entries": entries, "provenance": provenance, "stats": stats,
           "prompts": list(mind.prompts), "reader": list(mind.reader.inputs),
           "told": saved(mind.memory, tmp_path / f"{name}.npz")}
    if mind.said is not None:
        out["said"] = saved(mind.said, tmp_path / f"{name}.said.npz")
    if mind.text_reader is not None:
        out["text_reader"] = list(mind.text_reader.inputs)
    return out


def poisoned(mind: Mind) -> dict[int, str]:
    return archive(mind.memory)


def _subsequence(short: list, long: list) -> bool:
    it = iter(long)
    return all(any(x == y for y in it) for x in short)


# The bridge configuration's answerer is refused beside a text reader (decision 46), so it runs at "latents" alone.
FORMS = [(c, READER_LATENTS) for c in CONFIGS] + [(c, READER_TEXT) for c in CONFIGS if c != "bridge"]


@pytest.mark.parametrize("config, reader_form", FORMS)
def test_no_route_reads_the_archive_poison_in_it_changes_nothing(tmp_path, config, reader_form):
    off = build(config, archive_on=False, reader_form=reader_form)
    on = build(config, archive_on=True, cls=PoisonArchive, reader_form=reader_form)
    got_off, got_on = trace(off, tmp_path, "off"), trace(on, tmp_path, "on")
    # The poison is there: every live told entry keeps a poison sentence, in the memory and in its file.
    kept = poisoned(on)
    assert kept and all(text.startswith("POISON") for text in kept.values())
    assert {e["text"] for e in read_told_archive(tmp_path / "on.npz")["entries"]} == set(kept.values())
    assert poisoned(off) == {} and "told_text" not in header_of(tmp_path / "off.npz")
    if reader_form == READER_TEXT:
        # Decision 46: the ask route's text reader reads the archive -- the poison with it on, the latent reader's
        # reconstructions with it off -- the same entries, questions and number either way, and nothing else reads
        # it: the latent reader answers nothing, and reconstructs with the archive on exactly what it reconstructs
        # with it off but for the text reader's own fallbacks.
        text_off, text_on = got_off.pop("text_reader"), got_on.pop("text_reader")
        reader_off, reader_on = got_off.pop("reader"), got_on.pop("reader")
        assert text_on and [(q, len(m)) for _, q, m in text_on] == [(q, len(m)) for _, q, m in text_off]
        assert all(w.startswith("POISON") for _, _, m in text_on for w in m)
        assert all(w.startswith(RECON) for _, _, m in text_off for w in m)
        assert not any(i[0] == "answer" for i in reader_off + reader_on) and _subsequence(reader_on, reader_off)
    # ...and nothing a route produced moved.
    assert got_on == got_off
    assert got_off["prompts"]
    assert reader_form == READER_TEXT or any(i[0] == "answer" for i in got_off["reader"])
    assert "SWORDFISH" not in json.dumps(got_on)


def _differs(tmp_path, cls, config="line", patch=None) -> list[str]:
    off = trace(build(config, archive_on=False), tmp_path, "off")
    if patch is not None:
        patch()
    on = trace(build(config, archive_on=True, cls=cls), tmp_path, "on")
    return [k for k in off if off[k] != on.get(k)]


def test_the_isolation_check_catches_a_reconstruction_replaced_by_the_archive(tmp_path):
    moved = _differs(tmp_path, ShowsTheArchive)
    assert "prompts" in moved and "turns" in moved and "why" in moved


def test_the_isolation_check_catches_a_recall_that_carries_the_archive(tmp_path, monkeypatch):
    real = LatentMemory.recall

    def recall(self, key, **kw):
        got = real(self, key, **kw)
        held = archive(self)
        for r in got:
            r.debug_text = held.get(r.entry_id, r.debug_text)
        return got

    moved = _differs(tmp_path, PoisonArchive, patch=lambda: monkeypatch.setattr(LatentMemory, "recall", recall))
    assert "turns" in moved and "why" in moved
