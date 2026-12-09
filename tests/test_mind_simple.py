"""jepa.mind.simple, decision 63's ask route: its prompt is A55-simple's R3 prompt byte for byte, its search is R3's
hybrid, the store keeps every exchange and its words, and Mind.ask_many hands an ask to it and runs nothing else.
numpy only (the key and generate functions are stubs)."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import a55_eval as E  # noqa: E402
import a55_simple as S1  # noqa: E402
from jepa.mind import simple as M  # noqa: E402

_ROW = {"id": "x-001", "sessions": [
    {"session": 0, "at": "2026-03-01T21:10:00+00:00", "turns": [
        {"role": "user", "type": "tell", "text": "my dentist is Dr Halvard on Quarry Road"},
        {"role": "assistant", "text": "Noted, Dr Halvard."},
        {"role": "user", "type": "social", "text": "lovely evening out on the water"},
        {"role": "assistant", "text": "Enjoy it."}]},
    {"session": 1, "at": "2026-03-04T09:00:00+00:00", "turns": [
        {"role": "user", "type": "tell", "text": "booked the vet for Thursday"},
        {"role": "assistant", "text": "I suggested Thursday at 10 for the vet."},
        {"role": "user", "type": "probe", "text": "what time did you suggest for the vet?", "probe_id": "x-001-p1",
         "category": "OR", "answers": ["10"], "evidence": [[{"turn": "1.1", "span": "thursday at 10"}]]}]}]}


def _keys(texts):
    return np.array([[1.0, 0.0] if "vet" in t else [0.0, 1.0] for t in texts])


def _store_from(ep) -> M.ExchangeStore:
    st = M.ExchangeStore()
    for s in ep["sessions"]:
        st.session = s["pos"]
        for t in s["turns"]:
            if t["type"] != "probe":
                st.add(t["text"], t["reply"], at=s["at"])
    return st


def test_the_product_prompt_is_r3s_prompt_byte_for_byte():
    ep = E.episode_of(_ROW, "test.jsonl")
    (info,) = E.episode_probes(ep)
    r3, extra = S1.build(S1.R3, ep, info, {}, S1.Keys(_keys))
    st = _store_from(ep)
    st.session = info["session"]
    got, picked = M.SimpleAnswerer(st, _keys, generate=None).build(info["text"], now=datetime.fromisoformat(info["at"]))
    assert got == r3
    assert [str(i) for i in picked] == [str(i) for i in range(len(st.rows))]   # all four fit R3's budget


def test_with_dates_and_the_update_line_the_prompt_is_r3ds_and_r3us_byte_for_byte():
    row = json.loads(json.dumps(_ROW))
    row["sessions"][0]["turns"][0]["text"] = "my dentist is Dr Halvard on Quarry Road, a fortnight today"
    ep = E.episode_of(row, "test.jsonl")
    (info,) = E.episode_probes(ep)
    st = _store_from(ep)
    st.session = info["session"]
    now = datetime.fromisoformat(info["at"])
    for arm, kw in ((S1.R3D, {"dates": True}), (S1.R3U, {"update": True})):
        want, _ = S1.build(arm, ep, info, {}, S1.Keys(_keys))
        got, _ = M.SimpleAnswerer(st, _keys, None, **kw).build(info["text"], now=now)
        assert got == want, arm
    assert M.UPDATE_LINE == S1.UPDATE_LINE
    both, _ = M.SimpleAnswerer(st, _keys, None, dates=True, update=True).build(info["text"], now=now)
    assert "a fortnight today [= Sunday 15 March 2026]" in both and M.UPDATE_LINE in both
    # A seeded row keeps its words bare: its date is the file's last save, not the day they were said.
    seeded = M.ExchangeStore()
    seeded.seed({"entries": [{"text": "the dentist is a fortnight today", "retired": False}]},
                datetime(2026, 3, 1, tzinfo=timezone.utc))
    text, _ = M.SimpleAnswerer(seeded, _keys, None, dates=True).build("when is the dentist?")
    assert "the dentist is a fortnight today\n" in text + "\n" and "[=" not in text
    assert M.SimpleAnswerer(seeded, _keys, None, dates=True).notes("when is the dentist?") == \
        [f"Before {M.when(datetime(2026, 3, 1, tzinfo=timezone.utc))}: the dentist is a fortnight today"]


def test_the_hybrid_and_its_parts_are_r3s():
    assert M.DECLINE_LINE == S1.DECLINE_LINE and (M.K, M.HISTORY, M.RRF_C) == (S1.K, S1.HISTORY, S1.RRF_C)
    docs = [M.tokens("the cat sat"), M.tokens("Odalys flies to Leuven")]
    assert np.allclose(M.bm25_scores(docs, M.tokens("Odalys")), S1.bm25_scores(docs, S1.tokens("Odalys")))
    assert M.rrf([0, 1], [1, 2]) == S1.rrf([0, 1], [1, 2])


def test_a_reply_is_kept_as_r3_kept_its_own_answers():
    import a52_eval as A52

    for reply in ["**Dr Halvard**, on `Quarry Road`.", "<think>the vet</think>\n\n## At 10\nThursday.",
                  "[thinking]hm[/thinking] At 10.", "plain", "", "<think>ran out of budget", "before</think> after"]:
        assert M.plain_reply(reply) == A52.answer_text(reply)


def test_the_store_keeps_every_exchange_and_reads_back_its_words(tmp_path):
    path = tmp_path / "m.npz.exchanges.jsonl"
    st = M.ExchangeStore(path)
    assert st.session == 0
    at = datetime(2026, 10, 25, 9, 0, tzinfo=timezone.utc)
    st.add("my spare key's under the blue planter", "Got it.", at=at)
    st.add("a pasted line", None, at=at)
    st.save()
    again = M.ExchangeStore(path)
    assert [r["user"] for r in again.rows] == ["my spare key's under the blue planter", "a pasted line"]
    assert again.rows[0]["reply"] == "Got it." and again.rows[1]["reply"] is None and again.rows[0]["at"] == at
    assert again.session == 1                                   # a new process is a new session
    assert all(json.loads(line)["user"] for line in path.read_text().splitlines())


def _told_memory(path: Path):
    """A memory file told things before any exchange store, as the user's was at decision 64's move: two told
    sentences with the archive, one told without it, a pasted line, and one a later correction retired."""
    from jepa.mind.memory import LatentMemory, MemoryConfig
    from jepa.mind.types import Encoded

    def enc(i):
        return Encoded(np.eye(8, dtype=np.float32)[i], np.random.default_rng(i).normal(size=(2, 3)).astype(np.float16))

    mem = LatentMemory(8, encoder_id="stub/1", config=MemoryConfig(auto_sleep=False, consolidate_on_recall=False))
    mem.observe(enc(0), told_text="My sister is Anna.")
    mem.observe(enc(1), told_text="The padlock code is 7316.")
    mem.observe(enc(2))                                                         # told before the archive existed
    mem.observe(enc(3), source="paste:9", kept_text="Wifi: Quokka")             # a pasted line
    mem.observe(enc(4), told_text="I used to work at the bakery.")
    assert mem.retire(4)                                                        # superseded by a correction
    mem.save(path)
    return mem


def test_a_store_begun_beside_a_told_memory_starts_with_what_it_was_told(tmp_path):
    """Decision 64's migration. Without the seed, every question the route answers about what was told before the
    move is answered from an empty store (mutant: `seeded_store` without its seed -- the rows below are empty)."""
    import importlib.util
    from types import SimpleNamespace

    spec = importlib.util.spec_from_file_location("chat_seed", ROOT / "scripts" / "chat.py")
    chat = sys.modules["chat_seed"] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(chat)
    path = tmp_path / "m.npz"
    _told_memory(path)
    st = chat.seeded_store(SimpleNamespace(memory=str(path), quiet=True))
    # The archive's live, unretired sentences, by id; the archive-less, pasted and retired entries are not there.
    assert [r["user"] for r in st.rows] == ["My sister is Anna.", "The padlock code is 7316."]
    assert all(r["reply"] is None and r["before"] and r["session"] == -1 for r in st.rows) and st.session == 0
    mtime = datetime.fromtimestamp(path.stat().st_mtime).astimezone()
    assert all(r["at"] == mtime for r in st.rows)
    text, picked = M.SimpleAnswerer(st, _keys, None).build("what's the padlock code?", now=mtime)
    assert f"Before {M.when(mtime)}, the person told you: The padlock code is 7316." in text and picked == [0, 1]
    # Saved, it reads back as seeded, and a store that exists is never seeded again (a told turn is not doubled).
    st.add("My brother is Bo.", "Noted.", at=mtime)
    st.save()
    again = chat.seeded_store(SimpleNamespace(memory=str(path), quiet=True))
    assert [r["user"] for r in again.rows] == ["My sister is Anna.", "The padlock code is 7316.", "My brother is Bo."]
    assert again.rows[0]["before"] and "before" not in again.rows[2] and again.session == 1
    assert again.seed({"entries": [{"text": "x", "retired": False}]}, mtime) == 0
    # No memory file yet (every replay and demo): the store is as it was, and nothing is written.
    fresh = chat.seeded_store(SimpleNamespace(memory=str(tmp_path / "new.npz"), quiet=True))
    assert fresh.rows == [] and not (tmp_path / "new.npz.exchanges.jsonl").exists()


def test_an_undated_exchange_is_dated_in_the_minds_zone_never_utc():
    from jepa.mind.system import local_now

    st = M.ExchangeStore()
    st.add("my spare key's under the blue planter", None)
    assert st.rows[0]["at"].utcoffset() == local_now().utcoffset()
    chat = (ROOT / "scripts" / "chat.py").read_text(encoding="utf-8")
    assert chat.count("exchanges.add(") == chat.count("at=mind._now())")         # chat.py dates every exchange


def test_the_answer_is_what_generate_says_about_rs_prompt():
    st = M.ExchangeStore()
    st.add("booked the vet for Thursday", "I suggested Thursday at 10 for the vet.",
           at=datetime(2026, 3, 4, 9, 0, tzinfo=timezone.utc))
    seen = []

    def generate(prompts):
        seen.extend(prompts)
        return ["  At 10.  "]

    text, picked = M.SimpleAnswerer(st, _keys, generate).answer("what time for the vet?")
    assert text == "At 10." and picked == [0]
    assert seen and M.DECLINE_LINE in seen[0] and seen[0].endswith("Person: what time for the vet?")


def test_an_empty_store_still_asks_the_model_with_no_notes():
    text, picked = M.SimpleAnswerer(M.ExchangeStore(), _keys, lambda p: ["I don't know."]).answer("who is my dentist?")
    assert text == "I don't know." and picked == []


def test_mind_hands_an_ask_to_the_simple_route_and_runs_nothing_else():
    from jepa.mind.system import ASK, Mind

    class Fake:
        def answer(self, q, now=None):
            return f"simple says {q}", []

    mind = object.__new__(Mind)                      # no reader, no memory: anything else would fail
    mind.simple = Fake()
    mind.clock = lambda: datetime(2026, 10, 25, tzinfo=timezone.utc)
    (got,) = mind.ask_many(["where's my spare key?"])
    assert got.text == "simple says where's my spare key?" and got.answerer == M.SIMPLE and got.route == ASK
    assert got.said == got.text
