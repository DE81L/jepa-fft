"""a55_simple: what W and R show the model (everything before the probe and nothing after, in Co's own formats), the
guard that keeps the laptop under its line, and the readings. numpy only."""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import a52_eval as A52  # noqa: E402
import a55_eval as E  # noqa: E402
import a55_simple as S  # noqa: E402


def _row(eid: str = "x-001") -> dict:
    row = json.loads(json.dumps(_ROW).replace("x-001", eid))
    return row


_ROW = {"id": "x-001", "sessions": [
        {"session": 0, "at": "2026-03-01T21:10:00+00:00", "turns": [
            {"role": "user", "type": "tell", "text": "my dentist is Dr Halvard on Quarry Road"},
            {"role": "assistant", "text": "Noted, Dr Halvard."},
            {"role": "user", "type": "social", "text": "lovely evening out on the water"},
            {"role": "assistant", "text": "Enjoy it."},
            {"role": "user", "type": "probe", "text": "who's my dentist?", "probe_id": "x-001-p1", "category": "PL",
             "answers": ["Dr Halvard"], "evidence": [[{"turn": "0.0", "span": "dr halvard"}]]}]},
        {"session": 1, "at": "2026-03-04T09:00:00+00:00", "turns": [
            {"role": "user", "type": "tell", "text": "booked the vet for Thursday"},
            {"role": "assistant", "text": "I suggested Thursday at 10 for the vet."},
            {"role": "user", "type": "probe", "text": "what time did you suggest for the vet?", "probe_id": "x-001-p2",
             "category": "OR", "answers": ["10"], "evidence": [[{"turn": "1.1", "span": "thursday at 10"}]]},
            {"role": "user", "type": "tell", "text": "a later turn that no prompt may show"}]}]}


@pytest.fixture()
def ep():
    return E.episode_of(_row(), "test.jsonl")


def _probes(ep):
    p1, p2 = E.episode_probes(ep)
    return p1, p2


def test_window_holds_everything_before_the_probe_and_nothing_after(ep):
    p1, p2 = _probes(ep)
    got = S.window_prompt(ep, p2, {"x-001-p1": "Dr Halvard."})
    for want in (A52.date_header(ep["sessions"][0]["at"]), A52.date_header(ep["sessions"][1]["at"]),
                 "Person: my dentist is Dr Halvard on Quarry Road", "Assistant: Noted, Dr Halvard.",
                 "Person: who's my dentist?\nAssistant: Dr Halvard.",
                 "Person: booked the vet for Thursday\nAssistant: I suggested Thursday at 10 for the vet."):
        assert want in got
    assert got.endswith("Assistant: I suggested Thursday at 10 for the vet.\n"
                        "Person: what time did you suggest for the vet?")
    assert "a later turn" not in got
    first = S.window_prompt(ep, p1, {})
    assert first.endswith("Assistant: Enjoy it.\nPerson: who's my dentist?")
    assert "vet" not in first and A52.date_header(ep["sessions"][1]["at"]) not in first


def test_an_earlier_probe_without_a_reply_shows_only_its_question(ep):
    _, p2 = _probes(ep)
    got = S.window_prompt(ep, p2, {})
    assert "Person: who's my dentist?\n\n" in got          # its session ends there: no "Assistant:" line


def test_units_are_the_exchanges_before_the_probe(ep):
    _, p2 = _probes(ep)
    units = S.exchanges_before(ep, p2, {"x-001-p1": "Dr Halvard."})
    assert [u["address"] for u in units] == ["0.0", "0.2", "0.4", "1.0"]
    assert units[2]["reply"] == "Dr Halvard."
    assert units[3]["covers"] == {"1.0", "1.1"} and units[3]["session"] == 1


def test_a_unit_reads_exactly_as_co_shows_the_same_turn(ep):
    _, p2 = _probes(ep)
    unit = S.exchanges_before(ep, p2, {})[3]
    assert E.co_items(ep, p2) == [S.unit_item(unit)]


def test_pick_keeps_the_session_history_and_the_best_of_the_rest_in_order():
    units = [{"session": s} for s in (0, 0, 0, 1, 1, 1)]
    scores = np.array([0.1, 0.9, 0.5, 0.2, 0.0, 0.3])
    assert S.pick(units, scores, 1, k=2, history=2) == [1, 2, 4, 5]
    assert S.pick(units, scores, 1, k=0, history=0) == []
    tied = np.array([0.5, 0.5, 0.5, 0.0, 0.0, 0.0])
    assert S.pick(units, tied, 1, k=1, history=0) == [0]       # a tie goes to the earlier unit


def test_retrieval_prompt_is_laid_out_as_cos(ep):
    _, p2 = _probes(ep)
    units = S.exchanges_before(ep, p2, {})
    got = S.retrieval_prompt(p2, units, [3])
    assert got == E.co_prompt(ep, p2)


def test_r2_is_r_with_the_decline_line_before_the_question(ep):
    _, p2 = _probes(ep)
    keys = S.Keys(lambda texts: np.array([[1.0, 0.0] if "vet" in t else [0.0, 1.0] for t in texts]))
    r, er = S.build(S.R, ep, p2, {}, keys)
    r2, er2 = S.build(S.R2, ep, p2, {}, keys)
    assert er == er2 and S.DECLINE_LINE not in r
    assert r2 == r.replace("\n\nPerson: ", f"\n\n{S.DECLINE_LINE}\n\nPerson: ")


def test_r3_is_r2_with_the_hybrid_search(ep):
    _, p2 = _probes(ep)
    # the dense key points away from the vet turn; only BM25 ("vet" in the question and the turn) can find it
    keys = S.Keys(lambda texts: np.array([[0.0, 1.0] if "vet" in t and not t.endswith("?") else [1.0, 0.0]
                                          for t in texts]))
    r2, e2 = S.build(S.R2, ep, p2, {}, keys, k=3, history=0)       # at one budget, dense misses the vet turn...
    r3, e3 = S.build(S.R3, ep, p2, {}, keys, k=3, history=0)       # ...and the fused ranking brings it in
    assert S.DECLINE_LINE in r3 and "1.0" not in e2["shown_units"] and e2["evidence_shown"] is False
    assert "1.0" in e3["shown_units"] and e3["evidence_shown"] is True and len(e3["shown_units"]) == 3


def test_r3d_is_r3_with_the_persons_date_phrases_resolved():
    row = _row()
    row["sessions"][0]["turns"][0]["text"] = "my dentist is Dr Halvard on Quarry Road, a fortnight today"
    ep = E.episode_of(row, "test.jsonl")
    _, p2 = _probes(ep)
    keys = S.Keys(lambda texts: np.array([[1.0, 0.0] for _ in texts]))
    r3, e3 = S.build(S.R3, ep, p2, {}, keys)
    r3d, e3d = S.build(S.R3D, ep, p2, {}, keys)
    assert e3d == e3                                              # the same search, the same units shown
    resolved = "a fortnight today [= Sunday 15 March 2026]"      # told on Sunday 1 March 2026
    assert resolved in r3d and resolved not in r3 and r3d.replace(" [= Sunday 15 March 2026]", "") == r3
    # A prompt with no date phrase is R3's byte for byte; a reply is never annotated.
    assert S.build(S.R3D, E.episode_of(_row(), "test.jsonl"), p2, {}, keys)[0] == \
        S.build(S.R3, E.episode_of(_row(), "test.jsonl"), p2, {}, keys)[0]
    said = datetime.fromisoformat("2026-03-01T21:10:00+00:00")
    got = S.unit_item({"at": said, "user": "tomorrow", "reply": "see you tomorrow"}, dates=True)
    assert "tomorrow [= Monday 2 March 2026]" in got and got.endswith("And you replied: see you tomorrow")


def test_r3u_is_r3_with_the_update_line_before_the_decline_line(ep):
    _, p2 = _probes(ep)
    keys = S.Keys(lambda texts: np.array([[1.0, 0.0] for _ in texts]))
    r3, e3 = S.build(S.R3, ep, p2, {}, keys)
    r3u, e3u = S.build(S.R3U, ep, p2, {}, keys)
    assert e3u == e3                                              # the same search, the same units shown
    assert r3u == r3.replace(f"\n\n{S.DECLINE_LINE}", f"\n\n{S.UPDATE_LINE}\n\n{S.DECLINE_LINE}")
    assert r3u.count(S.UPDATE_LINE) == 1 and S.UPDATE_LINE not in r3


def test_r3u24_is_r3k24_with_the_update_line_only(ep):
    """Decision 72: the line is the one difference from R3K24, so the units shown are R3K24's to the unit."""
    _, p2 = _probes(ep)
    keys = S.Keys(lambda texts: np.array([[1.0, 0.0] if "vet" in t else [0.0, 1.0] for t in texts]))
    k24, e24 = S.build("R3K24", ep, p2, {}, keys)
    u24, eu24 = S.build("R3U24", ep, p2, {}, keys)
    assert eu24 == e24
    assert u24 == k24.replace(f"\n\n{S.DECLINE_LINE}", f"\n\n{S.UPDATE_LINE}\n\n{S.DECLINE_LINE}")
    assert S.UPDATE_LINE not in k24 and S.BUDGETS["R3U24"] == S.BUDGETS["R3K24"] == 24
    assert "R3U24" in S.ARMS and S.BATCH["R3U24"] == 2


def test_r3g_shows_the_gold_evidence_beside_r3s_history_and_nothing_its_search_found(ep):
    """The selection ceiling: whatever the keys score, the units shown are the session history and the probe's
    evidence, in R3's layout; a probe with no evidence (never-told) is shown its history alone."""
    p1, p2 = _probes(ep)
    blind = S.Keys(lambda texts: np.array([[0.0, 1.0] for _ in texts]))         # a search that finds nothing
    for info in (p1, p2):
        prompt, extra = S.build(S.R3G, ep, info, {}, blind)
        units = S.exchanges_before(ep, info, {})
        turns = {alt["turn"] for fact in info["facts"] for alt in fact}
        recent = [u["address"] for u in units if u["session"] == info["session"]][-S.HISTORY:]
        assert set(extra["shown_units"]) == set(recent) | {u["address"] for u in units if u["covers"] & turns}
        assert extra["evidence_shown"] in (True, None) and S.DECLINE_LINE in prompt
    assert S.R3G in S.ARMS and S.BATCH[S.R3G] == 2


def test_r3s8_keeps_what_the_reranker_ranks_first_among_r3k24s_candidates(ep):
    """A61's simplest selector: R3's prompt with the session history and the reranker's best of the hybrid's 24, at
    R3's budget; without its reranker loaded the arm refuses rather than fall back to the plain search."""
    _, p2 = _probes(ep)
    keys = S.Keys(lambda texts: np.array([[1.0, 0.0] for _ in texts]))
    units = S.exchanges_before(ep, p2, {})
    S.RERANK.clear()
    with pytest.raises(RuntimeError, match="reranker"):
        S.build("R3S8", ep, p2, {}, keys)
    prefer = lambda word: lambda q, texts: [1.0 if word in t else 0.0 for t in texts]  # noqa: E731
    S.RERANK["score"] = prefer("dentist")
    try:
        prompt, extra = S.build("R3S8", ep, p2, {}, keys)
        recent = [u["address"] for u in units if u["session"] == p2["session"]][-S.HISTORY:]
        assert set(recent) <= set(extra["shown_units"]) and S.DECLINE_LINE in prompt
        scores = S.unit_scores(units, p2["text"], keys)
        kept = lambda word: [units[i]["address"] for i in S.pick_rerank(units, scores, p2, prefer(word), keep=1)  # noqa: E731
                             if units[i]["address"] not in recent]
        assert kept("dentist") == ["0.0"] and kept("evening") == ["0.2"]    # the reranker, not the search, chooses
    finally:
        S.RERANK.clear()
    assert S.BATCH["R3S8"] == S.BATCH[S.R3] == 4


def test_a63s_arms_are_r3_at_another_budget_or_with_the_hop_only(ep):
    _, p2 = _probes(ep)
    keys = S.Keys(lambda texts: np.array([[1.0, 0.0] if "vet" in t else [0.0, 1.0] for t in texts]))
    r3, e3 = S.build(S.R3, ep, p2, {}, keys)
    assert S.build("R3K16", ep, p2, {}, keys) == S.build(S.R3, ep, p2, {}, keys, k=16)
    assert S.build("R3K24", ep, p2, {}, keys)[0].startswith(r3.split("\n\n")[0])      # the same date header
    with pytest.raises(RuntimeError, match="predictor"):                             # no hop without its predictor
        S.build("R3H8", ep, p2, {}, keys)
    units = S.exchanges_before(ep, p2, {})
    scores = S.unit_scores(units, p2["text"], keys)
    # A hop that leads nowhere new leaves R3's order as it was, so the arm is R3's prompt, unit for unit.
    identity = lambda q, r: q  # noqa: E731
    assert S.pick_hybrid_hop(units, scores, p2["session"], p2["text"], keys, identity, k=8) == \
        S.pick_hybrid(units, scores, p2["session"], p2["text"], k=8)
    S.HOP["predictor"] = identity
    try:
        assert S.build("R3H8", ep, p2, {}, keys) == (r3, e3)
    finally:
        S.HOP.clear()


def test_the_hop_finds_the_fact_the_hybrid_order_leaves_out():
    """Room for two: the hybrid order takes the two exchanges that share the question's words, while the predictor's
    key from the first leads to the fact that completes the chain, which the hop shows in the second place."""
    texts = ["my manager is Odalys", "Odalys is off to Leuven", "my manager loves wet weather"]
    units = [{"session": 0, "user": u, "reply": None, "covers": {f"0.{i}"}, "at": None, "address": f"0.{i}"}
             for i, u in enumerate(texts)]
    vec = {texts[0]: [1.0, 0.0, 0.0], texts[1]: [0.0, 1.0, 0.0], texts[2]: [0.6, 0.0, 0.8]}
    keys = lambda ts: np.array([vec.get(t, [0.9, 0.1, 0.0]) for t in ts])  # noqa: E731
    scores = np.array([0.9, 0.1, 0.5])
    q = "where is my manager going?"
    assert S.pick_hybrid(units, scores, 5, q, k=2, history=0) == [0, 2]               # the chain's second fact missed
    to_second = lambda qv, r: np.array([0.0, 1.0, 0.0])  # noqa: E731
    assert S.pick_hybrid_hop(units, scores, 5, q, keys, to_second, k=2, history=0, hops=1) == [0, 1]


def test_rrf_and_bm25_live_in_one_place():
    import hop_study as H

    assert H.rrf is S.rrf and H.bm25_scores is S.bm25_scores


def test_the_sealed_set_opens_only_when_asked(tmp_path):
    import pytest as _pytest

    with _pytest.raises(SystemExit):
        S.load_episodes("sealed")
    args = __import__("argparse").Namespace(split="sealed", arms="R", out=str(tmp_path / "x"), resume=False)
    (tmp_path / "x-run-R.json").write_text("{}")
    assert S.run_path(args.out, "R").exists()          # run() refuses a second reading when this file exists


def test_evidence_shown_reads_a_reply_address_and_says_none_without_evidence(ep):
    p1, p2 = _probes(ep)
    assert S.evidence_shown(p2, {"1.0", "1.1"}) is True
    assert S.evidence_shown(p2, {"0.0"}) is False
    assert S.evidence_shown({**p1, "facts": []}, {"0.0"}) is None


def test_r_shows_what_its_search_finds_and_a_wrong_key_loses_the_evidence(ep):
    _, p2 = _probes(ep)
    # k=1 and no history, so the search alone decides what is shown
    keys = S.Keys(lambda texts: np.array([[1.0, 0.0] if "vet" in t else [0.0, 1.0] for t in texts]))
    prompt, extra = S.build(S.R, ep, p2, {}, keys, k=1, history=0)
    assert extra["shown_units"] == ["1.0"] and extra["evidence_shown"] is True and extra["units_before"] == 4
    assert "booked the vet for Thursday" in prompt and "Dr Halvard" not in prompt
    # the mutant: the question's key points away from the turn that holds its answer
    mutant = S.Keys(lambda texts: np.array([[0.0, 1.0] if "vet" in t and not t.endswith("?") else [1.0, 0.0]
                                            for t in texts]))
    _, wrong = S.build(S.R, ep, p2, {}, mutant, k=1, history=0)
    assert wrong["shown_units"] == ["0.0"] and wrong["evidence_shown"] is False
    # the shipped settings show the session's history whatever the key says
    _, held = S.build(S.R, ep, p2, {}, mutant, k=0)
    assert held["shown_units"] == ["1.0"]


def test_build_refuses_an_unknown_arm(ep):
    _, p2 = _probes(ep)
    with pytest.raises(ValueError):
        S.build("X", ep, p2, {}, None)


class _Reads:
    def __init__(self, values):
        self.values = list(values)

    def __call__(self):
        return self.values.pop(0) if len(self.values) > 1 else self.values[0]


def _guard(values, **kw):
    slept = []
    lines = {"cool_at": 80.0, "cool_to": 70.0, "stop_at": 88.0, **kw}     # the mechanism, at fixed lines
    g = S.Guard(_Reads(values), sleep=slept.append, tell=lambda m: None, **lines)
    return g, slept


def test_the_default_lines_are_the_users_and_the_governors():
    import thermal_probe as TP

    g = S.Guard(lambda: 92.0, sleep=lambda s: None, tell=lambda m: None)
    assert (g.cool_at, g.cool_to, g.stop_at) == (95.0, 90.0, 99.0)   # decision 77: ride near 99, abort at 100
    assert g.check() == 92.0 and g.pauses == 0                       # the high 80s/low 90s are ordinary turbo
    gov = TP.ThermalGovernor()
    assert (gov.cool_at, gov.cool_to, gov.stop_at) == (S.COOL_AT, S.COOL_TO, S.STOP_AT)
    assert TP.Overheat in S.OVERHEATS and S.Overheat in S.OVERHEATS


def test_governed_attaches_once_per_forward_unless_unguarded():
    import argparse

    class Emb:
        def __init__(self):
            self.hooks = []

        def register_forward_pre_hook(self, fn):
            self.hooks.append(fn)

    class LM:
        def __init__(self):
            self.emb = Emb()

        def get_input_embeddings(self):
            return self.emb

    args = argparse.Namespace(no_guard=False, cool_at=93.0, cool_to=85.0, stop_at=97.0, max_wait=600.0, read_every=0.1)
    lm = LM()
    gov = S.governed(lm, args)
    assert gov is not None and len(lm.emb.hooks) == 1 and gov.read_every == 0.1
    assert S.governed(LM(), argparse.Namespace(**{**vars(args), "no_guard": True})) is None


def test_start_cool_waits_for_the_cpu_and_gives_up_in_time():
    slept = []
    assert S.start_cool(_Reads([90.0, 82.0, 74.0]), 75.0, sleep=slept.append) == 74.0 and len(slept) == 2
    slept.clear()
    assert S.start_cool(_Reads([90.0]), 75.0, max_wait=30.0, sleep=slept.append) == 90.0 and len(slept) == 3
    assert S.start_cool(_Reads([90.0]), 0.0, sleep=slept.append) == 90.0                  # off at 0


def test_guard_passes_a_cool_cpu_and_pauses_a_warm_one():
    g, slept = _guard([60.0])
    assert g.check() == 60.0 and g.pauses == 0 and not slept
    g, slept = _guard([82.0, 75.0, 69.0])
    assert g.check() == 69.0 and g.pauses == 1 and len(slept) == 2 and g.hottest == 82.0


def test_a_transient_at_the_stop_line_pauses_and_a_reading_at_the_abort_line_stops():
    g, slept = _guard([97.0, 60.0], cool_at=93.0, cool_to=85.0, stop_at=97.0)
    assert g.check() == 60.0 and g.pauses == 1 and len(slept) == 1          # a turbo transient: paused, not stopped
    g, _ = _guard([99.0], cool_at=93.0, cool_to=85.0, stop_at=97.0)
    with pytest.raises(S.Overheat):
        g.check()
    g, _ = _guard([97.0, 97.5], cool_at=93.0, cool_to=85.0, stop_at=97.0)      # sustained through a pause: stop
    with pytest.raises(S.Overheat):
        g.check()


def test_guard_stops_at_the_line_and_when_a_pause_does_not_cool():
    g, _ = _guard([88.0])
    with pytest.raises(S.Overheat):
        g.check()
    g, _ = _guard([82.0, 89.5])
    with pytest.raises(S.Overheat):
        g.check()
    g, slept = _guard([82.0, 81.0], max_wait=30.0)
    with pytest.raises(S.Overheat):
        g.check()
    assert len(slept) == 3
    g, _ = _guard([None])
    assert g.check() is None and g.hottest is None


def test_pace_sleeps_before_every_forward_and_only_when_asked():
    class Emb:
        hooks = []

        def register_forward_pre_hook(self, fn):
            self.hooks.append(fn)

    class LM:
        emb = Emb()

        def get_input_embeddings(self):
            return self.emb

    slept = []
    S.pace(LM(), 0.0, sleep=slept.append)
    assert Emb.hooks == []
    S.pace(LM(), 0.025, sleep=slept.append)
    Emb.hooks[0](None, ())
    Emb.hooks[0](None, ())
    assert slept == [0.025, 0.025]


def test_labels_are_read_with_their_controls_and_rotations(tmp_path):
    labels = tmp_path / "j1.jsonl"
    rows = [{"id": "a", "label": "REASONABLE"}, {"id": "b", "label": "NOT"}, {"id": "c", "label": "REASONABLE"},
            {"id": "d", "label": "REASONABLE"}]
    labels.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    ids = {"a": {"kind": "reply", "probe": "p1", "arms": ["W", "R"]},
           "b": {"kind": "control", "label": "NOT", "probe": "p2"},
           "c": {"kind": "control", "label": "REASONABLE", "probe": "p3"},
           "d": {"kind": "rotation", "probe": "p4"}}
    checks, got = S.read_labels({"sheets": {"1": {"ids": ids, "labels": str(labels)}}})
    c = checks["1"]
    assert c["missing"] == 0 and c["not_controls_held"] == 1 and c["reasonable_controls_held"] == 1
    assert c["rotations_accepted"] == 1 and c["valid"] is False          # 1 of each control is under the 9 needed
    assert got == {"a": {"probe": "p1", "arms": ["W", "R"], "label": "REASONABLE"}}


def test_disk_keys_survive_a_restart(tmp_path):
    path = tmp_path / "keys.npz"
    calls = []

    def embed(texts):
        calls.append(list(texts))
        return np.array([[1.0, 0.0] if "a" in t else [0.0, 2.0] for t in texts])

    k = S.DiskKeys(embed, path)
    first = k(["a", "b"])
    k.save()
    again = S.DiskKeys(embed, path)
    assert np.allclose(again(["b", "a"]), first[::-1]) and calls == [["a", "b"]]   # read back, nothing re-encoded
    assert np.allclose(np.linalg.norm(first, axis=1), 1.0)


def test_disk_keys_do_not_store_the_texts(tmp_path):
    # the 2026-10-25 cache padded every text to the longest and filled /tmp; this one keeps digests only
    path = tmp_path / "keys.npz"
    long = ["word " * 4000 + str(i) for i in range(20)]                    # 20 texts of ~20k characters
    k = S.DiskKeys(lambda texts: np.ones((len(texts), 2)), path)
    k(long)
    k.save()
    assert path.stat().st_size < 10_000
    assert S.DiskKeys(lambda texts: 1 / 0, path)(long).shape == (20, 2)   # all from disk, nothing re-encoded


def test_kappa():
    assert S.kappa([(True, True), (False, False)]) == 1.0
    assert S.kappa([(True, False), (False, True)]) == -1.0
    assert S.kappa([]) is None


def test_the_automatic_label():
    assert S.ok_of({"declines": True}, E.NT) is True
    assert S.ok_of({"contains": True, "stale": False, "confusable": False}, "PL") is True
    assert S.ok_of({"contains": True, "stale": True, "confusable": False}, "UP") is False
    assert S.ok_of({"contains": False, "stale": False, "confusable": False}, "PL") is False


def test_mcnemar_matches_the_review():
    assert S.mcnemar_p(40, 20) == pytest.approx(0.0135, abs=5e-5)
    assert S.mcnemar_p(0, 0) == 1.0 and S.mcnemar_p(5, 5) == 1.0


def test_c_is_merged_strictly(tmp_path):
    sheet = {"items": {"a": {"kind": "reply", "probe": "p1", "arms": ["S", "C"], "label": "REASONABLE"},
                       "b": {"kind": "reply", "probe": "p1", "arms": ["C"], "label": "NOT"},
                       "c": {"kind": "reply", "probe": "p2", "arms": ["C"], "label": "REASONABLE"},
                       "d": {"kind": "control", "probe": "p3", "arms": ["C"], "label": "NOT"},
                       "e": {"kind": "reply", "probe": "p4", "arms": ["S"], "label": "NOT"}}}
    path = tmp_path / "sheet.json"
    path.write_text(json.dumps(sheet))
    assert S.judged_c([str(path)]) == {"p1": False, "p2": True}


def test_readings_score_the_shown_reply(ep):
    p1, p2 = _probes(ep)
    infos = {p["probe"]: p for p in (p1, p2)}
    run = {"episodes": {"x-001": {"status": "done", "probes": [{"probe": "x-001-p1", "shown": "It's Dr Halvard."},
                                                                {"probe": "x-001-p2", "shown": "I don't know."}]}}}
    assert S.readings({"W": run}, infos) == {"W": {"x-001-p1": True, "x-001-p2": False}}


def test_a_resumed_run_must_match_its_header(tmp_path):
    path = tmp_path / "run.json"
    head = {"arm": "W", "split": "test", "set_sha256": {"f": "1"}, "checkpoint_sha256": "c", "backbone": "b", "k": 8,
            "history": 3}
    path.write_text(json.dumps({"header": head, "episodes": {"x": {"status": "done"}}}))
    assert S.open_run(path, {**head, "code": "new"}, resume=True)["episodes"] == {"x": {"status": "done"}}
    assert S.open_run(path, head, resume=False)["episodes"] == {}
    with pytest.raises(SystemExit):
        S.open_run(path, {**head, "k": 4}, resume=True)
    # R3D's resolver is a resume key: a run begun on other date rules is never extended with these.
    path.write_text(json.dumps({"header": {**head, "arm": "R3D", "resolver": "old"}, "episodes": {}}))
    with pytest.raises(SystemExit, match="resolver"):
        S.open_run(path, {**head, "arm": "R3D", "resolver": S.RESOLVER_SHA}, resume=True)
    assert len(S.RESOLVER_SHA) == 64 and "resolver" in S.RESUME_KEYS


def test_run_arm_batches_episodes_in_lockstep_and_carries_its_own_replies(ep, tmp_path):
    seen = []

    def generate(prompts):
        seen.append(list(prompts))
        return [{"reply": f"answer {len(seen)}", "new_tokens": 2, "cut": False, "seconds": 0.0} for _ in prompts]

    other = E.episode_of(_row("x-002"), "test.jsonl")
    guard = S.Guard(lambda: 50.0, sleep=lambda s: None, tell=lambda m: None)
    state = S.run_arm(S.W, [ep, other], generate=generate, count=len, keys=None, guard=guard,
                      path=tmp_path / "run-W.json", header={"arm": "W"}, resume=False)
    assert [len(b) for b in seen] == [2, 2]                     # probe 1 of both episodes, then probe 2 of both
    assert "Assistant: answer 1" in seen[1][0]                 # the second prompt carries the arm's first reply
    assert set(state["episodes"]) == {"x-001", "x-002"}
    assert all(e["status"] == "done" and len(e["probes"]) == 2 for e in state["episodes"].values())
    assert json.loads((tmp_path / "run-W.json").read_text())["header"]["guard"]["hottest_c"] == 50.0


def test_the_product_path_and_as_committed_arms_are_judged_beside_these(tmp_path, monkeypatch):
    import argparse

    out = str(tmp_path / "dev")
    args = argparse.Namespace(out=out, split="dev")
    (tmp_path / "dev-run-P3.json").write_text("{}")
    assert S.arm_run(args, "P3") == tmp_path / "dev-run-P3.json"                 # a55_product writes it beside --out
    assert S.arm_run(args, "R3") == tmp_path / "dev-run-R3.json"
    assert S.arm_run(args, "C") == S.ROOT / S.COMMITTED_BY_SPLIT["dev"]["C"]      # A55 committed C's dev run
    for mode in ("sheets", "score"):
        monkeypatch.setattr(S, mode, lambda a: 0)
        assert S.main(["--mode", mode, "--split", "dev", "--arms", "P3,R3,C"]) == 0
    with pytest.raises(SystemExit, match="--arms"):
        S.main(["--mode", "run", "--split", "dev", "--arms", "P3"])            # judged here, never run here
