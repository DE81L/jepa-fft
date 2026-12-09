"""`scripts/codemem_gen.py`: the floor prompt carries the request but none of the told facts, the ceiling prompt adds
the facts the probe rests on, an NT probe's ceiling equals its floor (nothing to hand over), code is pulled out of a
fenced reply, and the prompt rows for codegen cover every (probe, arm) with a unique task_id. The memory arms: a
prompt is R3's to the letter, the project's own store is shown whole, the pooled one is selected from, the foreign
one is the next project's, gold shows the probe's own entries in the order said, and pinned picks are refused for
another set. Torch-free (a hashed bag of words stands in for the product's key), no network."""
from __future__ import annotations

import json
import re
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import a55_simple as R3  # noqa: E402
import codemem_set as C  # noqa: E402
import codemem_gen as G  # noqa: E402

BATCH1 = str(ROOT / "configs" / "codemem-episodes-batch1.json")      # six projects: more told entries than R3's k
ALL4 = ",".join(str(ROOT / "configs" / f"codemem-episodes-batch{i}.json") for i in (1, 2, 3, 4))


@pytest.fixture
def committed(monkeypatch):
    """The search code as if committed, so picks written here are not refused for this tree's own edits."""
    monkeypatch.setattr(G, "code_state", lambda: {"head": "test", "dirty": False})


def bow_keys():
    """A stand-in for the product's key: a hashed bag of words, so R3's search runs here without the encoder."""
    def embed(texts):
        out = np.zeros((len(texts), 256))
        for r, t in enumerate(texts):
            for w in re.findall(r"[a-z0-9]+", t.lower()):
                out[r, zlib.crc32(w.encode()) % 256] += 1.0
        return out
    return R3.Keys(embed)


def _told_by_id(cm):
    return {t.id: t for ep in cm.episodes for t in ep.told}


def test_floor_prompt_carries_the_request_but_no_told_fact():
    cm = C.build(0)
    told = _told_by_id(cm)
    conv = next(p for p in cm.probes() if p.cell == "CONV")
    floor = G.prompt_for(conv, told, "floor")
    assert conv.request in floor
    assert all(told[i].text not in floor for i in conv.told_ids)        # empty memory: the fact is absent


def test_ceiling_prompt_adds_the_facts_the_probe_rests_on():
    cm = C.build(0)
    told = _told_by_id(cm)
    conv = next(p for p in cm.probes() if p.cell == "CONV")
    ceil = G.prompt_for(conv, told, "ceiling")
    assert conv.request in ceil
    assert all(told[i].text in ceil for i in conv.told_ids)             # gold retrieval: the facts are handed over


def test_nt_ceiling_equals_floor_because_there_is_nothing_to_hand_over():
    cm = C.build(0)
    told = _told_by_id(cm)
    nt = next(p for p in cm.probes() if p.cell == "NT")
    assert G.prompt_for(nt, told, "ceiling") == G.prompt_for(nt, told, "floor")


def test_extract_code_prefers_a_fenced_block_then_falls_back_to_raw():
    assert G.extract_code("blah\n```python\ndef f():\n    pass\n```\ntail") == "def f():\n    pass"
    assert G.extract_code("def g():\n    return 1") == "def g():\n    return 1"


def test_strict_extract_code_runs_an_unclosed_fence_to_the_reply_end_and_changes_nothing_else():
    cut = "Thus the function:\n\n```python\nimport pickle\n\ndef f(x):\n    return pickle.dumps(x)"
    assert G.extract_code(cut) == cut                                  # the committed rule: the whole reply, prose too
    assert G.extract_code(cut, strict=True) == "import pickle\n\ndef f(x):\n    return pickle.dumps(x)"
    for text in ("blah\n```python\ndef f():\n    pass\n```\ntail\n```python\nx = 1", "def g():\n    return 1",
                 "a\n```py\nA\n```\nb\n```\nB\n```"):
        assert G.extract_code(text, strict=True) == G.extract_code(text)          # a closed fence or none: the same


def test_extract_code_reads_the_answer_never_the_thinking():
    think = "<think>\nThe notes say brinescan_.\n```python\ndef brinescan_level():\n    pass\n```\n</think>\n\n"
    assert G.extract_code(think + "```python\ndef right():\n    pass\n```") == "def right():\n    pass"
    assert G.extract_code(think + "The notes do not say, so I don't know.") == "The notes do not say, so I don't know."
    assert G.extract_code("<think>\ndef brinescan_level(): the budget ran out mid-thought") == ""


def test_prompt_rows_cover_every_probe_and_arm_with_unique_task_ids():
    cm = C.build(0)
    rows = G.prompt_rows(cm)
    assert len(rows) == len(cm.probes()) * len(G.ARMS)
    assert len({r["task_id"] for r in rows}) == len(rows)               # unique
    for r in rows:
        assert r["task_id"] == f"{r['probe_id']}:{r['arm']}"
        assert r["arm"] in G.ARMS and r["prompt"] and r["prompt_sha256"] == G.sha256(r["prompt"])
    # a told cell's ceiling row carries the fact; its floor row does not
    told = _told_by_id(cm)
    conv = next(p for p in cm.probes() if p.cell == "CONV")
    by = {(r["probe_id"], r["arm"]): r["prompt"] for r in rows}
    fact = told[conv.told_ids[0]].text
    assert fact in by[(conv.probe_id, "ceiling")] and fact not in by[(conv.probe_id, "floor")]


def test_write_prompts_is_deterministic_jsonl(tmp_path):
    cm = C.build(0)
    out = tmp_path / "p.jsonl"
    n = G.write_prompts(cm, out)
    lines = out.read_text().splitlines()
    assert n == len(lines) == len(cm.probes()) * len(G.ARMS)
    first = [json.loads(ln) for ln in lines]
    G.write_prompts(cm, out)
    assert [json.loads(ln) for ln in out.read_text().splitlines()] == first    # byte-stable


def test_the_embedding_model_loads_only_inside_a_memory_capped_scope(tmp_path, monkeypatch):
    proc = tmp_path / "cgroup"
    proc.write_text("0::/user.slice/app.slice/tmux.scope\n")
    for rel, limit in (("user.slice", "max"), ("user.slice/app.slice", "max"), ("user.slice/app.slice/tmux.scope", "max")):
        (tmp_path / "fs" / rel).mkdir(parents=True, exist_ok=True)
        (tmp_path / "fs" / rel / "memory.max").write_text(limit + "\n")
    assert not G.memory_capped(proc, tmp_path / "fs")                     # a bare tmux pane: no limit anywhere
    (tmp_path / "fs" / "user.slice/app.slice/memory.max").write_text("2147483648\n")
    assert G.memory_capped(proc, tmp_path / "fs")                         # an ancestor's limit holds it
    monkeypatch.setattr(G, "memory_capped", lambda: False)
    monkeypatch.setattr(G, "total_ram", lambda: 6 << 30)                   # the VPS: under 8 GB
    with pytest.raises(SystemExit, match="MemoryMax=2G"):
        G.cpu_keys()                                                       # refused before torch is imported
    monkeypatch.setattr(G, "total_ram", lambda: 16 << 30)                  # the laptop: roomy enough uncapped
    assert G.keys_allowed()


def test_total_ram_reads_memtotal_and_an_unreadable_size_counts_as_small(tmp_path):
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:       16303556 kB\nMemFree:  1 kB\n")
    assert G.total_ram(meminfo) == 16303556 * 1024
    assert G.total_ram(tmp_path / "absent") == 0
    meminfo.write_text("MemTotal: lots\n")
    assert G.total_ram(meminfo) == 0


def test_cli_write_prompts(tmp_path):
    out = tmp_path / "p.jsonl"
    assert G.main(["--write-prompts", "--out", str(out)]) == 0
    assert len(out.read_text().splitlines()) == len(C.build(0).probes()) * len(G.ARMS)


def test_a_memory_prompt_is_r3s_with_the_floors_request_as_the_persons_line():
    cm = C.build(0, BATCH1)
    told = _told_by_id(cm)
    rows = {(r["probe_id"], r["arm"]): r for r in G.prompt_rows(cm, G.ALL_ARMS, G.picks_for(cm, bow_keys()))}
    p = next(p for p in cm.probes() if p.cell == "CONV")
    row = rows[(p.probe_id, G.MEMORY)]
    units = [G.unit(told[i]) for i in row["shown"]]
    info = {"at": G.day(G.fresh_session(cm)).isoformat(), "text": G.prompt_for(p, told, "floor")}
    assert row["prompt"] == R3.retrieval_prompt(info, units, list(range(len(units))), decline=True)
    assert row["prompt"].startswith("[Thursday 5 March 2026, 10:00]\n\nThe person told you on Monday 2 March 2026")
    assert row["prompt"].endswith(f"{R3.DECLINE_LINE}\n\nPerson: {G.prompt_for(p, told, 'floor')}")
    assert all(f": {told[i].text}\n" in row["prompt"] for i in row["shown"])


def test_memory_shows_the_whole_project_pooled_selects_and_foreign_is_the_partners():
    cm = C.build(0, BATCH1)
    picks = G.picks_for(cm, bow_keys())
    eps = cm.episodes
    for i, ep in enumerate(eps):
        other = {t.id for t in eps[G.partner(cm, i)].told}
        for p in ep.probes:
            got = picks[p.probe_id]
            assert sorted(got[G.MEMORY]) == sorted(t.id for t in ep.told)   # five entries, under R3's k: all shown
            assert set(got[G.FOREIGN]) == other                             # another project's facts, every one
            assert len(got[G.POOLED]) == R3.K                               # the pooled store is selected from
    pooled = G.store(cm, 0, G.POOLED)
    order, sessions = [u["address"] for u in pooled], [u["session"] for u in pooled]
    assert len(order) == sum(len(ep.told) for ep in eps) and sessions == sorted(sessions)   # every entry, by day
    for p in cm.probes():
        at = [order.index(x) for x in picks[p.probe_id][G.POOLED]]
        assert at == sorted(at)                                             # shown in the order said, as R3 shows


def test_the_foreign_partner_invents_none_of_the_projects_identifiers():
    cm = C.build(0, ALL4)
    eps = cm.episodes
    for i, ep in enumerate(eps):
        j = G.partner(cm, i)
        assert j != i and not G.coined(ep) & G.coined(eps[j])
    shares = [i for i in range(len(eps)) if G.coined(eps[i]) & G.coined(eps[(i + 1) % len(eps)])]
    assert shares and all(G.partner(cm, i) != (i + 1) % len(eps) for i in shares)   # e.g. two projects' `hub`
    with pytest.raises(ValueError, match="no foreign partner"):
        G.partner(C.CodeMemSet(0, eps[:1]), 0)


def test_upd_needs_only_its_correction_shown():
    cm = C.build(0, BATCH1)
    told = _told_by_id(cm)
    upd = next(p for p in cm.probes() if p.cell == "UPD")
    (new,) = G.needed(upd, told)
    assert told[new].session == max(told[i].session for i in upd.told_ids) and "Correction" in told[new].text
    conv = next(p for p in cm.probes() if p.cell == "CONV")
    assert G.needed(conv, told) == set(conv.told_ids)


def test_gold_shows_the_probes_own_told_entries_in_the_order_said():
    cm = C.build(0, BATCH1)
    told = _told_by_id(cm)
    rows = {(r["probe_id"], r["arm"]): r for r in G.prompt_rows(cm, [G.GOLD])}      # gold needs no search
    upd = next(p for p in cm.probes() if p.cell == "UPD")
    got = rows[(upd.probe_id, G.GOLD)]
    assert sorted(got["shown"]) == sorted(upd.told_ids)
    stale, new = (told[i] for i in got["shown"])
    assert stale.session < new.session and got["prompt"].index(stale.text) < got["prompt"].index(new.text)
    nt = rows[(next(p for p in cm.probes() if p.cell == "NT").probe_id, G.GOLD)]
    assert nt["shown"] == [] and "The person told you" not in nt["prompt"] and R3.DECLINE_LINE in nt["prompt"]


def test_picks_are_pinned_with_their_set_and_refused_for_another(tmp_path, committed, monkeypatch):
    cm = C.build(0, BATCH1)
    path = tmp_path / "picks.json"
    obj = G.write_picks(cm, path, bow_keys(), keys_from="bow")
    assert G.load_picks(path, cm, keys_from="bow") == obj["picks"] == G.picks_for(cm, bow_keys())
    read = obj["reading"]
    assert read[G.MEMORY]["told"]["gold_shown"] == read[G.GOLD]["told"]["gold_shown"] == 1.0
    assert read[G.FOREIGN]["told"]["gold_shown"] == 0.0 and read[G.FOREIGN]["told"]["other_project"] == 5.0
    assert read[G.POOLED]["told"]["other_project"] >= R3.K - 5                # the pooled store mixes projects
    assert read[G.MEMORY]["NT"]["gold_shown"] is None
    with pytest.raises(SystemExit, match="another set"):
        G.load_picks(path, C.build(0), keys_from="bow")
    with pytest.raises(SystemExit, match="not 'BAAI"):                       # a stand-in key never passes as R3's
        G.load_picks(path, cm)
    good = path.read_text()
    bad = json.loads(good)
    bad["search"]["k"] = 16
    path.write_text(json.dumps(bad))
    with pytest.raises(SystemExit, match="other search settings"):
        G.load_picks(path, cm, keys_from="bow")
    monkeypatch.setattr(G, "code_state", lambda: {"head": "test", "dirty": True})
    G.write_picks(cm, path, bow_keys(), keys_from="bow")
    with pytest.raises(SystemExit, match="not yet committed"):
        G.load_picks(path, cm, keys_from="bow")
    with pytest.raises(ValueError, match="pinned picks"):
        G.prompt_rows(cm, [G.MEMORY])


def test_cli_writes_every_arm_from_the_pinned_picks(tmp_path, committed):
    cm = C.build(0, BATCH1)
    picks = tmp_path / "picks.json"
    G.write_picks(cm, picks, bow_keys(), keys_from=G.KEYS)        # the CLI reads only R3's key; a stand-in made these
    out = tmp_path / "p.jsonl"
    assert G.main(["--write-prompts", "--episodes", BATCH1, "--arms", ",".join(G.ALL_ARMS), "--picks", str(picks),
                   "--out", str(out)]) == 0
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == len({r["task_id"] for r in rows}) == len(cm.probes()) * len(G.ALL_ARMS)
    assert all(("shown" in r) == (r["arm"] in G.MEMORY_ARMS) for r in rows)
    with pytest.raises(SystemExit):
        G.main(["--write-prompts", "--arms", "memory,bogus", "--out", str(out)])
    with pytest.raises(SystemExit, match="no picks"):
        G.main(["--write-prompts", "--episodes", BATCH1, "--arms", "memory", "--picks", str(tmp_path / "none.json"),
                "--out", str(out)])
