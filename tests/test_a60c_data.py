"""Tests for A60c's data path: `scripts/a60c_tokenizer.py` and the pre-tokenization stage of `scripts/a60c_pretrain.py`.

Held-out exclusion is tested three ways: the stream must match the census's row order or stop;
no row below 10,600 may pass; a later row that repeats a held-out id or text is dropped and
counted. On a machine that holds the census's cache (the VPS does), the held-out half is rebuilt
from it and checked against docs/log/a60a1.json for real.

The tokenizer tests need `tokenizers` (the .venv) and skip without it.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _script(name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


T = _script("a60c_tokenizer")
P = _script("a60c_pretrain")
C = T.census
N0 = T.FIRST_TRAIN_ROW


def _census_rows():
    return [{"id": f"r{i}", "text": f"census text {i}"} for i in range(N0)]


def _heldout(held_ids=("r3", "r7"), held_texts=("held out words",)):
    docs = [C.Doc(i, t) for i, t in zip(held_ids, held_texts * len(held_ids))]
    return T.HeldOutSet(docs=docs, fingerprint={"docs_sha256": "test"}, ids=frozenset(held_ids),
                        text_hashes=frozenset(C.text_hash(t) for t in held_texts),
                        census_ids=tuple(r["id"] for r in _census_rows()))


def _training(extra):
    return _census_rows() + [{"id": i, "text": t} for i, t in extra]


# ---- held-out exclusion ---------------------------------------------------------------------------------


def test_training_rows_start_after_10600_and_drop_held_out_ids_and_texts():
    held = _heldout()
    extra = [("a", "first training row"), ("r7", "a held-out id again"), ("b", "held out words"), ("c", ""),
             ("d", "last training row")]
    stats = T.new_stats()
    got = list(T.training_rows(held, stats, rows=_training(extra)))
    assert [(i, r) for i, r, _ in got] == [(N0, "a"), (N0 + 4, "d")]
    assert stats["dropped_heldout_id"] == 1 and stats["dropped_heldout_text"] == 1 and stats["dropped_empty"] == 1
    assert stats["min_row_idx"] == N0 and stats["rows_seen"] == 5 and stats["rows_kept"] == 2


def test_a_stream_out_of_the_census_order_is_refused():
    held = _heldout()
    rows = _training([("a", "x")])
    rows[5], rows[6] = rows[6], rows[5]
    with pytest.raises(T.StreamMisaligned, match="row 5"):
        list(T.training_rows(held, T.new_stats(), rows=rows))


def test_the_alignment_must_cover_every_excluded_row():
    with pytest.raises(ValueError):
        list(T.aligned_stream(iter([]), ["r0", "r1"], start=N0))


def test_a_row_below_10600_reaching_the_filter_is_an_error():
    with pytest.raises(AssertionError, match="A60a1"):
        list(T.clean_rows([(N0 - 1, "x", "text")], _heldout(), T.new_stats()))


def test_skip_through_resumes_without_recounting():
    held = _heldout()
    extra = [(f"t{k}", f"row {k}") for k in range(6)]
    stats = T.new_stats()
    got = list(T.training_rows(held, stats, rows=_training(extra), skip_through=N0 + 2))
    assert [i for i, _, _ in got] == [N0 + 3, N0 + 4, N0 + 5] and stats["rows_seen"] == 3


def test_a_held_out_set_unlike_a60a1_is_refused():
    ref = {"n_docs": 5370, "n_chars": 26183731, "n_bytes": 26295940, "docs_sha256": "588274e4"}
    T.check_fingerprint(dict(ref), ref)
    for k in ref:
        bad = dict(ref)
        bad[k] = bad[k] + (1 if isinstance(bad[k], int) else "x")
        with pytest.raises(T.HeldOutMismatch, match=k):
            T.check_fingerprint(bad, ref)


def test_the_held_out_half_rebuilt_here_is_a60a1s():
    """The real assertion, on the census's own cache (present on the VPS; the laptop fills it in its first job)."""
    cache = ROOT / "data" / "a60" / "fineweb_edu.jsonl"
    if not cache.is_file():
        pytest.skip("the census's FineWeb-Edu cache is not on this machine")
    ref = T.a60a1_reference(ROOT / "docs" / "log" / "a60a1.json")
    held = T.heldout_from_rows(C.read_fineweb_cache(cache), ref)
    assert held.fingerprint["n_docs"] == 5370 and len(held.census_ids) == N0
    assert {k: held.fingerprint[k] for k in T.HELDOUT_FIELDS} == ref["heldout"]
    # the mutant: a different split seed gives a different half, and is refused
    with pytest.raises(T.HeldOutMismatch):
        T.heldout_from_rows(C.read_fineweb_cache(cache), {**ref, "seed": ref["seed"] + 1})


# ---- the tokenizer's text sample --------------------------------------------------------------------------


def test_the_seeded_sample_is_stable_and_about_the_fraction():
    ids = [f"<urn:uuid:{k}>" for k in range(4000)]
    kept = [T.keep_for_tokenizer(0, i, 0.5) for i in ids]
    assert kept == [T.keep_for_tokenizer(0, i, 0.5) for i in ids]
    assert 0.45 < np.mean(kept) < 0.55
    assert kept != [T.keep_for_tokenizer(1, i, 0.5) for i in ids]
    assert not any(T.keep_for_tokenizer(0, i, 0.0) for i in ids) and all(T.keep_for_tokenizer(0, i, 1.0) for i in ids)


def test_text_collection_resumes_and_drops_a_cut_line(tmp_path):
    rows = [(N0 + k, f"id{k}", "x" * 100) for k in range(50)]

    def rows_from(skip):
        return [r for r in rows if skip is None or r[0] > skip]

    path = tmp_path / "text.jsonl"
    first = T.collect_text(rows_from, path, seed=0, frac=1.0, max_bytes=1000)
    assert first["rows_kept"] == 10 and first["last_row_idx"] == N0 + 9
    with path.open("a") as f:
        f.write('{"row_idx": 99999, "id": "cut", "te')  # a run that died mid-line
    again = T.collect_text(rows_from, path, seed=0, frac=1.0, max_bytes=2000)
    assert again["rows_kept"] == 20 and again["last_row_idx"] == N0 + 19
    assert [json.loads(line)["row_idx"] for line in path.read_text().splitlines()] == [N0 + k for k in range(20)]


# ---- the tokenizer ------------------------------------------------------------------------------------------


CORPUS = ("The pilot reads English. Numbers like 1234 and 2026 matter; so do prices of $3.50. " * 40
          + "def f(x):\n    return x + 1\n" * 20).split(". ")


def _tiny_tokenizer(vocab=320):
    pytest.importorskip("tokenizers")
    return T.train_bpe([CORPUS], vocab_size=vocab)


def test_tokenizer_training_smoke():
    tok = _tiny_tokenizer()
    info = T.check_tokenizer(tok, 320)
    assert info["specials"] == {"<|endoftext|>": 0, "<|im_start|>": 1, "<|im_end|>": 2}
    assert info["n_merges"] == 320 - 3 - 256
    for text in ("The pilot reads English.", "Цена 1234 ₽, 价格 ¥56, السعر", "tab\tand\nnewline  "):
        ids = T.encode_ids(tok, [text])[0]
        assert tok.decode(ids, skip_special_tokens=False) == text
    digits = [tok.id_to_token(i) for i in T.encode_ids(tok, ["2026"])[0]]
    assert digits == ["2", "0", "2", "6"]  # digits are split one by one
    assert T.roundtrip_failures(tok, ["a b c", "ünïcödé"]) == 0
    r = T.bytes_per_token(tok, ["The pilot reads English."])
    assert r["bytes_per_token"] > 1.0
    with pytest.raises(AssertionError):
        T.check_tokenizer(tok, 321)


# ---- pre-tokenization -------------------------------------------------------------------------------------


def _train_extra(n):
    return [(f"t{k}", f"Training row {k} says {k * 7} things about English text.") for k in range(n)]


def test_pretokenize_writes_eot_and_ids_per_row_and_resumes_exactly(tmp_path):
    tok = _tiny_tokenizer()
    held = _heldout()
    extra = _train_extra(60) + [("r3", "a held-out id in the stream")]
    straight = P.pretokenize(tok, "sha", tmp_path / "a", held, target_tokens=10 ** 9, shard_tokens=300, batch_rows=7,
                             rows=_training(extra))
    assert straight["complete"] and straight["stream_ended_early"] and len(straight["shards"]) > 2
    assert straight["stats"]["dropped_heldout_id"] == 1 and straight["stats"]["rows_kept"] == 60
    toks = np.concatenate([np.fromfile(tmp_path / "a" / s["file"], dtype="<u2") for s in straight["shards"]])
    want = []
    for _, text in _train_extra(60):
        want += [0] + T.encode_ids(tok, [text])[0]
    assert toks.tolist() == want and straight["tokens"] == len(want)
    assert min(s["first_row_idx"] for s in straight["shards"]) == N0

    class Network(Exception):
        pass

    def dies_after(rows, n):
        for k, r in enumerate(rows):
            if k == n:
                raise Network
            yield r

    with pytest.raises(Network):
        P.pretokenize(tok, "sha", tmp_path / "b", held, target_tokens=10 ** 9, shard_tokens=300, batch_rows=7,
                      rows=dies_after(_training(extra), N0 + 30))
    partial = json.loads((tmp_path / "b" / "manifest.json").read_text())
    assert 0 < len(partial["shards"]) < len(straight["shards"]) and not partial["complete"]
    resumed = P.pretokenize(tok, "sha", tmp_path / "b", held, target_tokens=10 ** 9, shard_tokens=300, batch_rows=7,
                            rows=_training(extra))
    assert [s["sha256"] for s in resumed["shards"]] == [s["sha256"] for s in straight["shards"]]
    assert resumed["stats"] == straight["stats"]
    again = P.pretokenize(tok, "sha", tmp_path / "b", held, target_tokens=10, shard_tokens=300, rows=[])
    assert again["shards"] == resumed["shards"]  # complete: nothing is read again
    P.check_manifest(resumed, tok_sha="sha", heldout_sha="test", shard_dir=tmp_path / "b", verify_hash=True)
    with pytest.raises(SystemExit, match="another tokenizer"):
        P.check_manifest(resumed, tok_sha="other", heldout_sha="test", shard_dir=tmp_path / "b")
    with pytest.raises(SystemExit):
        P.pretokenize(tok, "other-sha", tmp_path / "b", held, target_tokens=10, shard_tokens=300, rows=[])


def test_shards_holding_a_row_below_10600_cannot_be_trained_on(tmp_path):
    (tmp_path / "train_0000.bin").write_bytes(b"\x00\x00" * 4)
    m = {"complete": True, "tokenizer_sha256": "sha", "heldout_sha256": "h", "first_row": N0,
         "stats": {"min_row_idx": N0}, "shards": [{"file": "train_0000.bin", "tokens": 4, "first_row_idx": N0, "sha256": ""}]}
    P.check_manifest(m, tok_sha="sha", heldout_sha="h", shard_dir=tmp_path)
    for bad in ({"shards": [{**m["shards"][0], "first_row_idx": N0 - 1}]}, {"stats": {"min_row_idx": 5}},
                {"complete": False}, {"heldout_sha256": "other"}):
        with pytest.raises(SystemExit):
            P.check_manifest({**m, **bad}, tok_sha="sha", heldout_sha="h", shard_dir=tmp_path)
    (tmp_path / "train_0000.bin").write_bytes(b"\x00\x00" * 3)  # a shard cut short on disk
    with pytest.raises(SystemExit, match="wrong size"):
        P.check_manifest(m, tok_sha="sha", heldout_sha="h", shard_dir=tmp_path)


def test_pretokenize_stops_at_the_target(tmp_path):
    tok = _tiny_tokenizer()
    m = P.pretokenize(tok, "sha", tmp_path, _heldout(), target_tokens=200, shard_tokens=10 ** 6, batch_rows=5,
                      rows=_training(_train_extra(200)))
    assert m["complete"] and not m["stream_ended_early"] and 200 <= m["tokens"] < 400
    assert m["next_row_after"] < N0 + 199
