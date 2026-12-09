"""Tests for `scripts/a60_vocab_census.py` (row A60a1): merge closure, split, metrics, floor, go rule.

Most tests use numpy only, on a hand-made byte-level fixture, so they run on the system interpreter.

`bpe` below is a small pure-Python encoder. It shows what the closure is for. Merges kept for a closed
set reproduce every word whose tokens are all kept. Merges kept for the same seen ids without the
closure lose the word "abcd".

Mutant checks of the controls:
- an unclosed set is refused;
- a floor as good as the census voids it through mutant 1;
- a reproduction check run on merges in the wrong order counts mismatches.

The tests that need the real tokenizer skip when `tokenizers` is missing or Qwen3's tokenizer.json
is not in the local cache.
"""

from __future__ import annotations

import importlib.util
import itertools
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


M = _script("a60_vocab_census")

# A byte-level vocabulary in miniature. The bytes are a, b, c, d and "Ġ" (a space). Merges are listed
# in rank order, and each builds the next id. Id 11 is an added token.
VOCAB = {"a": 0, "b": 1, "c": 2, "d": 3, "Ġ": 4, "ab": 5, "abc": 6, "cd": 7, "abcd": 8, "bc": 9, "Ġa": 10}
MERGES = [("a", "b"), ("ab", "c"), ("c", "d"), ("abc", "d"), ("b", "c"), ("Ġ", "a")]
BASE = {0, 1, 2, 3, 4}
ADDED = {11}
ALWAYS = BASE | ADDED
PARENTS = M.merge_parents(VOCAB, MERGES)
ID_TOKEN = {i: t for t, i in VOCAB.items()}


def bpe(word: str, merges) -> list[str]:
    """Encode one pre-tokenized word as tokenizers' BPE does: at each step merge the leftmost occurrence of the best-ranked pair."""
    rank = {tuple(m): r for r, m in enumerate(merges)}
    syms = list(word)
    while True:
        pairs = [(rank[(syms[i], syms[i + 1])], i) for i in range(len(syms) - 1) if (syms[i], syms[i + 1]) in rank]
        if not pairs:
            return syms
        _, i = min(pairs)
        syms[i:i + 2] = [syms[i] + syms[i + 1]]


def trim(merges, kept: set[int]):
    """The merges a trimmed tokenizer keeps: those whose result is kept."""
    return [(a, b) for a, b in merges if VOCAB[a + b] in kept]


def words(alphabet: str = "abcdĠ", max_len: int = 5):
    for n in range(1, max_len + 1):
        for w in itertools.product(alphabet, repeat=n):
            yield "".join(w)


# ---- merges and the closure ---------------------------------------------------------------------


def test_parse_merges_reads_both_formats_and_refuses_anything_else():
    assert M.parse_merges(["a b", ["ab", "c"], ("c", "d")]) == [("a", "b"), ("ab", "c"), ("c", "d")]
    for bad in (["abc"], [["a"]], [5], ["a b c"], [["a", ""]]):
        with pytest.raises(ValueError):
            M.parse_merges(bad)


def test_merge_parents_and_the_byte_tokens():
    assert PARENTS == {5: [(0, 1)], 6: [(5, 2)], 7: [(2, 3)], 8: [(6, 3)], 9: [(1, 2)], 10: [(4, 0)]}
    assert M.base_ids(VOCAB, PARENTS) == BASE
    with pytest.raises(ValueError, match="not in the vocabulary"):
        M.merge_parents(VOCAB, [("a", "z")])
    # Two merges that build one string keep both pairs, since a word may use either.
    v = {"a": 0, "b": 1, "c": 2, "ab": 3, "bc": 4, "abc": 5}
    assert M.merge_parents(v, [("a", "b"), ("b", "c"), ("ab", "c"), ("a", "bc")])[5] == [(3, 2), (0, 4)]
    assert M.close_under_merges({5}, M.merge_parents(v, [("a", "b"), ("b", "c"), ("ab", "c"), ("a", "bc")])) == {0, 1, 2, 3, 4, 5}


def test_byte_alphabet_is_gpt2s_256_symbols():
    alpha = M.byte_alphabet()
    assert len(alpha) == 256 and len(set(alpha.values())) == 256
    assert alpha[ord(" ")] == "Ġ" and alpha[ord("A")] == "A" and alpha[ord("\n")] == "Ċ"


def test_closure_adds_every_ancestor_and_nothing_else():
    assert M.close_under_merges({8}, PARENTS) == {8, 6, 5, 3, 2, 1, 0}
    assert M.close_under_merges({7, 10}, PARENTS) == {7, 2, 3, 10, 4, 0}
    closed = M.close_under_merges({8, 9}, PARENTS)
    assert M.close_under_merges(closed, PARENTS) == closed


def test_kept_set_per_threshold_is_closed_and_nested():
    counts = {8: 3, 7: 1, 9: 2}
    k1, p1 = M.kept_set(counts, 1, PARENTS, ALWAYS)
    k2, p2 = M.kept_set(counts, 2, PARENTS, ALWAYS)
    k5, p5 = M.kept_set(counts, 5, PARENTS, ALWAYS)
    assert k1 == {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11} and p1 == {"n_seen": 3, "n_always_not_seen": 6, "n_added_by_closure": 2}
    assert k2 == {0, 1, 2, 3, 4, 5, 6, 8, 9, 11} and p2["n_added_by_closure"] == 2
    assert k5 == ALWAYS and p5["n_seen"] == 0
    assert k5 <= k2 <= k1
    for k in (k1, k2, k5):
        assert M.assert_closed(k, PARENTS, BASE, ADDED) == len(k - ALWAYS)
    # The same from a numpy count vector, which is how the script holds the build's counts.
    vec = np.zeros(12, dtype=np.int64)
    vec[[8, 7, 9]] = [3, 1, 2]
    assert M.kept_set(vec, 2, PARENTS, ALWAYS)[0] == k2
    with pytest.raises(ValueError):
        M.seen_ids(counts, 0)


def test_assert_closed_refuses_an_unclosed_set():
    with pytest.raises(ValueError, match="not closed"):
        M.assert_closed({8} | ALWAYS, PARENTS, BASE, ADDED)
    with pytest.raises(ValueError, match="neither"):
        M.assert_closed({99} | ALWAYS, PARENTS, BASE, ADDED)


def test_trimmed_merges_reproduce_every_kept_word_and_only_with_the_closure():
    """This is the census's premise, tested on every word of up to five symbols.

    Under a closed kept set, the trimmed merges encode every word whose tokens are all kept exactly as
    the full merges do. Take the closure away and the word "abcd" falls apart.
    """
    for counts in ({8: 1}, {7: 1, 10: 1}, {6: 2, 7: 1}, {9: 1, 10: 1, 8: 1}, {}):
        kept, _ = M.kept_set(counts, 1, PARENTS, ALWAYS)
        merges = trim(MERGES, kept)
        n = 0
        for w in words():
            full = bpe(w, MERGES)
            if all(VOCAB[t] in kept for t in full):
                assert bpe(w, merges) == full, (counts, w)
                n += 1
        assert n >= 5 ** 1  # every one-symbol word at least
    # The same seen ids without the closure: "abcd" keeps its one token, but its merge has lost its parents.
    unclosed = {8} | ALWAYS
    assert bpe("abcd", MERGES) == ["abcd"]
    assert bpe("abcd", trim(MERGES, unclosed)) == ["a", "b", "c", "d"]


# ---- documents, caps and the split -------------------------------------------------------------


def test_split_is_seeded_stable_about_half_and_keyed_on_the_source():
    ids = [f"doc-{i}" for i in range(4000)]
    a = [M.split_of("fineweb_edu", i, 0) for i in ids]
    assert a == [M.split_of("fineweb_edu", i, 0) for i in ids]
    assert 0.47 < a.count("build") / len(a) < 0.53
    assert a != [M.split_of("fineweb_edu", i, 1) for i in ids]
    assert a != [M.split_of("stdlib", i, 0) for i in ids]
    parts = M.split_docs("stdlib", [M.Doc(i, i) for i in ids], 0)
    assert len(parts["build"]) + len(parts["heldout"]) == len(ids)
    assert not {d.id for d in parts["build"]} & {d.id for d in parts["heldout"]}


def test_dedupe_drops_empty_repeated_ids_and_identical_texts():
    docs = [M.Doc("a", "x"), M.Doc("b", ""), M.Doc("a", "x"), M.Doc("c", "x"), M.Doc("d", "y")]
    out, stats = M.dedupe(docs)
    assert [d.id for d in out] == ["a", "d"]
    assert stats == {"n_in": 5, "n_empty": 1, "n_repeated_id": 1, "n_repeated_text": 1, "n_out": 2}
    with pytest.raises(ValueError, match="two different texts"):
        M.dedupe([M.Doc("a", "x"), M.Doc("a", "z")])


def test_caps_hold_the_byte_budget():
    docs = [M.Doc(str(i), "é" * (i + 1)) for i in range(50)]  # 2 bytes a character
    prefix = M.cap_docs(docs, 30, None, "s")
    assert [d.id for d in prefix] == ["0", "1", "2", "3", "4"]  # 2 + 4 + 6 + 8 + 10 = 30 fits; the next would make 42
    assert [d.id for d in M.cap_docs(docs, 29, None, "s")] == ["0", "1", "2", "3"]  # a prefix stops at the first misfit
    assert [d.id for d in M.cap_docs([docs[5], docs[0]], 3, None, "s")] == []
    seeded = M.cap_docs(docs, 400, 0, "s")
    assert sum(len(d.text.encode()) for d in seeded) <= 400
    assert [d.id for d in seeded] == [d.id for d in M.cap_docs(docs, 400, 0, "s")]
    assert [d.id for d in seeded] != [d.id for d in M.cap_docs(docs, 400, 1, "s")]
    assert len(M.cap_docs(docs, 10 ** 9, 0, "s")) == 50


def test_assert_disjoint_catches_a_shared_id_and_a_shared_text():
    build = {"fineweb_edu": {"a": "h1", "b": "h2"}}
    assert M.assert_disjoint(build, {"fineweb_edu": {"c": "h3"}, "templama": {"a": "h4"}})["heldout_docs_checked"] == 2
    with pytest.raises(AssertionError, match="both"):
        M.assert_disjoint(build, {"fineweb_edu": {"a": "h9"}})
    with pytest.raises(AssertionError, match="same text"):
        M.assert_disjoint(build, {"flores_eng": {"z": "h2"}})


def test_fingerprint_moves_with_any_text():
    a = M.fingerprint([M.Doc("1", "x"), M.Doc("2", "yé")])
    assert a["n_docs"] == 2 and a["n_chars"] == 3 and a["n_bytes"] == 4
    assert a["docs_sha256"] == M.fingerprint([M.Doc("2", "yé"), M.Doc("1", "x")])["docs_sha256"]
    assert a["docs_sha256"] != M.fingerprint([M.Doc("1", "x"), M.Doc("2", "ye")])["docs_sha256"]


# ---- metrics, floor, go rule, mutants ------------------------------------------------------------


def _held(docs) -> M.HeldOut:
    h = M.HeldOut()
    for d in docs:
        h.add(d)
    return h.freeze()


def test_coverage_and_unchanged_on_a_hand_count():
    h = _held([[8, 8, 7], [9], [5, 2, 2, 10]])
    s = M.score(h, M.mask_of({8, 7, 5, 2}, 12))
    # Kept tokens: 3 of 3, 0 of 1, 3 of 4, so 6 of 8 in all. Only the first document keeps every id.
    assert s == {"coverage": 0.75, "unchanged": pytest.approx(1 / 3), "n_unchanged": 1, "n_docs": 3,
                 "n_tokens": 8, "n_tokens_not_kept": 2}
    full = M.score(h, M.mask_of(range(12), 12))
    assert full["coverage"] == 1.0 and full["unchanged"] == 1.0
    with pytest.raises(ValueError):
        M.HeldOut().add([])


def test_miss_profile_names_the_tokens_a_kept_set_drops():
    h = _held([[8, 8, 7], [9], [5, 2, 2, 10, 10, 10]])
    texts = {i: t for t, i in VOCAB.items()}
    ascii_mask = M.mask_of(set(range(10)), 12)  # pretend "Ġa" (10) is not ASCII
    m = M.miss_profile(h, M.mask_of({8, 7, 5, 2}, 12), ascii_mask, texts)
    assert m["n_tokens_not_kept"] == 4 and m["n_ids_not_kept"] == 2
    assert m["ascii_share_of_not_kept"] == 0.25  # the one "bc" of four misses
    assert m["top_not_kept"] == [{"id": 10, "text": "Ġa", "count": 3}, {"id": 9, "text": "bc", "count": 1}]
    assert M.miss_profile(h, M.mask_of(range(12), 12), ascii_mask, texts)["ascii_share_of_not_kept"] is None


def test_token_texts_map_byte_symbols_back_to_text():
    vocab = {"Ġthe": 0, "Ċ": 1, "Ã©": 2, "Ã": 3}  # " the", "\n", "é", and the first byte of "é" alone
    texts, ascii_ids = M.token_texts(vocab, [{"id": 4, "content": "<|im_end|>"}])
    assert texts == {0: " the", 1: "\n", 2: "é", 3: "\\xc3", 4: "<|im_end|>"}
    assert ascii_ids == {0, 1}


def test_bootstrap_interval_brackets_the_estimate_and_is_seeded():
    rng = np.random.default_rng(0)
    h = _held([list(rng.integers(0, 40, size=rng.integers(1, 30))) for _ in range(300)])
    mask = M.mask_of(range(30), 40)
    point = M.score(h, mask)
    ci = M.bootstrap_ci(h, mask, 400, "k")
    assert ci["coverage_ci95"][0] <= point["coverage"] <= ci["coverage_ci95"][1]
    assert ci["unchanged_ci95"][0] <= point["unchanged"] <= ci["unchanged_ci95"][1]
    assert ci == M.bootstrap_ci(h, mask, 400, "k") and ci != M.bootstrap_ci(h, mask, 400, "other")
    assert M.bootstrap_ci(h, mask, 0, "k") is None


def test_random_floor_has_the_size_the_bytes_and_the_specials():
    pool = set(range(5, 1005))
    f = M.random_floor(56, ALWAYS, pool, "key")
    assert len(f) == 56 and ALWAYS <= f and f <= ALWAYS | pool
    assert f == M.random_floor(56, ALWAYS, pool, "key") and f != M.random_floor(56, ALWAYS, pool, "other")
    with pytest.raises(ValueError):
        M.random_floor(5, ALWAYS, pool, "key")
    with pytest.raises(ValueError):
        M.random_floor(2000, ALWAYS, pool, "key")


def test_go_rule_boundaries():
    assert M.go_rule(80_000, {"a": 0.999, "b": 1.0})["go"]
    assert not M.go_rule(80_001, {"a": 1.0})["go"]
    r = M.go_rule(10, {"a": 0.999, "b": 0.99899})
    assert not r["go"] and r["coverage_ok"] == {"a": True, "b": False}
    assert not M.go_rule(10, {})["go"]


def test_mutant_rules():
    m1 = M.mutant1({"a": 0.99, "b": 0.99}, {"a": 0.5, "b": 0.95})
    assert m1["a"]["pass"] and not m1["b"]["pass"]
    assert 0.95 - 0.85 < 0.10 and M.mutant1({"a": 0.95}, {"a": 0.85})["a"]["pass"]  # exactly 0.10 passes
    assert not M.mutant1({"a": 0.95}, {"a": 0.8500001})["a"]["pass"]
    m2 = M.mutant2({"flores_rus": 0.4999, "flores_zho": 0.5})
    assert m2["flores_rus"]["pass"] and not m2["flores_zho"]["pass"]


def _synthetic():
    """A census-sized toy: 1,000 merged ids built from the bytes, the build seeing 50 of them.

    The English held-out set uses those 50 ids and the foreign set uses others, so the census should
    pass both mutants and the go rule.
    """
    base, added = {0, 1, 2, 3, 4}, {1005}
    parents = {i: [(i % 5, (i + 1) % 5)] for i in range(5, 1005)}
    merged = set(range(5, 1005))
    counts = np.zeros(1006, dtype=np.int64)
    counts[5:55] = 3
    counts[55:60] = 1  # seen once: kept at t=1 only
    rng = np.random.default_rng(1)
    eng = _held([list(rng.integers(5, 55, size=20)) for _ in range(200)])
    code = _held([list(rng.integers(5, 55, size=20)) + [0, 1] for _ in range(100)])
    foreign = _held([list(rng.integers(500, 1000, size=10)) for _ in range(100)])
    return counts, {"eng": eng, "code": code, "flores_rus": foreign}, parents, base, added, merged


def test_census_end_to_end_go_with_both_mutants_passing():
    counts, held, parents, base, added, merged = _synthetic()
    res, kept = M.census(counts, held, parents=parents, base=base, added=added, merged=merged, n_rows=1006,
                         thresholds=(1, 2), seed=0, n_boot=200, english_code=["eng", "code"], foreign=["flores_rus"])
    assert res["ceiling"]["eng"]["coverage"] == 1.0 and res["ceiling"]["flores_rus"]["unchanged"] == 1.0
    t1, t2 = res["thresholds"]["1"], res["thresholds"]["2"]
    assert t1["n_kept"] == 6 + 55 and t2["n_kept"] == 6 + 50 and kept[2] <= kept[1]
    assert t1["n_floor"] == t1["n_kept"]
    assert t2["sources"]["eng"]["census"]["coverage"] == 1.0
    assert t2["sources"]["eng"]["floor"]["coverage"] < 0.3
    assert t2["mutant2"]["flores_rus"]["unchanged"] == 0.0
    assert res["verdict"] == {"mutant1_failures": [], "mutant2_failures": [], "void": False, "go_thresholds": [1, 2],
                              "go": True, "decision": "go to A60a2 (the go rule holds at threshold(s) [1, 2])"}
    assert t2["pool_english_code"]["n_docs"] == 300


def test_census_is_void_when_the_floor_is_as_good_as_the_census():
    """Mutant 1 can fail. When nearly every merged id is kept, a random set of the same size covers as much, and the census voids itself."""
    counts, held, parents, base, added, merged = _synthetic()
    counts[5:1005] = 3
    res, _ = M.census(counts, held, parents=parents, base=base, added=added, merged=merged, n_rows=1006,
                      thresholds=(1,), seed=0, n_boot=0, english_code=["eng", "code"], foreign=["flores_rus"])
    v = res["verdict"]
    assert v["void"] and not v["go"] and v["mutant1_failures"] and v["decision"].startswith("void")
    # Every foreign sentence is kept as well, so mutant 2 fails too.
    assert v["mutant2_failures"] == [["1", "flores_rus"]]


def test_census_stops_when_coverage_misses_the_bar():
    counts, held, parents, base, added, merged = _synthetic()
    counts[50:55] = 0  # five English ids the build never saw
    res, _ = M.census(counts, held, parents=parents, base=base, added=added, merged=merged, n_rows=1006,
                      thresholds=(2,), seed=0, n_boot=0, english_code=["eng", "code"], foreign=["flores_rus"])
    assert not res["verdict"]["void"] and not res["verdict"]["go"]
    assert res["verdict"]["decision"].startswith("A60a stops")


# ---- the saving in Qwen3-1.7B ---------------------------------------------------------------------

QWEN3_1P7B = {"attention_bias": False, "head_dim": 128, "hidden_size": 2048, "intermediate_size": 6144,
              "model_type": "qwen3", "num_attention_heads": 16, "num_hidden_layers": 28, "num_key_value_heads": 8,
              "tie_word_embeddings": True, "vocab_size": 151936}


def test_unique_parameters_match_the_documented_count():
    assert M.qwen3_unique_params(QWEN3_1P7B) == M.UNIQUE_PARAMS_DOCUMENTED == 1_720_574_976
    untied = dict(QWEN3_1P7B, tie_word_embeddings=False)
    assert M.qwen3_unique_params(untied) == 1_720_574_976 + 151_936 * 2048 == 2_031_739_904  # the hub's count
    biased = dict(QWEN3_1P7B, attention_bias=True)
    assert M.qwen3_unique_params(biased) == 1_720_574_976 + 28 * (2048 + 2 * 1024 + 2048)


def test_projected_saving_is_rows_dropped_times_hidden_times_two_bytes():
    s = M.projected_saving(60_000, QWEN3_1P7B)
    assert s["rows_dropped"] == 91_936 and s["matrices"] == 1
    assert s["bytes_saved_bf16"] == 91_936 * 2048 * 2
    assert s["share_of_unique_params"] == pytest.approx(91_936 * 2048 / 1_720_574_976)
    assert M.projected_saving(60_000, dict(QWEN3_1P7B, tie_word_embeddings=False))["bytes_saved_bf16"] == 2 * 91_936 * 2048 * 2
    with pytest.raises(ValueError):
        M.projected_saving(151_937, QWEN3_1P7B)


# ---- the trimmed tokenizer ------------------------------------------------------------------------


def _tok_json(merge_format: str = "pairs") -> dict:
    merges = [list(m) for m in MERGES] if merge_format == "pairs" else [f"{a} {b}" for a, b in MERGES]
    return {"version": "1.0", "added_tokens": [{"id": 12, "content": "<|y|>", "special": True},
                                               {"id": 11, "content": "<|x|>", "special": True}],
            "normalizer": None, "pre_tokenizer": None, "post_processor": {"type": "ByteLevel"}, "decoder": None,
            "model": {"type": "BPE", "vocab": dict(VOCAB), "merges": merges}}


def test_trimmed_tokenizer_json_renumbers_contiguously_with_added_tokens_last():
    kept, _ = M.kept_set({8: 1}, 1, PARENTS, BASE | {11, 12})
    for fmt in ("pairs", "strings"):
        tj, new = M.trimmed_tokenizer_json(_tok_json(fmt), kept)
        assert new == {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 8: 7, 11: 8, 12: 9}
        assert tj["model"]["vocab"] == {"a": 0, "b": 1, "c": 2, "d": 3, "Ġ": 4, "ab": 5, "abc": 6, "abcd": 7}
        want = [["a", "b"], ["ab", "c"], ["abc", "d"]]
        assert tj["model"]["merges"] == (want if fmt == "pairs" else [" ".join(m) for m in want])
        assert [(a["content"], a["id"]) for a in tj["added_tokens"]] == [("<|x|>", 8), ("<|y|>", 9)]
    with pytest.raises(ValueError, match="added tokens are not kept"):
        M.trimmed_tokenizer_json(_tok_json(), kept - {12})
    with pytest.raises(NotImplementedError):
        M.trimmed_tokenizer_json(dict(_tok_json(), post_processor={"type": "TemplateProcessing"}), kept)


def test_specials_the_vocabulary_lists_keep_their_first_ids_and_a_template_naming_them_is_kept():
    # MiniCPM5's layout: its specials are both added tokens and the vocabulary's first ids (0-21 there), a template
    # post-processor adds <s> by id, and its other added tokens follow the vocabulary
    vocab = {"<s>": 0, "</s>": 1, "a": 2, "b": 3, "ab": 4, "c": 5}
    tok = {"added_tokens": [{"id": 0, "content": "<s>"}, {"id": 1, "content": "</s>"}, {"id": 6, "content": "<|x|>"}],
           "post_processor": {"type": "TemplateProcessing", "special_tokens": {"<s>": {"id": "<s>", "ids": [0]}}},
           "model": {"type": "BPE", "vocab": vocab, "merges": [["a", "b"]]}}
    tj, new = M.trimmed_tokenizer_json(tok, {0, 1, 2, 3, 4, 6})                 # "c" dropped
    assert new == {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 6: 5}                          # specials keep 0 and 1, <|x|> goes last
    assert tj["model"]["vocab"] == {"<s>": 0, "</s>": 1, "a": 2, "b": 3, "ab": 4}
    assert [(a["content"], a["id"]) for a in tj["added_tokens"]] == [("<s>", 0), ("</s>", 1), ("<|x|>", 5)]
    # the mutants: a special that is not among the first ids, and a template naming an id that would move
    moved = dict(tok, added_tokens=[{"id": 2, "content": "a"}, *tok["added_tokens"][1:]])
    with pytest.raises(ValueError, match="first ids"):
        M.trimmed_tokenizer_json(moved, {0, 1, 2, 3, 4, 6})
    named = dict(tok, post_processor={"type": "TemplateProcessing", "special_tokens": {"x": {"id": "x", "ids": [6]}}})
    with pytest.raises(NotImplementedError):
        M.trimmed_tokenizer_json(named, {0, 1, 2, 3, 4, 6})


# ---- the real tokenizer (skipped where it is not cached) ------------------------------------------


def _real_tokenizer_path():
    path = M.hf_file("tokenizer.json", ROOT / "data" / "a60", fetch=False)
    if path is None:
        pytest.skip("Qwen3-1.7B's tokenizer.json is not in the local cache")
    return path


@pytest.fixture(scope="module")
def real():
    path = _real_tokenizer_path()
    tok = json.loads(path.read_text(encoding="utf-8"))
    vocab = tok["model"]["vocab"]
    parents = M.merge_parents(vocab, M.parse_merges(tok["model"]["merges"]))
    return path, tok, vocab, parents


def test_real_tokenizer_has_256_byte_tokens_and_one_merge_per_token(real):
    _, tok, vocab, parents = real
    base = M.base_ids(vocab, parents)
    assert base == {vocab[c] for c in M.byte_alphabet().values()} and len(base) == 256
    assert all(len(p) == 1 for p in parents.values()) and len(parents) == len(vocab) - 256
    assert min(a["id"] for a in tok["added_tokens"]) > max(vocab.values())


def test_real_trimmed_tokenizer_reproduces_kept_text_and_the_check_can_fail(real):
    tokenizers = pytest.importorskip("tokenizers")
    path, tok_json, vocab, parents = real
    tok = tokenizers.Tokenizer.from_file(str(path))
    base = M.base_ids(vocab, parents)
    added = {a["id"] for a in tok_json["added_tokens"]}
    texts = ["The committee will meet on Tuesday to review the budget, and nobody expects a surprise.",
             "def total(xs):\n    return sum(x * 2 for x in xs if x > 0)  # doubled\n",
             "<|im_start|>user\nWhere is Mary?<|im_end|>\n<think>\n</think>"]
    ids = [tok.encode(t, add_special_tokens=False).ids for t in texts]
    kept = M.close_under_merges({i for d in ids for i in d} | base | added, parents)
    M.assert_closed(kept, parents, base, added)
    samples = [M.Sample("eng", str(n), t, d) for n, (t, d) in enumerate(zip(texts, ids))]
    russian = "Привет, как дела у твоей семьи сегодня вечером?"
    samples.append(M.Sample("rus", "r", russian, tok.encode(russian, add_special_tokens=False).ids))
    rep = M.check_reproduction(tokenizers.Tokenizer, tok_json, kept, samples)
    assert rep["n_checked"] == 3 and rep["n_mismatch"] == 0  # the Russian text has ids outside the set
    assert rep["trimmed_vocab_size"] == len(kept)
    # Mutant: the same kept set, but the merges' ranks reversed. The check must count mismatches.
    wrong = dict(tok_json, model=dict(tok_json["model"], merges=list(reversed(tok_json["model"]["merges"]))))
    assert M.check_reproduction(tokenizers.Tokenizer, wrong, kept, samples)["n_mismatch"] > 0
    # Without its closure the set cannot even be built: a kept merge names a parent that is gone.
    unclosed = {i for d in ids for i in d} | base | added
    assert unclosed != kept
    with pytest.raises(Exception):
        M.check_reproduction(tokenizers.Tokenizer, tok_json, unclosed, samples)
