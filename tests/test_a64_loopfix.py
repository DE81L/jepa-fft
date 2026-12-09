"""The loop fix's flags (`docs/plan/loop-fix-build.md`): the staged curriculum, the exit weights, the turn-end relabel,
and the every-exit loss, each checked where it can fail. The torch parts run the tiny random Qwen2 the code-run tests
use, on fake shards."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import a64_coderun as K  # noqa: E402


def test_the_staged_curriculum_climbs_in_equal_shares_and_mixes_earlier_counts_back_in():
    rng = np.random.default_rng(0)
    total, top = 1000, 4
    stages = [max(K.staged_loops(s, total, top, np.random.default_rng(1)) for _ in range(1)) for s in range(total)]
    # stage s holds the ramp's s-th quarter (ramp 0.25 of 1000 = 250 steps, 62.5 a stage), then stays at top
    pure = [K.staged_loops(s, total, top, rng, mix=0.0) for s in range(total)]
    assert pure[0] == 1 and pure[62] == 1 and pure[63] == 2 and pure[124] == 2 and pure[125] == 3
    assert pure[249] == 4 and pure[250] == 4 and pure[-1] == 4 and pure == sorted(pure)
    assert max(stages) <= top and min(stages) >= 1
    late = [K.staged_loops(900, total, top, np.random.default_rng(s)) for s in range(4000)]
    assert abs(np.mean([x == top for x in late]) - (1 - K.STAGE_MIX)) < 0.03        # 70% at the top stage
    assert set(late) == {1, 2, 3, 4}                                                  # earlier counts stay in play
    assert {K.staged_loops(0, total, top, np.random.default_rng(s)) for s in range(200)} == {1}  # stage 1 never mixes


def test_exit_weights_sum_to_one_and_last_is_the_minis_objective():
    assert K.exit_weights(3, "last") == [0.0, 0.0, 1.0]
    assert K.exit_weights(1, "linear") == [1.0] and K.exit_weights(1, "uniform") == [1.0]
    assert K.exit_weights(4, "uniform") == [0.25] * 4
    lin = K.exit_weights(4, "linear")
    assert lin == pytest.approx([0.1, 0.2, 0.3, 0.4]) and lin == sorted(lin)


def _data(tmp_path, code_tokens=4_000, text_tokens=2_000, sep=7):
    out = tmp_path / "data"
    out.mkdir()
    rng = np.random.default_rng(0)
    code = [{"file": f"code-{i:04d}.bin", "tokens": code_tokens} for i in range(2)]
    text = [{"file": "text-0000.bin", "tokens": text_tokens}]
    for s in code + text:
        ids = rng.integers(8, 60, s["tokens"]).astype("<u4")
        ids[::37] = sep                                                        # a document separator every 37 tokens
        ids.tofile(out / s["file"])
    (out / "manifest.json").write_text(json.dumps({"dtype": "uint32", "code": {"done": code}, "text": {"shards": text}}))
    return out


def test_turn_ends_relabels_every_separator_and_nothing_else_and_leaves_the_held_out_alone(tmp_path):
    root = _data(tmp_path)
    plain = K.Data(root, seq_len=32, seed=0, code_share=0.75, held_out=4)
    relabel = K.Data(root, seq_len=32, seed=0, code_share=0.75, held_out=4, turn_ends=(7, 3))
    a, b = plain.batch(0, 8), relabel.batch(0, 8)
    assert (a == 7).sum() > 0 and (b == 7).sum() == 0 and (b == 3).sum() == (a == 7).sum()
    assert np.array_equal(a[a != 7], b[b != 3])                                        # every other token as it was
    assert np.array_equal(plain.held.batch(0, 4), relabel.held.batch(0, 4))           # the reading's windows unchanged
    assert (plain.held.batch(0, 4) == 7).sum() > 0


def test_turn_wrap_ends_each_document_and_opens_the_next_as_an_assistant_turn(tmp_path):
    """The Read of 2026-11-10: relabelling separators alone taught the model that the turn's end is followed by raw
    code. Wrapped, every separator becomes the end token FOLLOWED BY the opener, nothing else moves, the row keeps its
    length (its tail cut by the openers' sum), and the held-out windows are untouched."""
    root = _data(tmp_path)
    plain = K.Data(root, seq_len=32, seed=0, code_share=0.75, held_out=4)
    wrapped = K.Data(root, seq_len=32, seed=0, code_share=0.75, held_out=4, turn_wrap=(7, 3, (11, 12)))
    a, b = plain.batch(0, 8), wrapped.batch(0, 8)
    assert a.shape == b.shape and (b == 7).sum() == 0 and (a == 7).sum() > 0
    for row_a, row_b in zip(a, b):
        hits = [i for i, t in enumerate(row_a) if t == 7]
        ends = [i for i, t in enumerate(row_b) if t == 3]
        assert len(ends) >= min(len(hits), 1)
        for e in ends:                                             # after every end: the opener, token for token
            tail = list(row_b[e + 1:e + 3])
            assert tail == [11, 12][:len(tail)]
        kept = len(row_a) - 2 * len(hits)                          # what the openers pushed off the row's end
        expect = []
        for t in row_a:
            expect += [3, 11, 12] if t == 7 else [t]
        assert list(row_b) == expect[:len(row_a)] and kept <= len(row_a)
    assert np.array_equal(plain.held.batch(0, 4), wrapped.held.batch(0, 4))
    with pytest.raises(ValueError):
        K.Data(root, seq_len=32, seed=0, code_share=0.75, held_out=4, turn_ends=(7, 3), turn_wrap=(7, 3, (11,)))
    one = K.wrap_turns(np.array([[1, 7, 2, 2, 7, 5]]), 7, 3, (11, 12))
    assert one.tolist() == [[1, 3, 11, 12, 2, 2]]                  # cut back to width 6 from the end


def test_check_turns_passes_the_wrapped_windows_and_fails_todays_relabel_as_its_mutant(tmp_path):
    """jepa-r4's check on real packed windows: after every turn end comes the opener or the window's end, never raw
    text. The relabel that broke G4 is the mutant: its ends are followed by the next document's raw tokens."""
    root = _data(tmp_path)
    wrapped = K.Data(root, seq_len=32, seed=0, code_share=0.75, held_out=4, turn_wrap=(7, 3, (11, 12)))
    relabel = K.Data(root, seq_len=0 + 32, seed=0, code_share=0.75, held_out=4, turn_ends=(7, 3))
    rows_w = np.concatenate([wrapped.batch(s, 8) for s in range(3)])
    rows_r = np.concatenate([relabel.batch(s, 8) for s in range(3)])
    good, bad = K.check_turns(rows_w, 3, (11, 12), sep=7), K.check_turns(rows_r, 3, (11, 12), sep=7)
    assert good["ends"] > 0 and good["raw"] == 0 and good["separators"] == 0 and good["holds"] is True
    assert good["opener"] + good["window_end"] == good["ends"]
    assert bad["ends"] == good["ends"] or bad["ends"] > 0
    assert bad["raw"] > 0 and bad["holds"] is False                 # the mutant fails: raw text after the turn end
    # the real mode's relabel has NO opener: the mutant smoke's check (2026-11-10, job 0c87) read an empty slice after
    # every end there, counted all 849 as window ends and held; with no opener the one token after the end decides
    none = K.check_turns(rows_r, 3, (), sep=7)
    assert none["raw"] == bad["raw"] and none["window_end"] == bad["window_end"] and none["holds"] is False


def test_a_resume_names_the_recipe_fields_that_differ_from_the_saved_run():
    """G4's re-registered config named the work directory its broken run had finished in; `--resume` took that state
    without a look. The fields both recipes name are compared; a field an older save lacks is not."""
    saved = {"steps": 2929, "curriculum": "staged", "turn_ends": [151643, 151645], "turn_wrap": None, "seed": 0}
    same = {**saved, "loops_fixed": None}                        # a new field the old save never wrote
    assert K.recipe_differs(saved, same) == []
    assert K.recipe_differs(saved, {**same, "turn_ends": None}) == ["turn_ends"]                  # the re-run without fix 1
    assert K.recipe_differs(saved, {**same, "turn_ends": None, "steps": 200}) == ["steps", "turn_ends"]
    assert K.recipe_differs({}, same) == []


def test_check_turns_with_no_opener_reads_the_next_token():
    rows = np.array([[1, 2, 3, 4, 5, 6], [8, 9, 3, 3, 1, 3]])         # end 3 mid-row (raw follows) and at the row's end
    got = K.check_turns(rows, 3, (), sep=7)
    assert got == {"windows": 2, "ends": 4, "opener": 0, "window_end": 1, "raw": 3, "separators": 0, "holds": False}
    assert K.check_turns(np.array([[1, 2, 3]]), 3, (), sep=7)["holds"] is True    # the only end is the window's end


def test_turn_wrap_ids_come_from_the_flag_and_refuse_overlaps():
    assert K.turn_wrap_ids(SimpleNamespace(turn_wrap_ids="7,3,11,12")) == (7, 3, (11, 12))
    for bad in ("7,3", "7,7,11", "7,3,7", "7,3,11,3"):
        with pytest.raises(SystemExit):
            K.turn_wrap_ids(SimpleNamespace(turn_wrap_ids=bad))


def test_turn_end_ids_come_from_the_flag_and_refuse_one_token_for_both():
    assert K.turn_end_ids(SimpleNamespace(turn_end_ids="7,3", base="tiny")) == (7, 3)
    with pytest.raises(SystemExit, match="one token"):
        K.turn_end_ids(SimpleNamespace(turn_end_ids="7,7", base="tiny"))


def _tiny():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    cfg = transformers.Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
                                   tie_word_embeddings=True)
    return transformers.Qwen2ForCausalLM(cfg).eval()


def _args(root, work, **kw):
    return SimpleNamespace(**{"data": str(root), "train": "adapter", "device": "cpu", "seq_len": 32, "batch": 4,
                              "micro": 2, "tokens": 0, "steps": 4, "until": 0, "code_share": 0.75, "held_out": 4,
                              "loops_mean": 2.0, "loops_fixed": 0, "checkpoint_blocks": False, "guard": False,
                              "lr": 1e-3, "seed": 0, "log_every": 2, "eval_every": 4, "out": str(work / "report.json"),
                              "work": str(work), "resume": False, "base": "tiny", "curriculum": "ramp",
                              "loops_top": 3, "loss_at": "last", "exit_weights": "linear", "turn_ends": False,
                              "turn_end_ids": "", **kw})


def test_every_exit_loss_is_the_weighted_sum_of_each_loops_own_loss():
    """A forward read at every exit gives, exit by exit, what a forward read at that loop count alone gives, so the
    every-exit loss is exactly the weighted sum of the single-exit losses."""
    torch = pytest.importorskip("torch")
    import a64_retrofit as R

    lm = _tiny()
    model = R.build_looped(lm, split=(1, 3))
    with torch.no_grad():
        model.bridge.prelude_proj.weight.normal_(0, 0.2)
        for m in model.modules():
            if type(m).__name__ == "LoRALinear":
                m.b.weight.normal_(0, 0.2)
    w = torch.randint(0, 64, (2, 17))
    with torch.no_grad():
        outs = model(w[:, :-1], 3, at=None, last_only=False, head=False)
        singles = [model(w[:, :-1], t, at=None, last_only=True, head=False)[0] for t in (1, 2, 3)]
        assert len(outs) == 3 and all(torch.allclose(o, s, atol=1e-5) for o, s in zip(outs, singles))
        parts = [float(K.chunked_loss(h, lm.lm_head, w[:, 1:])) for h in outs]
        every = float(K.exits_loss(outs, lm.lm_head, w[:, 1:], K.exit_weights(3, "linear")))
        assert every == pytest.approx(sum(p * x for p, x in zip(parts, [1 / 6, 2 / 6, 3 / 6])), rel=1e-5)
        last = float(K.exits_loss(outs, lm.lm_head, w[:, 1:], K.exit_weights(3, "last")))
        assert last == pytest.approx(parts[2], rel=1e-6)


def test_the_convergence_stop_reads_loop_one_when_loose_the_last_when_strict_and_between_otherwise():
    """A stop every state passes is loop-1 decoding token for token; a stop none passes is the fixed count's; the
    loop counts it would have saved are recorded per token."""
    torch = pytest.importorskip("torch")
    import a64_retrofit as R

    model = R.build_looped(_tiny(), split=(1, 3))
    with torch.no_grad():
        model.bridge.prelude_proj.weight.normal_(0, 0.3)
        for m in model.modules():
            if type(m).__name__ == "LoRALinear":
                m.b.weight.normal_(0, 0.3)
    ids = torch.randint(0, 64, (1, 10), generator=torch.Generator().manual_seed(3))
    one = K.generate(model, ids, 1, max_new=6, stops=set())
    three = K.generate(model, ids, 3, max_new=6, stops=set())
    assert one != three                                                    # the loops change the answer here
    loose, strict, mid = [], [], []
    assert K.generate(model, ids, 3, max_new=6, stops=set(), halt=1e9, used=loose) == one and loose == [1] * 6
    assert K.generate(model, ids, 3, max_new=6, stops=set(), halt=0.0, used=strict) == three and strict == [3] * 6
    K.generate(model, ids, 3, max_new=6, stops=set(), halt=0.5, used=mid)
    assert len(mid) == 6 and all(1 <= u <= 3 for u in mid)
    none: list = []
    assert K.generate(model, ids, 3, max_new=6, stops=set(), used=none) == three and none == [3] * 6


def test_the_forward_can_return_the_carried_states_and_the_movement_reads_them(tmp_path):
    """``states=True`` hands back the block state after each loop beside the usual outputs, unchanged; the movement
    log is one non-negative relative distance a transition, the median over windows, and the smoke rule reads its
    last entry as the stop's eps."""
    torch = pytest.importorskip("torch")
    import a64_retrofit as R

    model = R.build_looped(_tiny(), split=(1, 3))
    with torch.no_grad():
        model.bridge.prelude_proj.weight.normal_(0, 0.2)
    w = torch.randint(0, 64, (2, 17))
    with torch.no_grad():
        plain = model(w[:, :-1], 3, at=None, last_only=True, head=False)
        outs, kept = model(w[:, :-1], 3, at=None, last_only=True, head=False, states=True)
    assert len(kept) == 3 and all(k.shape == (2, 16, 32) for k in kept) and torch.equal(outs[0], plain[0])
    assert not torch.equal(kept[0], kept[1])                                   # the loops move the state

    class Windows:
        def __init__(self, n):
            self.n = n

        def __len__(self):
            return self.n

        def batch(self, pos, k):
            return np.random.default_rng(pos).integers(0, 64, (k, 17))
    moved = K.state_movement(model, Windows(5), device="cpu", loops=4, micro=2)
    assert len(moved) == 3 and all(m >= 0 for m in moved)
    one, two = kept[0][:, -1].float(), kept[1][:, -1].float()
    by_hand = ((two - one).norm(dim=-1) / one.norm(dim=-1)).tolist()
    assert all(x >= 0 for x in by_hand)
    rep = tmp_path / "smoke.json"
    rep.write_text(json.dumps({"readings": [{"step": 0, "state_movement": [0.9, 0.5, 0.2]},
                                            {"step": 20, "state_movement": moved}]}))
    assert K.halt_from_smoke(rep) == moved[-1]
    rep.write_text(json.dumps({"readings": [{"step": 20}]}))
    with pytest.raises(SystemExit, match="state_movement"):
        K.halt_from_smoke(rep)


def test_at_one_loop_every_exit_is_last_and_at_three_the_flags_train_and_are_recorded(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(K, "ROOT", tmp_path)
    root = _data(tmp_path)
    assert K.run(_args(root, tmp_path / "last", loops_fixed=1, loss_at="last"), lm=_tiny()) == 0
    assert K.run(_args(root, tmp_path / "all", loops_fixed=1, loss_at="all"), lm=_tiny()) == 0
    a = torch.load(tmp_path / "last" / "state.pt", weights_only=False)
    b = torch.load(tmp_path / "all" / "state.pt", weights_only=False)
    assert all(torch.equal(a["trained"][k], b["trained"][k]) for k in a["trained"])     # one loop: one exit
    lm = _tiny()
    assert K.run(_args(root, tmp_path / "staged", curriculum="staged", loss_at="all", loops_fixed=0, turn_ends=True,
                       turn_end_ids="7,3", steps=6), lm=lm) == 0
    rep = json.loads((tmp_path / "staged" / "report.json").read_text())
    assert rep["recipe"]["curriculum"] == "staged" and rep["recipe"]["loss_at"] == "all"
    assert rep["recipe"]["turn_ends"] == [7, 3] and rep["recipe"]["loops_top"] == 3
    state = torch.load(tmp_path / "staged" / "state.pt", weights_only=False)
    assert any(t.abs().sum() > 0 for n, t in state["trained"].items() if n.endswith(".b.weight"))   # it trained
    assert all(np.isfinite(e["loss"]) for e in rep["log"])
