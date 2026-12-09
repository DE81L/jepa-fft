"""a64_coderun: the paper's curriculum as written, windows that never touch the held-out tail, and a run that resumes
to the same weights it would have reached straight. The torch parts run a tiny random Qwen2 on fake shards."""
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


def test_the_curriculum_ramps_on_the_papers_staircase_and_the_draws_keep_its_mean():
    means = [K.scheduled_mean(s, 1000, target=4) for s in range(1000)]
    assert means[0] == 1 and means[250] == 4 and means[-1] == 4 and means == sorted(means)
    rng = np.random.default_rng(0)
    draws = [K.draw_loops(3, rng) for _ in range(20_000)]
    assert abs(np.mean(draws) - 3) < 0.1 and min(draws) >= 1 and max(draws) <= K.LOOP_CAP
    assert {K.draw_loops(1, rng) for _ in range(100)} == {1}
    lrs = [K.lr_at(s, 100, 1.0) for s in range(100)]
    assert lrs[0] == 1.0 and lrs[50] == 1.0 and lrs[99] == pytest.approx(0.1) and lrs[95] < lrs[85]
    assert K.split_for(24) == (6, 18) and K.split_for(28) == (7, 21)


def _data(tmp_path, code_tokens=40_000, text_tokens=20_000):
    out = tmp_path / "data"
    out.mkdir()
    rng = np.random.default_rng(0)
    code = [{"file": f"code-{i:04d}.bin", "tokens": code_tokens} for i in range(2)]
    text = [{"file": "text-0000.bin", "tokens": text_tokens}]
    for s in code + text:
        rng.integers(1, 60, s["tokens"]).astype("<u4").tofile(out / s["file"])
    (out / "manifest.json").write_text(json.dumps({"dtype": "uint32", "code": {"done": code}, "text": {"shards": text}}))
    return out


def test_no_window_touches_the_held_out_tail_and_a_seek_draws_what_a_straight_run_did(tmp_path):
    root = _data(tmp_path)
    data = K.Data(root, seq_len=64, seed=0, code_share=0.75, held_out=8)
    tail = np.fromfile(root / "code-0001.bin", dtype="<u4")[-(8 * 64 + 1):]
    held = data.held.batch(0, 8)[:, :-1].ravel()
    assert len(data.held) == 8 and np.array_equal(np.sort(held), np.sort(tail[:-1]))      # the windows are the tail
    assert len(data.code.maps[-1]) == 40_000 - len(tail)                       # cut before any training window
    straight = [data.batch(s, 16) for s in range(5)]
    again = K.Data(root, seq_len=64, seed=0, code_share=0.75, held_out=8)
    again.seek(3, 16)
    assert np.array_equal(again.batch(3, 16), straight[3]) and np.array_equal(again.batch(4, 16), straight[4])
    with pytest.raises(ValueError, match="seek"):
        again.batch(9, 16)
    share = np.mean([data.sources(s, 16).mean() for s in range(200)])
    assert abs(share - 0.75) < 0.03


def _args(root, work, **kw):
    return SimpleNamespace(**{"data": str(root.relative_to(K.ROOT)) if root.is_relative_to(K.ROOT) else str(root),
                              "train": "adapter", "device": "cpu", "seq_len": 32, "batch": 4, "micro": 2,
                              "tokens": 0, "steps": 6, "until": 0, "code_share": 0.75, "held_out": 4,
                              "loops_mean": 2.0, "loops_fixed": 0, "checkpoint_blocks": False, "guard": False,
                              "lr": 1e-3,
                              "seed": 0, "log_every": 3, "eval_every": 3, "out": str(work / "report.json"),
                              "work": str(work), "resume": False, "base": "tiny", **kw})


def _tiny():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    cfg = transformers.Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
                                   tie_word_embeddings=True)
    return transformers.Qwen2ForCausalLM(cfg).eval()


def test_cached_looped_decoding_is_uncached_decoding_token_for_token():
    """Each loop's pass through the block keeps its own cache. The bridge and the adapters are moved off their start,
    so a later loop differs from the first, and decoding with caches must still match recomputing the whole sequence
    at every token; at one loop it is the base's own greedy decoding."""
    torch = pytest.importorskip("torch")
    import a64_retrofit as R

    lm = _tiny()
    model = R.build_looped(lm, split=(1, 3))
    torch.manual_seed(1)
    with torch.no_grad():
        model.bridge.prelude_proj.weight.normal_(0, 0.2)
        for m in model.modules():
            if type(m).__name__ == "LoRALinear":
                m.b.weight.normal_(0, 0.2)
    ids = torch.randint(0, 64, (1, 12))
    for loops in (1, 2, 3):
        cached = K.generate(model, ids, loops, max_new=8, stops=set())
        seq, plain = ids, []
        with torch.no_grad():
            for _ in range(8):
                nxt = int(model(seq, loops, last_only=True)[0].argmax(-1))
                plain.append(nxt)
                seq = torch.cat([seq, torch.tensor([[nxt]])], dim=1)
        assert cached == plain, loops
    with torch.no_grad(), model.adapters_off():
        hf = lm.generate(ids, max_new_tokens=8, do_sample=False, pad_token_id=0)[0, 12:].tolist()
        assert K.generate(model, ids, 1, max_new=8, stops=set()) == hf
    assert K.generate(model, ids, 2, max_new=8, stops={cached[0]}) == cached[:1]      # a stop ends it


def test_a_draw_keeps_only_what_top_k_and_top_p_allow_and_is_repeatable():
    """Codeagent's sampled turns: a draw kept to the likeliest token is greedy, one seed draws the same twice, and a
    token top-k or top-p removes is never drawn."""
    torch = pytest.importorskip("torch")
    import a64_retrofit as R

    model = R.build_looped(_tiny(), split=(1, 3))
    ids = torch.randint(0, 64, (1, 12), generator=torch.Generator().manual_seed(2))
    greedy = K.generate(model, ids, 2, max_new=8, stops=set())
    one = K.generate(model, ids, 2, max_new=8, stops=set(), sample=(1.0, 1.0, 1, torch.Generator().manual_seed(0)))
    tiny_p = K.generate(model, ids, 2, max_new=8, stops=set(), sample=(1.0, 1e-6, 0, torch.Generator().manual_seed(0)))
    assert one == greedy and tiny_p == greedy
    hot = [K.generate(model, ids, 2, max_new=8, stops=set(), sample=(5.0, 1.0, 0, torch.Generator().manual_seed(s)))
           for s in (0, 0, 1)]
    assert hot[0] == hot[1] and hot[0] != greedy
    logits = torch.tensor([[4.0, 3.0, 0.0, -1.0]])
    drawn = {K.pick(logits, (10.0, 1.0, 2, torch.Generator().manual_seed(s))) for s in range(200)}
    assert drawn == {0, 1}                                                    # top-k 2 keeps the two likeliest
    nucleus = {K.pick(logits, (1.0, 0.7, 0, torch.Generator().manual_seed(s))) for s in range(200)}
    assert nucleus == {0}                                     # softmax 0.72, 0.27, ...: the first alone covers 0.7


def test_checkpointed_block_passes_give_the_same_gradients():
    """Recomputing each block and coda pass in the backward changes memory, not the result: the loss and every
    trained gradient match the plain pass, past the truncation too."""
    torch = pytest.importorskip("torch")
    import a64_retrofit as R

    ids = torch.randint(0, 64, (2, 16))
    grads = []
    for checkpoint in (False, True):
        model = R.build_looped(_tiny(), split=(1, 3), seed=0)
        with torch.no_grad():
            model.bridge.prelude_proj.weight.normal_(0, 0.2, generator=torch.Generator().manual_seed(3))
        hs = model(ids[:, :-1], 3, at=None, last_only=True, head=False, grad_last=2, checkpoint=checkpoint)[0]
        loss = K.chunked_loss(hs, model.lm.lm_head, ids[:, 1:], chunk=4)
        loss.backward()
        grads.append((float(loss), [p.grad.clone() for p in model.parameters() if p.requires_grad]))
    assert grads[0][0] == pytest.approx(grads[1][0], abs=1e-6)
    assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(grads[0][1], grads[1][1]))


def test_a_heat_stop_in_generation_keeps_its_replies_and_exits_resumable(tmp_path, monkeypatch):
    """jepa-r4's cold read of the long run (2026-11-10): `generate_bars` did not catch the governor's stop, so a heat
    stop in a generation step was a traceback and exit 1, not the resumable exit training gives. The replies written
    before it are kept, and the same command answers the rest."""
    pytest.importorskip("torch")
    import codegen as G
    import thermal_probe as TP

    class Tok:
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [1, 2, 3]}

        def apply_chat_template(self, messages, **kw):
            return messages[-1]["content"]

        def decode(self, ids, skip_special_tokens=True):
            return "reply"

    monkeypatch.setattr(K, "ROOT", tmp_path)
    monkeypatch.setattr(K, "load_looped", lambda *a, **k: SimpleNamespace(model=None, tok=Tok(), stops={9}, base="tiny", train="adapter",
                                                                         state={"step": 5}))
    monkeypatch.setattr(K, "separator_id", lambda tok, stops: None)
    monkeypatch.setattr(G, "prompts_of", lambda sets, limit: [{"set": "s", "task_id": f"T/{i}", "prompt": "p"} for i in range(4)])
    calls = []

    def hot(model, ids, k, **kw):
        calls.append(k)
        if len(calls) == 3:
            raise TP.Overheat("CPU at 99 C")
        return [7, 9]

    monkeypatch.setattr(K, "generate", hot)
    args = SimpleNamespace(work="w", device="cpu", guard=False, seed=0, base="tiny", train="adapter", cool_at=95.0, cool_to=90.0,
                           stop_on_eot=False, prompts_file="", sets="s", limit=0, read_loops="1,2", replies="r", max_new=8)
    assert K.generate_bars(args) == K.OVERHEAT_EXIT                       # the third decode stopped on heat
    done = (tmp_path / "r-loops1.jsonl").read_text().splitlines()
    assert len(done) == 2 and not (tmp_path / "r-loops2.jsonl").exists()
    monkeypatch.setattr(K, "generate", lambda model, ids, k, **kw: [7, 9])
    assert K.generate_bars(args) == 0                                     # the same command goes on from them
    assert len((tmp_path / "r-loops1.jsonl").read_text().splitlines()) == 4
    assert len((tmp_path / "r-loops2.jsonl").read_text().splitlines()) == 4


def test_a_resume_refuses_a_work_directory_saved_under_another_recipe(tmp_path, monkeypatch):
    """2026-11-10: G4's re-registered run named the directory its broken run had FINISHED in, and --resume took that
    state with no look: it would have trained nothing and read the dead model again. A save under another recipe is
    refused; the same recipe split by --until resumes as before (the test below)."""
    pytest.importorskip("torch")
    monkeypatch.setattr(K, "ROOT", tmp_path)
    _data(tmp_path, code_tokens=4_000, text_tokens=2_000)
    root = tmp_path / "data"
    assert K.run(_args(root, tmp_path / "old", loops_fixed=2), lm=_tiny()) == 0          # the finished earlier run
    with pytest.raises(SystemExit, match="another recipe .*loops_fixed"):
        K.run(_args(root, tmp_path / "old", resume=True), lm=_tiny())                    # the re-run, another recipe
    with pytest.raises(SystemExit, match="another recipe .*steps"):
        K.run(_args(root, tmp_path / "old", loops_fixed=2, steps=9, resume=True), lm=_tiny())
    assert K.run(_args(root, tmp_path / "old", loops_fixed=2, resume=True), lm=_tiny()) == 0   # its own recipe: goes on


@pytest.mark.parametrize("train", ["adapter", "block"])
def test_a_resumed_run_reaches_the_weights_a_straight_one_does(tmp_path, monkeypatch, train):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(K, "ROOT", tmp_path)
    _data(tmp_path, code_tokens=4_000, text_tokens=2_000)
    root = tmp_path / "data"
    assert K.run(_args(root, tmp_path / "straight", train=train), lm=_tiny()) == 0
    assert K.run(_args(root, tmp_path / "split", train=train, until=3), lm=_tiny()) == 0
    assert K.run(_args(root, tmp_path / "split", train=train, resume=True), lm=_tiny()) == 0
    a = torch.load(tmp_path / "straight" / "state.pt", weights_only=False)
    b = torch.load(tmp_path / "split" / "state.pt", weights_only=False)
    assert a["step"] == b["step"] == 6 and a["trained"].keys() == b["trained"].keys()
    assert all(torch.equal(a["trained"][k], b["trained"][k]) for k in a["trained"])
    rep = json.loads((tmp_path / "straight" / "report.json").read_text())
    assert [r["step"] for r in rep["readings"]] == [0, 3, 6] and rep["trained_params"] > 0
    first = rep["readings"][0]
    assert first["loops"]["1"] == rep["base_one_pass"] and first["loop_one_cost"] == 0.0   # untrained: loop one is the base


def test_a_heat_stop_saves_the_last_completed_step_and_a_resume_reaches_the_straight_weights(tmp_path, monkeypatch):
    """The laptop's governor can stop a run inside a step. What is saved is the last completed step, so --resume goes
    on to the weights a straight run reaches."""
    torch = pytest.importorskip("torch")
    import thermal_probe as TP

    monkeypatch.setattr(K, "ROOT", tmp_path)
    _data(tmp_path, code_tokens=4_000, text_tokens=2_000)
    root = tmp_path / "data"
    assert K.run(_args(root, tmp_path / "straight"), lm=_tiny()) == 0
    forwards = {"n": 0}

    class Hot:                                          # stops on the 15th governed forward, part-way through the run
        def __init__(self, **kw):
            pass

        def attach(self, lm):
            def tick(module, inputs):
                forwards["n"] += 1
                if forwards["n"] == 15:
                    raise TP.Overheat("too hot")
            lm.get_input_embeddings().register_forward_pre_hook(tick)

    monkeypatch.setattr(TP, "ThermalGovernor", Hot)
    assert K.run(_args(root, tmp_path / "hot", guard=True), lm=_tiny()) == K.OVERHEAT_EXIT
    stopped = torch.load(tmp_path / "hot" / "state.pt", weights_only=False)
    assert 0 < stopped["step"] < 6 and stopped["step"] == stopped["report"]["completed"]
    assert "too hot" in stopped["report"]["stopped"]
    assert K.run(_args(root, tmp_path / "hot", resume=True), lm=_tiny()) == 0
    a = torch.load(tmp_path / "straight" / "state.pt", weights_only=False)
    b = torch.load(tmp_path / "hot" / "state.pt", weights_only=False)
    assert a["step"] == b["step"] == 6 and all(torch.equal(a["trained"][k], b["trained"][k]) for k in a["trained"])


@pytest.mark.parametrize("train", ["adapter", "block"])
def test_a_step_moves_what_trains_and_nothing_else(tmp_path, monkeypatch, train):
    """A run whose gradient never reached its parameters would still resume identically; this is the check that it
    does reach them, at a loop count past the truncation too (`--loops-fixed` 3 with the last loop alone kept)."""
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(K, "ROOT", tmp_path)
    monkeypatch.setattr(K, "GRAD_LAST", 1)
    _data(tmp_path, code_tokens=4_000, text_tokens=2_000)
    lm = _tiny()
    before = {n: p.detach().clone() for n, p in lm.named_parameters()}
    head = lm.lm_head.weight.detach().clone()                  # tied to the embedding, so listed under its name
    assert K.run(_args(tmp_path / "data", tmp_path / "w", train=train, steps=1, loops_fixed=3), lm=lm) == 0
    state = torch.load(tmp_path / "w" / "state.pt", weights_only=False)
    moved = [n for n, t in state["trained"].items() if n.startswith("lm.") and n[3:] in before
             and not torch.equal(t, before[n[3:]])]
    lora = [n for n, t in state["trained"].items() if n.endswith(".b.weight") and t.abs().sum() > 0]
    assert (lora if train == "adapter" else moved), "nothing that trains moved"
    assert torch.equal(lm.lm_head.weight, head)                                           # the head stays frozen
    assert torch.equal(lm.model.layers[0].mlp.up_proj.weight, before["model.layers.0.mlp.up_proj.weight"])  # prelude
