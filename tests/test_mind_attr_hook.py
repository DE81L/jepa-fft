"""Row A14, M4: the attribute check's plumbing through `Mind` (``attr_check``), `eval_mind` and the tau file.

Numpy only. A ``Mind`` whose encoder and reader are lookups over a fixture's own sentences, and a
hand-made probe that reads the attribute off one key dimension per sentence, so every verdict is
known by construction. The mutants: a check that always keeps (tau 0) equals the off arm answer for
answer, and a wrong tau rejects a right answer.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jepa.mind import attr as AT  # noqa: E402
from jepa.mind.memory import LatentMemory, MemoryConfig  # noqa: E402
from jepa.mind.system import Answer, Mind  # noqa: E402
from jepa.mind.types import Encoded  # noqa: E402

IDK = "I don't know"
ATTRS = ["job", "city", "name"]
TOLD = ["My neighbour Garrow works as a baker.", "My neighbour Garrow lives in Pellmarsh.",
        "My sister is called Ysolde.", "My uncle Corvan works as a saddler."]
TOLD_ATTR = ["job", "city", "name", "job"]
# question -> (what the reader says, the told sentence it must see, the attribute asked).
# The neighbour's town is answered with his job: the same person's other attribute.
SAYS = {"What does my neighbour do for a living?": ("baker", 0, "job"),
        "Where does my neighbour live?": ("baker", 0, "city"),
        "What is my sister called?": ("Ysolde", 2, "name"),
        "Where does my uncle live?": ("saddler", 3, "city")}
QUESTIONS = list(SAYS)
D = 16


def _key(t: str) -> np.ndarray:
    key = np.full(D, 0.05, np.float32)
    if t in TOLD:
        key[TOLD.index(t)] = 1.0
    else:
        key[8 + QUESTIONS.index(t)] = 1.0
        key[SAYS[t][1]] = 0.8      # leans at the sentence the reader needs, so recall brings it
    return key / np.linalg.norm(key)


class LookupEncoder:
    d_key, K, d_lat = D, 1, D
    encoder_id = "attr-fixture/1"

    def __init__(self):
        self.calls = 0

    def encode(self, texts, *, as_query: bool = False):
        self.calls += 1
        out = []
        for t in texts:
            z = np.zeros((1, D), np.float16)
            if t in TOLD:
                z[0, TOLD.index(t)] = 1.0
            out.append(Encoded(key=_key(t), latents=z))
        return out


class LookupReader:
    def __init__(self):
        self.asked: list[str] = []

    def answer(self, question, memories, *, max_new_tokens: int = 24) -> str:
        self.asked.append(question)
        seen = {int(np.asarray(z, np.float32)[0].argmax()) for z in memories}
        said, need, _ = SAYS[question]
        return said if need in seen else IDK

    def reconstruct(self, latents, *, max_new_tokens: int = 48) -> str:
        return TOLD[int(np.asarray(latents, np.float32)[0].argmax())]


def hand_probe(question_attr=None) -> AT.AttrProbe:
    """Entry head: sentence dimension i -> its attribute. Question head: question dimension 8+j ->
    the attribute it asks (or ``question_attr`` for every question: the wrong-probe mutant)."""
    A = len(ATTRS)
    wq, we = np.zeros((D, A), np.float32), np.zeros((D, A), np.float32)
    for i, a in enumerate(TOLD_ATTR):
        we[i, ATTRS.index(a)] = 40.0
    for j, q in enumerate(QUESTIONS):
        wq[8 + j, ATTRS.index(question_attr or SAYS[q][2])] = 40.0
    return AT.AttrProbe(ATTRS, wq, np.zeros(A), we, np.full(A, -8.0), np.zeros(D), np.ones(D), {})


def mind(**kw) -> Mind:
    encoder = LookupEncoder()
    memory = LatentMemory(D, config=MemoryConfig(), encoder_id=encoder.encoder_id)
    kw.setdefault("k", 8)
    m = Mind(encoder, LookupReader(), memory, recall_min_sim=-1.0, sleep_every=None, **kw)
    for line in TOLD:
        m.tell(line)
    return m


FIELDS = ("text", "abstained", "question", "hops", "p_abstain", "second_look", "reconstructed", "answerer",
          "corrected", "correction", "bind_rejected", "bind")


def _view(answers):
    return [tuple(getattr(a, f) for f in FIELDS) + (tuple(r.entry_id for r in a.recalled),) for a in answers]


def test_the_check_refuses_the_same_persons_other_attribute():
    m = mind(bind_check=True, attr_check=True, attr_path=hand_probe(), attr_tau=0.5)
    got = {a.question: a for a in m.ask_many(QUESTIONS)}
    town = got["Where does my neighbour live?"]
    assert town.text == IDK and town.abstained is True and town.attr_rejected is True
    assert town.bind_rejected is False, "the binding check keeps it: the line names the neighbour"
    assert town.attr["draft"] == "baker" and town.attr["reason"] == AT.REJECTED and town.attr["asked"] == "city"
    assert town.attr["carriers"] and all(s < 0.5 for s in town.attr["scores"])
    job = got["What does my neighbour do for a living?"]
    assert job.text == "baker" and job.attr_rejected is False and job.attr["reason"] == AT.KEPT_AGREES
    assert got["What is my sister called?"].text == "Ysolde"
    # The uncle's town answered with his job: the binding check keeps it, this check refuses it.
    assert got["Where does my uncle live?"].attr_rejected is True
    assert m.stats()["attr_check"]["tau"] == 0.5


def test_a_binding_rejection_is_not_judged_again():
    """The binding check runs first; its refusal is a refusal, which this check never judges."""
    probe = hand_probe()
    m = mind(bind_check=True, attr_check=True, attr_path=probe, attr_tau=0.5)

    import jepa.mind.bind as bind
    real = bind.check
    bind.check = lambda q, a, e: {**real(q, a, e), "kept": False, "reason": bind.REJECTED}
    try:
        got = m.ask_many(QUESTIONS)
    finally:
        bind.check = real
    assert all(a.bind_rejected is True for a in got if a.bind_rejected is not None)
    assert all(a.attr_rejected is None and a.attr is None for a in got)


def test_off_is_the_path_as_it_was():
    off = mind(bind_check=True)
    got = off.ask_many(QUESTIONS)
    assert all(a.attr_rejected is None and a.attr is None for a in got)
    assert "attr_check" not in off.stats() and off.attr_probe is None
    em = _script("eval_mind")
    assert all(em.attr_fields(a, scores=True) == {} for a in got)


def test_mutant_tau_zero_always_keeps_and_equals_the_off_arm():
    off = _view(mind(bind_check=True).ask_many(QUESTIONS))
    on = mind(bind_check=True, attr_check=True, attr_path=hand_probe(), attr_tau=0.0)
    got = on.ask_many(QUESTIONS)
    assert _view(got) == off
    assert all(a.attr_rejected is False for a in got if a.attr is not None)
    assert any(a.attr is not None for a in got), "record-only must still score"


def test_mutant_a_wrong_tau_or_a_wrong_probe_rejects_a_right_answer():
    q = "What does my neighbour do for a living?"
    assert mind(attr_check=True, attr_path=hand_probe(), attr_tau=0.5).ask(q).text == "baker"
    too_high = mind(attr_check=True, attr_path=hand_probe(), attr_tau=1.01).ask(q)
    assert too_high.text == IDK and too_high.attr_rejected is True
    wrong = mind(attr_check=True, attr_path=hand_probe(question_attr="city"), attr_tau=0.5).ask(q)
    assert wrong.text == IDK and wrong.attr_rejected is True


def test_a_rejection_does_not_take_a_second_look():
    m = mind(attr_check=True, attr_path=hand_probe(), attr_tau=0.5, second_look=True, k=1)
    got = m.ask("Where does my neighbour live?")
    assert got.attr_rejected is True and got.second_look is False
    assert m.reader.asked.count("Where does my neighbour live?") == 1


def test_the_check_needs_its_probe_and_its_tau(tmp_path):
    with pytest.raises(ValueError):
        mind(attr_check=True, attr_path=hand_probe())
    with pytest.raises(ValueError):
        mind(attr_check=True, attr_tau=0.1)
    path = hand_probe().save(tmp_path / "p.npz")
    assert mind(attr_check=True, attr_path=str(path), attr_tau=0.5).ask(QUESTIONS[1]).attr_rejected is True


@pytest.mark.parametrize("prefix", ["", "Represent this sentence for searching relevant passages: "])
def test_the_hooks_keys_are_the_encoders_keys(prefix):
    """The probe is fitted on `encode(...).key`; the hook reads the backbone directly (no content
    pass). Under torch, on a random tiny BERT: the two must be the same vectors, prefix included."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import AutoTokenizer, BertConfig, BertModel

    from jepa.mind.encoder import Backbone, Compressor, MindEncoder

    btok = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        bert = BertModel(BertConfig(vocab_size=len(btok), hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                                    intermediate_size=64, max_position_embeddings=128))
        comp = Compressor(d_in=32, d_model=32, K=2, n_layers=1, n_heads=2, ffn_mult=2)
    enc = MindEncoder(Backbone(bert, btok, name="tiny-random-bert", pooling="cls", max_len=48), comp, batch_size=2,
                      query_prefix=prefix)
    m = Mind(enc, LookupReader(), LatentMemory(32, config=MemoryConfig(), encoder_id=enc.encoder_id),
             recall_min_sim=-1.0, sleep_every=None)
    texts = ["My neighbour Garrow works as a baker.", "Where does my neighbour live?", "Hi.", "A much longer line, "
             "with several clauses, so the batch pads."]
    for q in (False, True):
        want = np.stack([e.key for e in enc.encode(texts, as_query=q)])
        assert np.allclose(m._attr_keys(texts, q), want, atol=1e-5)


# ----- the records and the tau file ----------------------------------------------------------------


def _script(name: str):
    sys.path.insert(0, str(ROOT / "scripts"))
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_limit_complement_is_what_the_draw_leaves_out(tmp_path):
    """Gate 1′'s fresh data: disjoint from the seeded --limit draw, and the two together are every
    episode; off, the draw is what it was."""
    em = _script("eval_mind")
    path = tmp_path / "eps.jsonl"
    path.write_text("".join(json.dumps({"id": f"ep-{i}", "lines": [{"t": 0, "type": "fact", "text": f"x{i}",
                                                                     "fact_id": "f1"}],
                                        "questions": [{"question": "q", "answers": ["x"], "kind": "single",
                                                       "support": ["f1"]}]}) + "\n" for i in range(11)))
    drawn = [u.uid for u in em.read_episodes(path, limit=5, seed=0)]
    left = [u.uid for u in em.read_episodes(path, limit=5, seed=0, complement=True)]
    assert len(drawn) == 5 and len(left) == 6 and not set(drawn) & set(left)
    assert set(drawn) | set(left) == {f"ep-{i}" for i in range(11)}
    assert left == sorted(left, key=lambda u: int(u.split("-")[1])), "file order"
    import random
    order = list(range(11))
    random.Random(0).shuffle(order)
    assert drawn == [f"ep-{i}" for i in sorted(order[:5])]
    with pytest.raises(ValueError):
        em.read_episodes(path, complement=True)
    with pytest.raises(ValueError):
        em.read_episodes(path, limit=20, complement=True)
    with pytest.raises(SystemExit):
        em.parse_args(["--checkpoint", "c", "--json", "j", "--limit-complement"])
    assert em.parse_args(["--checkpoint", "c", "--json", "j"]).limit_complement is False


def test_attr_fields():
    em = _script("eval_mind")
    audit = {"draft": "baker", "reason": AT.REJECTED, "top": 0.9, "best": 0.01, "scores": [0.01], "asked": "city",
             "tau": 0.5, "carriers": [0]}
    a = Answer(text=IDK, abstained=True, attr_rejected=True, attr=audit)
    assert em.attr_fields(a) == {"attr_rejected": True, "attr_reason": AT.REJECTED, "attr_draft": "baker"}
    full = em.attr_fields(a, scores=True)
    assert full["attr_scores"] == [0.01] and full["attr_top"] == 0.9 and full["attr_best"] == 0.01


def test_resolve_tau(tmp_path):
    assert AT.resolve_tau(None) == (None, None)
    assert AT.resolve_tau("0.25") == (0.25, None)
    f = tmp_path / "tau.json"
    f.write_text(json.dumps({"tau": {"value": 0.0123}}))
    tau, src = AT.resolve_tau(f"@{f}")
    assert tau == 0.0123 and src["path"] == str(f) and len(src["sha256"]) == 64
    f.write_text(json.dumps({"tau": {"value": None}}))
    with pytest.raises(ValueError):
        AT.resolve_tau(f"@{f}")
    with pytest.raises(ValueError):
        AT.resolve_tau(f"@{tmp_path / 'missing.json'}")
    # gate 1's work clause failed: tau is kept for the record, and the file is refused
    f.write_text(json.dumps({"tau": {"value": 0.01}, "go_to_test": False}))
    with pytest.raises(ValueError, match="go_to_test"):
        AT.resolve_tau(f"@{f}")
    f.write_text(json.dumps({"tau": {"value": 0.01}, "go_to_test": True}))
    assert AT.resolve_tau(f"@{f}")[0] == 0.01
