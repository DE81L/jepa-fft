from jepa.stream import Event, StreamConfig, SyntheticStream
from jepa.text import CLS, FACT_TEMPLATES, KEY_TEMPLATES, PAD, TextWorld

SMALL = StreamConfig(n_entities=20, n_attrs=3, n_values=8, n_steps=300, wave_every=100, eval_every=50, seed=1)


def test_world_is_deterministic_and_complete():
    stream = SyntheticStream(SMALL)
    w1, w2 = TextWorld(stream.vocab, seed=3), TextWorld(stream.vocab, seed=3)
    assert w1.words == w2.words
    assert len(set(w1.ent_word.values())) == SMALL.n_entities
    assert len(set(w1.noise_word.values())) == SMALL.n_noise_tokens
    assert not set(w1.ent_word.values()) & set(w1.noise_word.values())


def test_every_rendering_tokenizes():
    stream = SyntheticStream(SMALL)
    world = TextWorld(stream.vocab)
    for item in stream:
        if not isinstance(item, Event):
            for q in item.queries:
                for t in range(len(KEY_TEMPLATES)):
                    ids = world.encode(world.query_text(q, t))
                    assert ids[0] == CLS and PAD not in ids and len(ids) <= world.max_len
            continue
        for t in range(len(FACT_TEMPLATES)):
            ids = world.encode(world.event_text(item, t))
            assert ids[0] == CLS and len(ids) <= world.max_len
            assert world.decode(ids[1:]) == world.event_text(item, t)


def test_key_rendering_distinguishes_facts_from_noise():
    stream = SyntheticStream(SMALL)
    world = TextWorld(stream.vocab)
    e, a = stream.vocab.entity_ids[0], stream.vocab.attr_ids[0]
    n0, n1 = stream.vocab.noise_ids[:2]
    assert world.key_text_for_tokens(e, a, 0) == world.key_text(e, a, 0)
    assert world.key_text_for_tokens(n0, n1) == f"{world.noise_word[n0]} {world.noise_word[n1]}"


def test_pad_masks():
    stream = SyntheticStream(SMALL)
    world = TextWorld(stream.vocab)
    ids, mask = world.pad([[1, 5, 6], [1, 7]])
    assert ids == [[1, 5, 6], [1, 7, PAD]]
    assert mask == [[True, True, True], [True, True, False]]
