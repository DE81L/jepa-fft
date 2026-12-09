"""Render the symbolic stream as text with paraphrase templates (Level 4 in testing.md).

Every entity, attribute, value and noise token gets a word. Facts are rendered through
several templates so the same fact has several surface forms: these are the "views" the
encoder must become invariant to. Keys (entity plus attribute, no value) have their own
templates, phrased as questions or noun phrases. Noise keeps its garbage words.

Tokenization is whitespace on a fixed word vocabulary built deterministically from the
templates and the stream's vocabulary. Standard library only.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from .stream import Event, Query, Vocab

PAD, CLS, MASK = 0, 1, 2
SPECIALS = ("<pad>", "<cls>", "<mask>")

SYLLABLES = ["ka", "lo", "mi", "ren", "tu", "vo", "sa", "ne", "dor", "il", "pa", "zu", "fen", "ora", "bel", "ti", "gus", "wen"]
NOISE_SYLLABLES = ["zx", "qv", "kr", "px", "vg", "tz", "jq", "xk"]
ATTR_WORDS = ["colour", "city", "size", "job", "shape", "team", "sound", "taste"]
VALUE_WORDS = [
    "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet",
    "kilo", "lima", "mike", "november", "oscar", "papa", "quebec", "romeo", "sierra", "tango",
]

FACT_TEMPLATES = [
    "{ent} 's {attr} is {val} .",
    "the {attr} of {ent} is {val} .",
    "{ent} has {attr} {val} .",
    "for {ent} , the {attr} equals {val} .",
    "{attr} of {ent} : {val} .",
    "it is known that {ent} 's {attr} is now {val} .",
]
KEY_TEMPLATES = [
    "what is {ent} 's {attr} ?",
    "the {attr} of {ent}",
    "{ent} 's {attr}",
    "tell me the {attr} of {ent} .",
    "{attr} of {ent} ?",
]
NOISE_TEMPLATES = [
    "{a} {b} {c} .",
    "{a} {b} {c}",
    "{b} {a} {c} .",
]


def _names(n: int, syllables: list[str], rng: random.Random) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    while len(out) < n:
        k = rng.choice((2, 2, 3))
        name = "".join(rng.choice(syllables) for _ in range(k))
        if name not in seen:
            seen.add(name)
            out.append(name)
    return out


@dataclass
class TextWorld:
    """Words for every stream token plus a word-level tokenizer."""

    vocab: Vocab
    seed: int = 0

    def __post_init__(self) -> None:
        rng = random.Random(self.seed)
        v = self.vocab
        self.ent_word = dict(zip(v.entity_ids, _names(len(v.entity_ids), SYLLABLES, rng)))
        self.attr_word = {t: (ATTR_WORDS[i] if i < len(ATTR_WORDS) else f"attr{i}") for i, t in enumerate(v.attr_ids)}
        self.val_word = {t: (VALUE_WORDS[i] if i < len(VALUE_WORDS) else f"val{i}") for i, t in enumerate(v.value_ids)}
        self.noise_word = dict(zip(v.noise_ids, _names(len(v.noise_ids), NOISE_SYLLABLES, rng)))
        self.word_of = {**self.ent_word, **self.attr_word, **self.val_word, **self.noise_word}
        words: set[str] = set()
        for tpl in FACT_TEMPLATES + KEY_TEMPLATES + NOISE_TEMPLATES:
            for w in tpl.split():
                if not (w.startswith("{") and w.endswith("}")):
                    words.add(w)
        words.update(self.word_of.values())
        self.words = list(SPECIALS) + sorted(words)
        self.word2id = {w: i for i, w in enumerate(self.words)}
        self.vocab_size = len(self.words)
        self.max_len = 1 + max(len(t.split()) for t in FACT_TEMPLATES + KEY_TEMPLATES + NOISE_TEMPLATES)

    # ----- rendering ------------------------------------------------------------------

    def fact_text(self, e: int, a: int, v: int, template: int) -> str:
        return FACT_TEMPLATES[template % len(FACT_TEMPLATES)].format(ent=self.ent_word[e], attr=self.attr_word[a], val=self.val_word[v])

    def key_text(self, e: int, a: int, template: int) -> str:
        return KEY_TEMPLATES[template % len(KEY_TEMPLATES)].format(ent=self.ent_word[e], attr=self.attr_word[a])

    def noise_text(self, tokens: tuple[int, ...], template: int) -> str:
        w = [self.word_of.get(t, "<mask>") for t in tokens]
        while len(w) < 3:
            w.append(w[-1])
        return NOISE_TEMPLATES[template % len(NOISE_TEMPLATES)].format(a=w[0], b=w[1], c=w[2])

    def event_text(self, event: Event, template: int = 0) -> str:
        if getattr(event, "hard", False):
            # A hard-noise triple is a well-formed fact about a ghost entity and has to
            # read like one; see the same branch in english.py.
            return self.fact_text(*event.tokens, template)
        if event.kind == "noise":
            return self.noise_text(event.tokens, template)
        return self.fact_text(event.entity, event.attr, event.value, template)

    def query_text(self, query: Query, template: int = 0) -> str:
        return self.key_text(query.entity, query.attr, template)

    def key_text_for_tokens(self, t0: int, t1: int, template: int = 0) -> str:
        """Key rendering for any two context tokens: a proper key for facts, garbage for noise."""
        if self.vocab.is_entity(t0) and self.vocab.is_attr(t1):
            return self.key_text(t0, t1, template)
        return f"{self.word_of.get(t0, '<mask>')} {self.word_of.get(t1, '<mask>')}"

    # ----- tokenization ---------------------------------------------------------------

    def encode(self, text: str) -> list[int]:
        return [CLS] + [self.word2id[w] for w in text.split()]

    def decode(self, ids: list[int]) -> str:
        return " ".join(self.words[i] for i in ids if i != PAD)

    def pad(self, seqs: list[list[int]]) -> tuple[list[list[int]], list[list[bool]]]:
        n = max(len(s) for s in seqs)
        ids = [s + [PAD] * (n - len(s)) for s in seqs]
        mask = [[True] * len(s) + [False] * (n - len(s)) for s in seqs]
        return ids, mask


__all__ = ["CLS", "FACT_TEMPLATES", "KEY_TEMPLATES", "MASK", "NOISE_TEMPLATES", "PAD", "TextWorld"]
