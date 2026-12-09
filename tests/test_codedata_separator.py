"""codedata.separator and a64_coderun.turn_end_ids_of (decision 93's MiniCPM5 port): the shards' document separator is
<|endoftext|> where a vocabulary has it and the eos otherwise, never the unknown id; the turn end is <|im_end|>."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import a64_coderun as K  # noqa: E402
import codedata as D  # noqa: E402


class Tok:
    def __init__(self, vocab: dict, eos: str | None = None, unk: int = 0):
        self._v, self.eos_token, self.unk = dict(vocab), eos, unk

    def get_vocab(self):
        return dict(self._v)

    def convert_tokens_to_ids(self, token):        # the trap: a missing token answers with the unknown id, an int
        return self._v.get(token, self.unk)


QWEN = Tok({"<|endoftext|>": 151643, "<|im_end|>": 151645, "a": 5}, eos="<|im_end|>")
MINICPM5 = Tok({"<s>": 0, "</s>": 1, "<|im_end|>": 130073, "<|im_start|>": 130072, "a": 5}, eos="</s>")
LLAMA_PLAIN = Tok({"<s>": 1, "</s>": 2, "a": 5}, eos="</s>")
NOTHING = Tok({"a": 5}, eos=None)


def test_the_separator_prefers_endoftext_then_the_eos_and_never_the_unknown_id():
    assert D.separator(QWEN) == (151643, "<|endoftext|>")
    assert D.separator(MINICPM5) == (1, "</s>")
    assert QWEN.convert_tokens_to_ids("<|endoftext|>") == 151643
    assert MINICPM5.convert_tokens_to_ids("<|endoftext|>") == 0        # what the old check would have taken
    with pytest.raises(SystemExit, match="neither"):
        D.separator(NOTHING)


def test_turn_end_ids_follow_the_tokenizer_and_refuse_a_template_without_im_end():
    assert K.turn_end_ids_of(QWEN) == (151643, 151645)
    assert K.turn_end_ids_of(MINICPM5) == (1, 130073)
    with pytest.raises(SystemExit, match="<\\|im_end\\|>"):
        K.turn_end_ids_of(LLAMA_PLAIN)
    with pytest.raises(SystemExit, match="one token"):
        K.turn_end_ids_of(Tok({"<|endoftext|>": 7, "<|im_end|>": 7}, eos="<|im_end|>"))


def test_the_decode_separator_is_only_added_where_it_is_not_a_stop_already():
    assert K.separator_id(QWEN, {151645}) == 151643               # Qwen: the pad-like separator is not a stop
    assert K.separator_id(MINICPM5, {1, 130073}) is None           # MiniCPM5: its separator is the eos, a stop
    assert K.separator_id(NOTHING, set()) is None
