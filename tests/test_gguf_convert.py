"""gguf_convert: the fork's converter run with its SentencePiece check first, so a BPE model reaches the BPE vocab
without the sentencepiece package (wall 2 hit 1's second run, 2026-11-10)."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts")]

import gguf_convert as G  # noqa: E402

# a fake fork with the shape that failed: the SentencePiece vocab imports a missing module BEFORE its file check, and
# the vocab chain falls back to BPE on FileNotFoundError alone (the fork's conversion/llama.py)
BASE = '''
from pathlib import Path
class TextModel:
    def __init__(self, dir_model):
        self.dir_model = Path(dir_model)
    def _create_vocab_sentencepiece(self):
        import a_package_this_machine_does_not_have  # noqa: F401
        raise AssertionError("unreachable")
'''
SCRIPT = '''
import sys
from conversion.base import TextModel
model = TextModel(sys.argv[1])
try:
    model._create_vocab_sentencepiece()
    vocab = "sentencepiece"
except FileNotFoundError:
    vocab = "bpe"
open(sys.argv[2], "w").write(vocab)
'''


def fake_fork(tmp: Path) -> Path:
    fork = tmp / "fork"
    (fork / "conversion").mkdir(parents=True)
    (fork / "gguf-py").mkdir()
    (fork / "conversion" / "__init__.py").write_text("")
    (fork / "conversion" / "base.py").write_text(BASE)
    (fork / "convert_hf_to_gguf.py").write_text(SCRIPT)
    return fork


def test_a_bpe_model_reaches_the_bpe_vocab_through_the_wrapper(tmp_path):
    fork, model, out = fake_fork(tmp_path), tmp_path / "model", tmp_path / "vocab.txt"
    model.mkdir()                                      # a tokenizer.json model: no tokenizer.model
    got = subprocess.run([sys.executable, str(ROOT / "scripts" / "gguf_convert.py"), str(fork), str(model), str(out)],
                         capture_output=True, text=True, cwd=str(fork))
    assert got.returncode == 0, got.stderr
    assert out.read_text() == "bpe"
    # the mutant: the fork's own script, run directly, fails the way the laptop's run did
    direct = subprocess.run([sys.executable, str(fork / "convert_hf_to_gguf.py"), str(model), str(out)],
                            capture_output=True, text=True, cwd=str(fork))
    assert direct.returncode != 0 and "ModuleNotFoundError" in direct.stderr


def test_a_sentencepiece_model_still_takes_the_forks_own_method(tmp_path):
    called = []

    class Stub:
        def __init__(self, d):
            self.dir_model = d

    patched = G.ordered(lambda self: called.append(self) or "sp")
    with_model = tmp_path / "sp"
    with_model.mkdir()
    (with_model / "tokenizer.model").write_bytes(b"x")
    assert patched(Stub(with_model)) == "sp" and len(called) == 1      # the file is there: the fork's method runs
    try:
        patched(Stub(tmp_path))                                         # no file: the fallback's own exception
        raise AssertionError("no FileNotFoundError")
    except FileNotFoundError:
        assert len(called) == 1                                         # and the import was never reached
