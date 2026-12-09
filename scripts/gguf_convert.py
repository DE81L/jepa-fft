#!/usr/bin/env python3
"""The Dory fork's ``convert_hf_to_gguf.py``, run with one check moved first (wall 2, hit 1; jepa-r4, 2026-11-10).

The fork's Llama vocab tries SentencePiece first and falls back to the BPE vocab on FileNotFoundError
(`conversion/llama.py`). But `TextModel._create_vocab_sentencepiece` (`conversion/base.py`) imports ``sentencepiece``
BEFORE it checks for ``tokenizer.model``. The laptop's venv has no ``sentencepiece``, so the import raised
ModuleNotFoundError, which that fallback does not catch, and converting MiniCPM5-2B failed (job
20261110-125429-4104). The model ships a BPE ``tokenizer.json`` and no ``tokenizer.model``, so it never uses
SentencePiece. Installing a package is user-gated here.

So this checks for the file first, raising the FileNotFoundError the fallback expects, and otherwise calls the fork's
own method. It then runs the fork's script as ``__main__`` with the given arguments. Nothing else changes. A stub
module named ``sentencepiece`` would have been the wrong fix: transformers would then report the package as installed
in the same process.

    python3 scripts/gguf_convert.py <the fork's source dir> <convert_hf_to_gguf.py's own arguments...>
"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path


def ordered(original):
    """`TextModel._create_vocab_sentencepiece` with its file check before its import."""
    def _create_vocab_sentencepiece(self):
        path = Path(self.dir_model) / "tokenizer.model"
        if not path.is_file():
            raise FileNotFoundError(f"File not found: {path}")
        return original(self)
    return _create_vocab_sentencepiece


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        raise SystemExit("usage: gguf_convert.py <the fork's source dir> <convert_hf_to_gguf.py's arguments...>")
    fork = Path(argv[0]).resolve()
    script = fork / "convert_hf_to_gguf.py"
    sys.path[:0] = [str(fork), str(fork / "gguf-py")]
    from conversion import base                    # the module object the script imports next, patched once here
    base.TextModel._create_vocab_sentencepiece = ordered(base.TextModel._create_vocab_sentencepiece)
    sys.argv = [str(script), *argv[1:]]
    runpy.run_path(str(script), run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
