#!/usr/bin/env python3
"""The coder app's docs memory, decision 89's product half.

The staleness claim (decision 89; `docs/log/codemem-stale-full-minicpm5-2b.json`) found that a frozen base, shown fresh
documentation through R3's search, writes code for APIs it does not know. Here the person points the app at a folder of
their own docs, and each task's first message carries R3's picks from it. The search is the one the claim's memory arm
used (`a55_simple.unit_scores` and `pick_hybrid`, k 8), over the same key (`codemem_gen.cpu_keys`). The page shows which
docs were picked and how each scored, so a wrong pick can be seen. The claim measured the search and single-shot code;
the agent's message layout here is the app's own.

A doc is one paragraph of a .md, .rst or .txt file, split at blank lines, so a long page offers its parts rather than
one block. Each keeps its file's path relative to the folder, for the page.
"""
from __future__ import annotations

import re
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import a55_simple as R3  # noqa: E402  the claim's search

SUFFIXES = (".md", ".rst", ".txt")
SKIP = {".git", ".venv", "venv", "node_modules", "__pycache__"}
LIMIT_BYTES = 8 << 20                  # a folder with more docs than this is refused: it is not a person's notes
PIECE = 2000                           # characters: a longer paragraph is cut, so one doc cannot fill the message


def paragraphs(text: str) -> list[str]:
    """The text's paragraphs, split at blank lines. A paragraph longer than PIECE is cut at a line end where it has
    one."""
    out = []
    for block in re.split(r"\n\s*\n", text):
        block = block.strip()
        while len(block) > PIECE:
            cut = block.rfind("\n", 0, PIECE)
            cut = cut if cut > 0 else PIECE
            out.append(block[:cut].strip())
            block = block[cut:].strip()
        if block:
            out.append(block)
    return out


class Docs:
    """One folder of docs as R3's units, keyed by ``keys`` when searched."""

    def __init__(self, folder, keys) -> None:
        folder = Path(folder).expanduser().resolve()
        if not folder.is_dir():
            raise ValueError(f"{folder} is not a folder")
        files = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in SUFFIXES
                       and not any(part in SKIP for part in p.relative_to(folder).parts))
        if sum(p.stat().st_size for p in files) > LIMIT_BYTES:
            raise ValueError(f"{folder} holds more than {LIMIT_BYTES >> 20} MB of docs; give the app a smaller folder")
        self.folder, self.keys, self.units = folder, keys, []
        for p in files:
            at = datetime.fromtimestamp(p.stat().st_mtime, tz=timezone.utc)
            rel = p.relative_to(folder).as_posix()
            for n, text in enumerate(paragraphs(p.read_text(encoding="utf-8", errors="replace")), 1):
                address = f"{rel}#{n}"
                self.units.append({"address": address, "session": 0, "at": at, "user": text, "reply": None,
                                   "covers": {address}})
        if not self.units:
            raise ValueError(f"{folder} has no .md, .rst or .txt text")

    def picks(self, task: str, k: int = R3.K) -> list[dict]:
        """R3's picks for ``task``, best dense score first: each doc's source, that score, its text and its date (its
        file's time, the day only). The request is session 1, so no doc counts as recent history."""
        scores = R3.unit_scores(self.units, task, self.keys)
        chosen = R3.pick_hybrid(self.units, scores, 1, task, k=k, history=R3.HISTORY)
        return sorted(({"source": self.units[i]["address"], "score": round(float(scores[i]), 3),
                        "text": self.units[i]["user"], "at": self.units[i]["at"].date().isoformat()} for i in chosen),
                      key=lambda d: -d["score"])


def message(task: str, picks: list[dict], dated: bool = False) -> str:
    """The task, then the picked docs, each under its source; the task alone when nothing was picked. ``dated`` adds
    each doc's date to its source, the app-docs read's crack (`docs/log/app-docs-stale/read.json`: a doc's outdated
    twin beside it, undated). The attempt that dated them moved nothing (`docs/log/app-docs-dated/read.json`), so it
    stays off; it is kept so that attempt can be run again."""
    if not picks:
        return task
    notes = "\n\n".join(f"[{d['source']}{', ' + d['at'] if dated and d.get('at') else ''}]\n{d['text']}" for d in picks)
    return (f"{task}\n\nDocumentation from my notes, picked by search for this task (it may be incomplete or partly "
            f"off the point):\n\n{notes}")
