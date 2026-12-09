"""Argparse helpers so a list flag can be written either way.

Why this exists. Every run script takes list-valued flags (``--seeds 0 1 2``,
``--retrievers recency lexical encoder``) written with argparse's ``nargs="+"``. The
relay's allowlist (`tools/relay/jobs.py`) matches each flag against exactly one value
pattern, on purpose: the argument vector goes straight to execve with no shell, and
letting a flag take an unbounded number of following tokens would make the allowlist
much harder to reason about. So a space-separated list cannot be sent through the
relay -- the extra tokens arrive as stray positionals and are refused.

The fix is on the script's side rather than the allowlist's: accept a comma-separated
list as one token as well. ``--seeds 0 1 2`` by hand and ``--seeds 0,1,2`` through the
relay mean the same thing, and nothing about the allowlist is loosened. Three scripts
were written before this existed and each cost a failed job to discover
(2026-09-10); anything new should use these from the start.

    ap.add_argument("--seeds", type=csv_list(int), nargs="+", default=[[0]])
    ap.add_argument("--gates", type=csv_list(str, choices=GATE_NAMES), nargs="+", default=[list(GATE_NAMES)])
    ...
    args.seeds = flatten(args.seeds)
"""
from __future__ import annotations

import argparse
from typing import Callable, Iterable, Sequence


def csv_list(cast: Callable[[str], object] = str, choices: Iterable[object] | None = None):
    """An argparse ``type`` that turns one token into a list, splitting on commas.

    ``choices`` is validated here rather than by argparse, because argparse would
    compare its whole list value against the choices and always fail. The error names
    the offending value and the allowed set, the way argparse's own would.
    """
    allowed = None if choices is None else list(choices)

    def parse(text: str) -> list:
        out = []
        for part in text.replace(" ", ",").split(","):
            if not part:
                continue
            try:
                value = cast(part)
            except (TypeError, ValueError) as exc:
                raise argparse.ArgumentTypeError(f"{part!r} is not a valid value: {exc}") from None
            if allowed is not None and value not in allowed:
                raise argparse.ArgumentTypeError(
                    f"invalid choice: {value!r} (choose from {', '.join(repr(c) for c in allowed)})")
            out.append(value)
        if not out:
            raise argparse.ArgumentTypeError(f"no values in {text!r}")
        return out

    return parse


def flatten(groups: Sequence, unique: bool = True) -> list:
    """``nargs="+"`` over ``csv_list`` gives a list of lists; a run wants one list.

    Order is the order given, duplicates dropped by default, because every use here is
    a set of things to run and running one twice is never what was meant.
    """
    seen, out = set(), []
    for group in groups:
        for value in (group if isinstance(group, list) else [group]):
            if unique:
                if value in seen:
                    continue
                seen.add(value)
            out.append(value)
    return out


__all__ = ["csv_list", "flatten"]
