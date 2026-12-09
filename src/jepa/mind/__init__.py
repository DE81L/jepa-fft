"""The integrated system: one latent memory you can tell things to and ask things of.

Everything under ``jepa`` before this package is a component measured on its own bench:
a gate on a symbolic stream, a sleep policy over integer values, a key scored on retrieval.
This package is the assembly (`docs/plan/endgame.md`). Text becomes a small set of latent
vectors at the edge, the memory gates, stores, consolidates and forgets those vectors and
never sees a token, and a reader turns recalled vectors back into words only when an answer
is asked for.

Import rule, the same one the rest of the package follows: ``types``, ``memory``, ``worth``
and ``data`` are numpy-only and import on the VPS system interpreter. ``encoder``, ``reader``
and ``system`` need torch and are imported lazily by whoever uses them, never from here.
"""
from .types import Encoded, Encoder, Reader, Recall, SleepReport, WriteResult  # noqa: F401
