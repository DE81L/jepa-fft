"""External benchmarks adapted to the harness.

Each module turns somebody else's dataset into the ``Event`` / ``Evaluation`` items
``jepa.harness.run`` consumes, so a learner is scored on real data with the same code
path as on the synthetic stream. Pure Python: no numpy, no torch, so the adapters and
their tests run on the CPU-only VPS without the model environment.

Modules
-------
babi      bAbI task 1, single supporting fact (``docs/research/11-memory-benchmarks.md``).
babilong  BABILong qa1: the same facts buried in PG-19 prose, per context length.
"""
