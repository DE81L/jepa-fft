"""The argument specs, read by each script's argparse and by the relay's allowlist.

One declaration per argument. `argspec.py` explains why that matters and what its
construction-time checks do and do not catch; this file is the declarations themselves.

## Why the specs live here and not next to their scripts

`validate()` runs inside the installed agent at `~/.local/lib/jepa-agent`, which has no `jepa`
package and never imports a script. If `jobs.py` had to import `scripts/run_babilong.py` to learn
its arguments, it would pull in torch on the machine whose only job is to refuse malformed
commands. So the spec has to sit in a module both sides can read, and `selfupdate.py` globs
exactly `tools/relay/*.py` (not recursively -- keep these files flat).

The ergonomic cost is real: you open `run_babilong.py` and its arguments are not there. That is
the price of not having two copies, and the alternative -- a spec in the script plus a pattern
table in `jobs.py`, reconciled by a test -- is the arrangement that drifted five times in
production and 23 more times by 2026-09-18.

## Types are optional here, wire patterns are not

A `type=` is needed only by whoever builds a parser, which is always a script running from the
checkout with `src/` on `sys.path`. The agent reads `wire` and nothing else. So `csv_list` is
imported defensively: in the checkout it is the real one, and in the agent it degrades to a
callable that raises if anything ever tries to *parse* with it. This keeps one implementation of
`csv_list` (in `jepa.cliutil`, where CLAUDE.md says it lives) rather than a second copy here.

A default that needs the `jepa` package cannot be written here either -- `--data-root` used to
default to `str(bl.DATA_DIR)`. Those become `None` and are resolved after parsing, which is what
`--lengths` already did and is the better CLI shape anyway.
"""
from __future__ import annotations

# From `argspec`, never from `jobs`: `jobs` imports this module to build its migrated verbs, so
# importing it back would be a cycle. The wire vocabulary lives in `argspec` for that reason.
from argspec import (FLAG, MODEL_ID, NAMES, NUM, PATH_IN_REPO, UNIT_LIST, Arg, SpecError)

try:  # the checkout: scripts put src/ on sys.path before importing this module
    from jepa.cliutil import csv_list
except ImportError:  # the installed agent: wire patterns only, never a parser
    def csv_list(cast=str, choices=None):  # noqa: ARG001
        def _unavailable(_text):
            raise SpecError(
                "csv_list is unavailable in this process: it has no `jepa` package, so it can "
                "derive wire tables but cannot parse arguments. A script must run from the "
                "checkout with src/ on sys.path.")
        return _unavailable


# --------------------------------------------------------------------------------------------
# babilong -- the first verb migrated (2026-09-18).
#
# Chosen as the first slice because it exercises every feature the spec layer needs (flags,
# choices, a comma-list of floats, a repo path, a model id, artefact paths) at a size that can be
# checked by hand, and because it is not entangled with another script's defaults the way the
# gate trio is. The audit found `--lam` declared by the script and absent from the verb, so the
# adapter's loss weight could not be varied in the transfer test that scores it; declaring it
# once fixes that by construction.
#
# `--device` and `--data-root` are deliberately local-only (no `wire`): their defaults are
# correct on the laptop, and a remotely-settable data root is a path the agent has no reason to
# accept. That is the allowlist property -- omission is the denial.
# --------------------------------------------------------------------------------------------
BABILONG = [
    Arg("--lengths", type=csv_list(str), nargs="+", default=None, wire=NAMES, metavar="L",
        help="context lengths, default 0k 1k 2k 4k; any of the BABILong lengths"),
    Arg("--rows", type=int, default=None, wire=NUM,
        help="use only the first N rows of each length"),
    Arg("--reset", default="story", choices=("story", "never", "both"),
        wire=r"story|never|both"),
    Arg("--pooled-threshold", type=float, default=0.5, wire=NUM),
    # `NAMES` admits no `.`, so until 2026-09-18 **no threshold value was passable through the
    # relay at all** and the script's default was the only reachable setting. Found when a G1
    # transfer run needed a threshold suited to frozen-width keys and could not be given one:
    # the fourth instance in a week of the allowlist not expressing what the script supports,
    # and the first the drift test passed anyway, because it checked that a flag exists on both
    # sides and not that the values the script accepts can be sent. Under `--match-rule zscore`
    # these carry z values rather than cosines, which UNIT_LIST's [0, 9.999] range also covers.
    # Declaring the type and the pattern on one line is what makes this unrepeatable: `Arg`
    # refuses at import if the pattern cannot match the comma-joined default.
    Arg("--topic-thresholds", type=csv_list(float), nargs="+", default=[[0.9]], wire=UNIT_LIST,
        help="match thresholds to sweep; carries z values rather than cosines under "
             "--match-rule zscore"),
    Arg("--adapter-steps", type=int, default=600, wire=NUM),
    Arg("--batch", type=int, default=64, wire=NUM),
    Arg("--slot-dim", type=int, default=64, wire=NUM),
    # G1, the off-benchmark transfer test (`docs/log/new-encoder-adoption-gates.md`): score a key
    # trained elsewhere on a benchmark it never saw. The path is a checkpoint in the repo, so
    # PATH_IN_REPO already admits `checkpoints/`.
    Arg("--load-adapter", default=None, wire=PATH_IN_REPO,
        help="score a saved adapter here instead of training one on BabiWorld; this benchmark "
             "never saw its training data, which is the point"),
    Arg("--match-rule", default="absolute", choices=("absolute", "zscore"),
        wire=r"absolute|zscore",
        help="how the memory decides two events are the same thing. 'absolute' thresholds the "
             "cosine, which no retrieval training controls; 'zscore' standardises against the "
             "store's own spread and was measured worse for every key tried "
             "(docs/log/write-rule-result.md)"),
    Arg("--adapter-query-only", action="store_true", wire=FLAG,
        help="write frozen keys and read adapted ones, the placement a distilled key is trained "
             "under; applying it to both sides would measure the mismatch instead of the key"),
    # Declared by the script since it was written and absent from the verb until 2026-09-18, so
    # the adapter's SIGReg weight could be varied where the adapter is trained and not in the
    # transfer test that scores it -- the two arms of G1 could not be matched on it.
    Arg("--lam", type=float, default=1.0, wire=NUM),
    Arg("--seed", type=int, default=0, wire=NUM),
    Arg("--model", default="sentence-transformers/all-MiniLM-L6-v2", wire=MODEL_ID),
    Arg("--quick", action="store_true", wire=FLAG,
        help="lengths 0k 1k, 20 rows each, 150 adapter steps"),
    Arg("--no-torch", action="store_true", wire=FLAG,
        help="parser oracle rows only; skips everything that needs torch"),
    Arg("--md", default=None, wire=PATH_IN_REPO),
    Arg("--json", default=None, wire=PATH_IN_REPO),
    # Local-only, deliberately. Omission is the denial.
    Arg("--device", default="auto"),
    Arg("--data-root", default=None,
        help="default: the benchmark's own data directory, resolved after parsing because it "
             "cannot be named in a module the agent imports"),
]
