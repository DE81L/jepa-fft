"""One declaration per argument, read by argparse and by the relay allowlist.

## The problem this removes

Until 2026-09-18 every script's interface existed twice: once as `add_argument` in the script,
once as a pattern in `jobs.py`'s verb table. 210 distinct flags across 34 argparse blocks against
178 hand-written allowlist entries. The two copies drifted five times in production and
`docs/log/audit-2026-09-18.md` found 23 more gaps, all of one shape -- the allowlist could not
express something its script accepts, so the only machine that can run the job could not be asked
for it. Every check built to catch that (the drift tests, the default-expressiveness check, the
pre-commit guard) is machinery for noticing that two hand-maintained copies disagree. The fix is
to have one copy.

## Why this file lives in tools/relay and not in src/jepa

``validate()`` runs inside the **installed agent** at ``~/.local/lib/jepa-agent``, which is a
separate deployment from the checkout and has no ``jepa`` package. A spec under ``src/jepa`` would
be unimportable at exactly the point where the security check happens. ``selfupdate.py`` globs
every ``*.py`` in ``tools/relay`` and import-checks the set via ``agent.py --print-verbs`` before
installing, so a module here ships and is validated automatically.

The cost, accepted deliberately: ``files_digest`` covers every ``*.py`` the agent carries, and it
is how ``jobctl status`` reports whether the laptop runs the code the repository holds. Help text
living here means a help-string edit churns that digest and prints a mismatch. That is tolerable
only because ``scripts/relay_submit.py --sync`` reinstalls as a matter of course and CLAUDE.md
mandates it. If the digest starts being ignored, split the help text out -- do not reintroduce a
second pattern table.

This module must stay **stdlib-only**, like ``jobs.py``. It never imports ``jepa.cliutil``: a
script passes ``type=csv_list(float)`` as a *value*, so the callable arrives without this module
knowing what it is.

## The security property, preserved exactly

``jobs.py`` says it: options are allowlisted, not denylisted, and "adding a flag here is a
deliberate act" -- which is why ``run_m6_suite.py``'s ``--python`` is absent and ``--python
/bin/sh`` is refused. So **``wire`` defaults to None, meaning not remotely reachable.** Declaring
an argument does not expose it; giving it a pattern does. The deliberate act survives, and moves
from "remember to edit a second file" to "write ``wire=`` on the line you are already writing".

## What construction-time validation catches, and what it does not

`Arg.__post_init__` refuses, at import:

1. a pattern that cannot match the argument's **own default** -- `--lr` was `NUM` (two decimal
   places) with a default of 1e-3, so the default was unsendable in any spelling and the smallest
   submittable rate was ten times it;
2. a pattern that cannot match a value in **`choices`**;
3. for a list-valued argument, a pattern that cannot match the **comma-joined** rendering -- the
   relay passes one token per flag on purpose, so `0.9,0.95` must match, which is what `NAMES`
   (no `.`) failed to do for `--topic-thresholds` and `GATE_NAMES` was invented for;
4. ``nargs`` greater than one **together with** a wire pattern -- `templama --years` is
   `nargs=2`, so no spelling of a year range could ever arrive: two tokens are two arguments.

Four of the five historical incidents are in that list. **It does not catch a domain that lives in
prose.** `--density-quantile` defaults to the string `"auto"` and also accepts a float in [0, 1],
a fact recorded only in its help text, so a pattern admitting `auto` and nothing else passes every
check here. The spec's contribution there is placing the pattern on the same line as the help that
documents the domain, where a mismatch is at least visible. Widening a pattern to a domain nobody
wrote down is still a human act.
"""
from __future__ import annotations

import argparse
import re
from dataclasses import dataclass, field


class SpecError(ValueError):
    """A declaration that cannot be satisfied. Raised at import, not at submission."""


# ---------------------------------------------------------------------------------------------
# Value patterns, kept small on purpose.
#
# Moved here from `jobs.py` on 2026-09-18 so that `specs.py` can use them without importing
# `jobs`, which imports `specs` -- the wire vocabulary belongs with the wire mechanism.
# `jobs.py` re-exports every name, so `jobs.NUM` and the rest keep resolving for the tests and
# for the unmigrated verb table. Verbatim move: these are security-relevant and their comments
# are the record of what each one cost.
# ---------------------------------------------------------------------------------------------
NUM = r"\d{1,6}(\.\d{1,2})?"
NAMES = r"[A-Za-z0-9_,\-]{1,300}"
# A comma-separated list of weights in [0, 1], for `--fusion-alphas`. `NAMES` admits no `.`
# and `NUM` is a single value, so neither can express it. Deliberately narrow: one digit, an
# optional three-place fraction, at most twelve of them.
UNIT_LIST = r"\d(\.\d{1,3})?(,\d(\.\d{1,3})?){0,11}"
# Gate names, which are the only list values in this file that carry a `+`:
# `surprise+density`, `surprise+density-or-recurrence`. `NAMES` cannot express them, so
# until 2026-09-16 **no combined gate could be submitted through the relay at all** -- the
# `gate` verb has had a `--gates` option the whole time and it silently rejected exactly the
# gates the M3 line is about. Same shape as the `longmemeval` verb missing `--train-split`:
# the allowlist could not express what the script supports, and nothing said so until someone
# tried. Still no `/`, no `.`, no whitespace, so it names nothing outside a gate.
GATE_NAMES = r"[A-Za-z0-9_,+\-]{1,300}"
# A learning rate. `NUM` stops at two decimal places, so it could not express **its own
# scripts' default of 1e-3 in any spelling**: the smallest rate submittable through the relay
# was 0.01, ten times the default, the default could not be pinned explicitly, and no sweep
# below it was possible. Found 2026-09-18 by the check in
# `tests/test_relay_allowlist_drift.py` that every allowlisted option must match the default
# its own script declares -- 110 (verb, option) pairs, and this was two of them. Admits
# `0.001`, `1e-3` and `3e-4`; still no sign, so a negative rate is not sendable.
RATE = r"\d{1,3}(\.\d{1,8})?([eE]-?\d{1,2})?"
PATH_IN_REPO = r"(docs|runs|checkpoints)/[A-Za-z0-9_./\-]{1,120}"
# A HuggingFace model id: `org/name`, which NAMES cannot express because it admits no `/`
# or `.`. Deliberately narrower than a path -- no leading slash, no `..`, one slash only --
# so it cannot name a file outside the model cache.
MODEL_ID = r"[A-Za-z0-9_\-]{1,60}/[A-Za-z0-9_.\-]{1,80}"
COMMITISH = r"[0-9a-f]{7,40}|[A-Za-z0-9._/\-]{1,64}"


def render(value) -> str | None:
    """The single token a caller would send for ``value``, or None if there is nothing to send.

    None and booleans render as nothing: a None default means "the script's behaviour without the
    option", which nobody types, and a boolean is a flag rather than a value.

    Lists are comma-joined and flattened one level, because ``nargs="+"`` with a csv-list type
    produces a list of lists (``--gates`` defaults to ``[list(GATE_NAMES)]``) and the relay sends
    one token: ``--seeds 0,1,2``.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (list, tuple)):
        flat: list = []
        for item in value:
            flat.extend(item if isinstance(item, (list, tuple)) else [item])
        if not flat or not all(isinstance(x, (int, float, str)) for x in flat):
            return None
        return ",".join(render_scalar(x) for x in flat)
    return render_scalar(value)


def render_scalar(x) -> str:
    # repr for floats so 1e-3 renders as the 0.001 a caller would type, not as "1e-03".
    return repr(x) if isinstance(x, float) else str(x)


# A flag's wire "pattern". Flags carry no value, so this is a marker rather than a regex: it says
# "remotely reachable" for something that has nothing to match. Defined before `Arg` because
# `__post_init__` compares against it.
FLAG = "\x00flag"


@dataclass(frozen=True)
class Arg:
    """One command-line argument, declared once.

    ``wire`` is the regex a value must fullmatch to arrive through the relay. **None means the
    argument is local-only**, which is the default and the security-relevant one.
    """

    name: str
    type: object = None
    default: object = None
    wire: str | None = None
    help: str = ""
    nargs: object = None
    choices: tuple | None = None
    action: str | None = None
    metavar: str | None = None

    @property
    def is_flag(self) -> bool:
        return self.action in ("store_true", "store_false")

    @property
    def dest(self) -> str:
        return self.name.lstrip("-").replace("-", "_")

    def __post_init__(self) -> None:
        if not self.name.startswith("--"):
            raise SpecError(f"{self.name!r}: only long options are declared here")
        if self.wire is None:
            return  # local-only: nothing to check, and nothing reachable

        if self.is_flag:
            # A flag's presence is the value, so a regex for it is meaningless and would imply a
            # value is sent. `jobs.py` keeps flags in a set and options in a dict for this reason.
            # FLAG is the marker that says "reachable" for something with nothing to match.
            if self.wire != FLAG:
                raise SpecError(
                    f"{self.name}: a store_true flag carries no value, so wire={self.wire!r} "
                    f"cannot be matched against anything. Use wire=FLAG to make it reachable.")
            return

        if isinstance(self.nargs, int) and self.nargs > 1:
            raise SpecError(
                f"{self.name}: nargs={self.nargs} with a wire pattern cannot work -- the relay "
                f"passes one token per flag, so the second value arrives as a bare positional and "
                f"is refused. Use a comma-list type instead (jepa.cliutil.csv_list). This is the "
                f"`templama --years` defect, where no year range was sendable in any spelling.")

        def check(token: str, what: str) -> None:
            if not re.fullmatch(self.wire, token):
                raise SpecError(
                    f"{self.name}: wire pattern {self.wire!r} does not admit {what} {token!r}. "
                    f"Either the pattern is too narrow or the value is not meant to be sendable.")

        token = render(self.default)
        if token is not None:
            check(token, "its own default")
        for c in self.choices or ():
            got = render(c)
            if got is not None:
                check(got, "its choice")

    def add_to(self, parser: argparse.ArgumentParser) -> None:
        kw: dict = {}
        if self.action:
            kw["action"] = self.action
        else:
            if self.type is not None:
                kw["type"] = self.type
            if self.nargs is not None:
                kw["nargs"] = self.nargs
            if self.choices is not None:
                kw["choices"] = self.choices
            if self.metavar is not None:
                kw["metavar"] = self.metavar
        if self.action != "store_true" or self.default is not None:
            kw["default"] = self.default
        if self.help:
            kw["help"] = self.help
        parser.add_argument(self.name, **kw)


def build_parser(spec: list[Arg], **kw) -> argparse.ArgumentParser:
    """An ArgumentParser built from the spec, so the parse and the wire contract cannot diverge."""
    parser = argparse.ArgumentParser(**kw)
    for arg in spec:
        arg.add_to(parser)
    return parser


def wire_tables(spec: list[Arg]) -> tuple[set[str], dict[str, str]]:
    """(flags, opts) for a `jobs.Verb`, derived from the same declarations argparse reads.

    Only arguments carrying a ``wire`` appear. Everything else is local-only by omission, which is
    the allowlist property the relay depends on.
    """
    flags = {a.name for a in spec if a.wire is not None and (a.is_flag or a.wire == FLAG)}
    opts = {a.name: a.wire for a in spec
            if a.wire is not None and a.wire != FLAG and not a.is_flag}
    return flags, opts


def max_tokens(spec: list[Arg]) -> int:
    """Tokens a fully-specified remote invocation of this spec would occupy.

    `MAX_ARGS` is a bound on a malformed submission, and `jobs.py` records that refusing a
    well-formed run for it "is the same failure as the allowlist not admitting a flag, which has
    now happened three times in a week". The audit then found `MAX_ARGS=32` refusing a realistic
    `longmemeval` invocation at 42 tokens. Deriving the bound means the cap can be checked against
    what the specs actually need instead of being raised after each refusal.
    """
    flags, opts = wire_tables(spec)
    return len(flags) + 2 * len(opts)
