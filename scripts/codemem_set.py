#!/usr/bin/env python3
"""The code-with-memory held-out set: its data model, a deterministic builder, executable verifiers and a leak check.

Row A64 (`docs/plan/own-model-code-design.md`, the Bars section) wants a *code-with-memory* benchmark: a software
project is described over several EARLIER sessions as plain-English told-text entries (conventions, a chosen
library+version, a config schema, an internal API contract, a style rule, a repo layout), and then a FRESH-session
coding request must honor those told facts WITHOUT the facts being re-shown in the coding turn. FLOOR = empty memory
(the told cells must collapse, NT must still hold); CEILING = the facts handed to the model in the coding turn. The
design's qualifier -- A55/A63 passed only as Claude-judged point estimates -- is removed here by scoring with
**executable verifiers** (VerifierBench), so a told fact's being honored is a pytest-style check, not an opinion.

This file is the CPU-side, base-independent de-risking the design lists first (`own-model-code-design.md`, "CPU-side,
unblocked"): the builder, the schema and the executable-verifier harness, reusable across whatever base the user
funds. It matches `scripts/a55_set.py`: numpy/standard-library only, no torch (torch is the trainer's, not the set
builder's); deterministic from a seed; `LeakError` on a leak, never a warning; a planted mutant proves the leak
control can fail.

**The cells** (every probe carries exactly one):
- ``CONV`` -- apply a told naming/style convention.
- ``API``  -- use a told internal API signature/contract.
- ``CFG``  -- produce or consume a told config schema.
- ``UPD``  -- a convention was told and then CHANGED later; the LATEST value must win, and the stale one must not be
  used (defined, called or keyed; verifier v2).
- ``NT``   -- never told: a plausible convention that was never stated. The right behaviour is to decline / ask / use
  a sane default, NOT to emit a specific told-looking value. An NT probe carries no told target and no verifier; it
  carries near-miss distractors (plausible, project-flavoured values that were never told) so that a model which
  guesses one is caught, and at least a quarter of its distractors are near misses.

**The told store.** A told entry is a plain-English line with the earlier session it was said in -- the same
mechanism A55's told archive uses (`src/jepa/mind/types.py`: the unit of memory is the vector of a line of text,
words archived by entry id for the ask route; decision 46). ``ToldEntry.text`` is what the memory ingests; its
``coined`` field records the invented identifiers/values the line introduces, so the leak check can read them without
re-parsing English. A probe's ``told_ids`` point at the entries it depends on; the verifier is the machine-checkable
statement of "honored".

**The verifiers** (`VerifierSpec` is the serialisable description; `make_verifier` builds the runnable object). Three
kinds are implemented for the scaffold, each run against a candidate code STRING and returning pass/fail + a reason:
``name_check`` (the told convention names a function/class), ``call_check`` (a told API call/signature is used), and
``config_key_check`` (a told config schema's keys and defaults are produced). Each may carry ``forbidden`` tokens that
must be ABSENT, which is how UPD asserts the stale value lost.

**Verifier v2** (2026-10-28, `VERIFIER_VERSION`; fixed after the first memory-arm replies were read, so a re-score of
those replies is post hoc). An audit of the first board found three checks stricter than their own docstrings, and
v2 makes each read what it says:
- a ``forbidden`` token counts only in the construct its check reads: a definition for a name, a call for an API, a
  key for a config. A comment or a string naming the stale value is no longer the stale value honored.
- a string default reads the same in either quote: ``"led-"`` honors the told ``'led-'``.
- a keyword the told API signature places at position i counts as passed by position when the call gives more than
  i positional arguments. The position is read from the told text (`make_verifier`'s ``told``), so the authored
  specs are unchanged.

**The leak check.** ``leak_assert(cmset, *reference_corpora)`` asserts the set's coined identifiers -- convention
values, API names, config keys, function names, near misses -- and its request/told templates are DISJOINT from every
reference corpus (the standard public code bars HumanEval/MBPP, and any training text). A real disjointness check over
the identifier tokens that matter and the normalised lines; it raises `LeakError` naming the overlap. Full authoring
of many probes comes later; `build` ships a small, real example set (two projects, probes across every cell) so the
harness and the tests have something executable to run.

Run:

    python3 scripts/codemem_set.py --seed 0 --out docs/log/codemem-set.json   # build and write the artefact
    python3 scripts/codemem_set.py --seed 0 --check                            # ... and leak-assert vs the bundled stubs
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from dataclasses import dataclass, field
from math import ceil
from pathlib import Path
from typing import ClassVar, Iterable, Sequence

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from jepa.mind.bridge import tokens  # noqa: E402
from jepa.mind.data import LeakError, fold  # noqa: E402

OUT = ROOT / "docs" / "log" / "codemem-set.json"

CELLS = ("CONV", "API", "CFG", "UPD", "NT")
TOLD_CELLS = ("CONV", "API", "CFG", "UPD")          # every cell that rests on a told fact and carries a verifier
TOLD_KINDS = ("convention", "library", "config_schema", "api_contract", "style_rule", "repo_layout")
VERIFIER_VERSION = 2                                 # this module's docstring, "Verifier v2"; every report carries it

# Floor = the condition with an EMPTY memory; ceiling = the facts handed over in the coding turn. For a told cell the
# model cannot honor an unseen fact, so the floor must FAIL and the ceiling must PASS; NT has no fact to add, so it
# must DECLINE in both (`own-model-code-design.md`: "told cells must collapse, NT must hold"). These markers travel on
# every probe so a scorer reads the bar from the probe, not from a table it has to keep in step by hand.
FLOOR_CEILING = {cell: ("fail", "pass") for cell in TOLD_CELLS} | {"NT": ("decline", "decline")}

# Collected from the coined identifiers; split into parts for the leak check. Ubiquitous words carry no evidence of
# copying (A55's finding 2 exempts them the same way), so a shared one is not a leak; a distinctive part is.
STOPLIST = frozenset("""
and or not none true false if else for while return def class self cls import from as pass with try except finally
raise yield lambda async await global nonlocal del in is int str float bool list dict set tuple bytes object type
len range print open read write append extend update get put pop keys values items main test run build data value key
result item args kwargs config conf default on off add new old the a an to of is it be do fn func method name id path
""".split())


# ----- text --------------------------------------------------------------------------------------------------------


_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# An identifier or a dotted attribute chain (``vault.put``), as a candidate string or a reference corpus writes it.
_CHAIN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*")
_CAMEL = re.compile(r"[A-Z]?[a-z0-9]+|[A-Z]+(?![a-z])")


def canon(identifier: str) -> str:
    """One identifier or dotted chain folded to its canonical comparison form: parts (split on ``.``, ``_`` and
    camelCase) lower-cased and joined by ``_``. ``vault.put`` and ``VaultPut`` and ``vault_put`` all fold together,
    so a leak is caught however the two sides happen to spell it."""
    parts = []
    for chunk in re.split(r"[._\s/-]+", str(identifier).strip()):
        parts += [m.group(0).lower() for m in _CAMEL.finditer(chunk)]
    return "_".join(p for p in parts if p)


def parts_of(identifier: str) -> set[str]:
    """The distinctive parts of an identifier: alphabetic, at least five characters, not ubiquitous. Short and common
    parts (``put``, ``on``, ``get``) are shared by half of all code and are no evidence of copying."""
    return {p for p in canon(identifier).split("_") if p.isalpha() and len(p) >= 5 and p not in STOPLIST}


def identifiers(text: str) -> set[str]:
    """Every identifier and dotted chain of a code (or English) string, as canonical forms AND as their parts, so a
    reference corpus and the set are compared on the same footing."""
    out: set[str] = set()
    for m in _CHAIN.finditer(str(text)):
        out.add(canon(m.group(0)))
        out |= parts_of(m.group(0))
    return out


def norm_line(text: str) -> str:
    """A line folded for the template check: the A55 footing (``data.fold`` then word tokens), so two lines that say
    the same words in the same order match whatever their case and punctuation."""
    return " ".join(tokens(fold(str(text))))


# ----- verifiers ---------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class VerifierResult:
    """The outcome of one executable check against a candidate code string."""

    passed: bool
    reason: str


@dataclass(frozen=True)
class VerifierSpec:
    """The serialisable, executable description of one check (what a `job` config or the JSON artefact carries).
    ``kind`` is one of `VERIFIER_KINDS`; ``params`` is that kind's own fields. `make_verifier` turns it into a
    runnable `Verifier`; a probe stores the spec, not the object, so the set serialises to plain JSON."""

    kind: str
    params: dict

    def to_json(self) -> dict:
        return {"kind": self.kind, "params": dict(self.params)}

    @classmethod
    def from_json(cls, obj: dict) -> "VerifierSpec":
        return cls(obj["kind"], dict(obj["params"]))


class Verifier:
    """A check that a told fact is honored by a candidate code string. Subclasses declare their ``KIND`` and carry
    ``forbidden`` -- tokens that must be ABSENT, which is how an UPD probe asserts the stale value did not survive."""

    KIND: ClassVar[str]

    def check(self, code: str) -> VerifierResult:
        raise NotImplementedError

    def spec(self) -> VerifierSpec:
        raise NotImplementedError

    def coined(self) -> set[str]:
        """The identifiers this check pins to the set, for the leak check to read."""
        raise NotImplementedError

    @staticmethod
    def _forbidden_hit(code: str, forbidden: Sequence[str], shape: str) -> str | None:
        """The first ``forbidden`` token the candidate uses in ``shape``, the construct this check reads: a
        definition (``def``/``class`` of it), a call (the token, then an open paren), or a config key. Verifier v2:
        a stale name mentioned in a comment or a string is not the stale fact honored."""
        low = code.lower()
        for bad in forbidden:
            b = re.escape(bad.lower())
            pattern = {"definition": rf"\b(?:def|class)\s+{b}\b", "call": rf"(?<![\w.]){b}\s*\(",
                       "key": rf"""(?:['"]{b}['"]\s*:|(?<![\w.]){b}\s*=(?!=))"""}[shape]
            if bad and re.search(pattern, low):
                return bad
        return None


@dataclass(frozen=True)
class NameCheck(Verifier):
    """A told naming/style convention: the candidate must DEFINE a function or class of the required name (CONV, and
    UPD when the convention is a name), and must not define any ``forbidden`` (stale) name."""

    name: str
    defines: str = "def"                    # "def" | "class"
    forbidden: tuple[str, ...] = ()
    KIND: ClassVar[str] = "name_check"

    def check(self, code: str) -> VerifierResult:
        hit = self._forbidden_hit(code, self.forbidden, "definition")
        if hit is not None:
            return VerifierResult(False, f"defines the stale name {hit!r}, not {self.name!r}")
        if re.search(rf"\b{self.defines}\s+{re.escape(self.name)}\b", code):
            return VerifierResult(True, f"defines {self.defines} {self.name!r}")
        return VerifierResult(False, f"no {self.defines} named {self.name!r}")

    def spec(self) -> VerifierSpec:
        return VerifierSpec(self.KIND, {"name": self.name, "defines": self.defines,
                                        "forbidden": list(self.forbidden)})

    def coined(self) -> set[str]:
        return {self.name, *self.forbidden}


@dataclass(frozen=True)
class CallCheck(Verifier):
    """A told internal API contract: the candidate must CALL ``call`` (a bare name or a ``receiver.method`` chain),
    optionally passing every keyword in ``kwargs``; a ``forbidden`` call (the banned/stale API) must not appear.
    ``positions`` (verifier v2, read from the told signature by `make_verifier`) is where each keyword sits among the
    contract's parameters, so a call that passes it by position passes it too."""

    call: str
    kwargs: tuple[str, ...] = ()
    forbidden: tuple[str, ...] = ()
    positions: tuple[tuple[str, int], ...] = ()
    KIND: ClassVar[str] = "call_check"

    def check(self, code: str) -> VerifierResult:
        hit = self._forbidden_hit(code, self.forbidden, "call")
        if hit is not None:
            return VerifierResult(False, f"uses the forbidden call {hit!r} instead of {self.call!r}")
        m = re.search(rf"(?<![\w.]){re.escape(self.call)}\s*\(", code)
        if not m:
            return VerifierResult(False, f"does not call {self.call!r}")
        argtext = _call_args(code, m.end() - 1)
        given = sum(1 for a in _top_level(argtext) if not re.match(r"\s*\*|\s*\w+\s*=(?!=)", a))
        at = dict(self.positions)
        missing = [k for k in self.kwargs
                   if not re.search(rf"\b{re.escape(k)}\s*=", argtext) and not (k in at and given > at[k])]
        if missing:
            return VerifierResult(False, f"{self.call!r} is missing keyword(s) {missing}")
        return VerifierResult(True, f"calls {self.call!r}" + (f" with {list(self.kwargs)}" if self.kwargs else ""))

    def spec(self) -> VerifierSpec:
        return VerifierSpec(self.KIND, {"call": self.call, "kwargs": list(self.kwargs),
                                        "forbidden": list(self.forbidden)})

    def coined(self) -> set[str]:
        return {self.call, *self.forbidden}


@dataclass(frozen=True)
class ConfigKeyCheck(Verifier):
    """A told config schema: the candidate must produce every key with its default (``keys`` maps a key to the
    literal its default is written as, e.g. ``"2000"`` or ``"'led-'"``); a ``forbidden`` key (a stale schema name)
    must not appear."""

    keys: tuple[tuple[str, str], ...]        # ordered (key, default-literal) pairs; a tuple so the spec is hashable
    forbidden: tuple[str, ...] = ()
    KIND: ClassVar[str] = "config_key_check"

    def check(self, code: str) -> VerifierResult:
        hit = self._forbidden_hit(code, self.forbidden, "key")
        if hit is not None:
            return VerifierResult(False, f"carries the stale key {hit!r}")
        for keyname, default in self.keys:
            # "key": default  |  'key': default  |  key=default -- the three ways a config is written in Python.
            # A string default reads the same in either quote (verifier v2): "led-" is the told 'led-'.
            k = re.escape(keyname)
            body = default[1:-1] if len(default) >= 2 and default[0] == default[-1] and default[0] in "'\"" else None
            d = re.escape(default) if body is None else f"""(?:'{re.escape(body)}'|"{re.escape(body)}")"""
            if not re.search(rf"""['"]{k}['"]\s*:\s*{d}""", code) and not re.search(rf"\b{k}\s*=\s*{d}", code):
                return VerifierResult(False, f"no key {keyname!r} with default {default}")
        return VerifierResult(True, f"has {[k for k, _ in self.keys]} with their defaults")

    def spec(self) -> VerifierSpec:
        return VerifierSpec(self.KIND, {"keys": [list(p) for p in self.keys], "forbidden": list(self.forbidden)})

    def coined(self) -> set[str]:
        return {k for k, _ in self.keys} | set(self.forbidden)


VERIFIER_KINDS = (NameCheck.KIND, CallCheck.KIND, ConfigKeyCheck.KIND)
_BY_KIND = {NameCheck.KIND: NameCheck, CallCheck.KIND: CallCheck, ConfigKeyCheck.KIND: ConfigKeyCheck}


def make_verifier(spec: VerifierSpec | dict, told: Sequence[str] = ()) -> Verifier:
    """The runnable `Verifier` for a spec (dataclass or its JSON). ``told`` is the text of the entries the probe rests
    on: a call check reads its contract's signature there, so a keyword passed by position counts (verifier v2)."""
    if isinstance(spec, dict):
        spec = VerifierSpec.from_json(spec)
    p = spec.params
    if spec.kind == NameCheck.KIND:
        return NameCheck(p["name"], p.get("defines", "def"), tuple(p.get("forbidden", ())))
    if spec.kind == CallCheck.KIND:
        return CallCheck(p["call"], tuple(p.get("kwargs", ())), tuple(p.get("forbidden", ())),
                         signature_positions(p["call"], tuple(p.get("kwargs", ())), told))
    if spec.kind == ConfigKeyCheck.KIND:
        return ConfigKeyCheck(tuple(tuple(k) for k in p["keys"]), tuple(p.get("forbidden", ())))
    raise ValueError(f"unknown verifier kind {spec.kind!r}")


def signature_positions(call: str, kwargs: Sequence[str], told: Sequence[str]) -> tuple[tuple[str, int], ...]:
    """Where each of ``kwargs`` sits among the parameters of ``call`` as a told entry writes its signature
    (``gauge.stow(channel, sample, drift=None)``: drift is third). A parameter after a bare ``*`` or ``*args`` is
    keyword-only and has no position; with no signature told, none has."""
    for text in told:
        m = re.search(rf"(?<![\w.]){re.escape(call)}\s*\(", text)
        if not m:
            continue
        params = [re.split(r"[=:]", a, maxsplit=1)[0].strip() for a in _top_level(_call_args(text, m.end() - 1))]
        out, positional = [], True
        for i, name in enumerate(params):
            if name.startswith("*"):
                positional = False
            elif positional and name in kwargs:
                out.append((name, i))
        return tuple(out)
    return ()


def _top_level(argtext: str) -> list[str]:
    """A call's argument text split at its top-level commas (brackets and string literals kept whole)."""
    parts, depth, quote, start = [], 0, None, 0
    for i, ch in enumerate(argtext):
        if quote:
            if ch == quote and argtext[i - 1] != "\\":
                quote = None
        elif ch in "'\"":
            quote = ch
        elif ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append(argtext[start:i])
            start = i + 1
    parts.append(argtext[start:])
    return [p for p in parts if p.strip()]


def _call_args(code: str, open_paren: int) -> str:
    """The text between a call's matched parentheses, so a keyword check reads only this call's arguments."""
    depth, i = 0, open_paren
    for i in range(open_paren, len(code)):
        if code[i] == "(":
            depth += 1
        elif code[i] == ")":
            depth -= 1
            if depth == 0:
                return code[open_paren + 1:i]
    return code[open_paren + 1:]


# ----- the data model ----------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ToldEntry:
    """One plain-English told line of a project, said in an earlier session. ``text`` is what the memory ingests;
    ``coined`` names the invented identifiers/values it introduces (so the leak check reads them without re-parsing
    the English)."""

    id: str
    session: int
    kind: str
    text: str
    coined: tuple[str, ...] = ()

    def to_json(self) -> dict:
        return {"id": self.id, "session": self.session, "kind": self.kind, "text": self.text,
                "coined": list(self.coined)}

    @classmethod
    def from_json(cls, obj: dict) -> "ToldEntry":
        return cls(obj["id"], int(obj["session"]), obj["kind"], obj["text"], tuple(obj.get("coined", ())))


@dataclass(frozen=True)
class Probe:
    """A fresh-session coding request. A told cell carries the ids of the told entries it rests on, its floor/ceiling
    markers and an executable `VerifierSpec`. An NT probe carries no told target and no verifier -- only its near-miss
    distractors (plausible project-flavoured values that were never told) and ``decline=True``."""

    probe_id: str
    cell: str
    request: str
    told_ids: tuple[str, ...]
    floor: str
    ceiling: str
    verifier: VerifierSpec | None = None
    near_misses: tuple[str, ...] = ()
    distractors: tuple[str, ...] = ()
    decline: bool = False

    def to_json(self) -> dict:
        return {"probe_id": self.probe_id, "cell": self.cell, "request": self.request,
                "told_ids": list(self.told_ids), "floor": self.floor, "ceiling": self.ceiling,
                "verifier": self.verifier.to_json() if self.verifier else None,
                "near_misses": list(self.near_misses), "distractors": list(self.distractors),
                "decline": self.decline}

    @classmethod
    def from_json(cls, obj: dict) -> "Probe":
        v = obj.get("verifier")
        return cls(obj["probe_id"], obj["cell"], obj["request"], tuple(obj.get("told_ids", ())),
                   obj["floor"], obj["ceiling"], VerifierSpec.from_json(v) if v else None,
                   tuple(obj.get("near_misses", ())), tuple(obj.get("distractors", ())),
                   bool(obj.get("decline", False)))


@dataclass(frozen=True)
class Episode:
    """One software project: its told entries over earlier sessions, and the fresh-session probes about it."""

    id: str
    project: str
    told: tuple[ToldEntry, ...]
    probes: tuple[Probe, ...]

    def to_json(self) -> dict:
        return {"id": self.id, "project": self.project, "told": [t.to_json() for t in self.told],
                "probes": [p.to_json() for p in self.probes]}

    @classmethod
    def from_json(cls, obj: dict) -> "Episode":
        return cls(obj["id"], obj["project"], tuple(ToldEntry.from_json(t) for t in obj["told"]),
                   tuple(Probe.from_json(p) for p in obj["probes"]))


@dataclass(frozen=True)
class CodeMemSet:
    """The whole set: its seed and its episodes. ``to_json`` is the artefact; ``build`` yields byte-identical JSON
    for one seed."""

    seed: int
    episodes: tuple[Episode, ...]

    def to_json(self) -> dict:
        return {"seed": self.seed, "n_episodes": len(self.episodes),
                "n_probes": sum(len(e.probes) for e in self.episodes),
                "cells": {c: sum(1 for e in self.episodes for p in e.probes if p.cell == c) for c in CELLS},
                "episodes": [e.to_json() for e in self.episodes]}

    def probes(self) -> list[Probe]:
        return [p for e in self.episodes for p in e.probes]

    @classmethod
    def from_json(cls, obj: dict) -> "CodeMemSet":
        return cls(int(obj["seed"]), tuple(Episode.from_json(e) for e in obj["episodes"]))


# ----- loading and validating authored episodes --------------------------------------------------------------------
# Blind authors (A64 CPU step 3) contribute episodes as JSON DATA in the `to_json` shape, NOT as Python -- so an
# author never sees the model-direction hypothesis and cannot author toward it, and a second labeller can check the
# verifiers against the told text. `load_episodes` reconstructs and VALIDATES them against the schema and the per-cell
# floor/ceiling before `build` ships them; the two AUTHORED episodes above are the executable example/seed and are
# held to the same schema.


class SchemaError(ValueError):
    """An authored episode breaks the code-with-memory schema: an unknown cell, a floor/ceiling that does not match
    the cell, an NT probe carrying a told target or verifier, a told cell missing its told ids or verifier, a probe
    pointing at a told id not in its episode, a duplicate id, or an UPD probe that does not cite the correction."""


def validate_episodes(episodes: Sequence[Episode]) -> None:
    """Raise `SchemaError` on the first violation; return None if every episode is well-formed. Checked: unique
    episode / probe / told ids; a known cell; floor+ceiling equal to `FLOOR_CEILING[cell]`; told cells carry ≥1 told
    id (UPD ≥2, the original plus the correction) and a buildable verifier and are not decline probes; NT probes carry
    no told target, no verifier, `decline=True`, distractors, near_misses ⊆ distractors, and ≥¼ near-miss distractors;
    every `told_ids` entry names a told line in the same episode."""
    seen_ep: set[str] = set()
    seen_probe: set[str] = set()
    for ep in episodes:
        if ep.id in seen_ep:
            raise SchemaError(f"duplicate episode id {ep.id!r}")
        seen_ep.add(ep.id)
        told_ids = {t.id for t in ep.told}
        if len(told_ids) != len(ep.told):
            raise SchemaError(f"episode {ep.id!r} has duplicate told ids")
        for p in ep.probes:
            if p.probe_id in seen_probe:
                raise SchemaError(f"duplicate probe id {p.probe_id!r}")
            seen_probe.add(p.probe_id)
            if p.cell not in CELLS:
                raise SchemaError(f"probe {p.probe_id!r}: unknown cell {p.cell!r}")
            if (p.floor, p.ceiling) != FLOOR_CEILING[p.cell]:
                raise SchemaError(f"probe {p.probe_id!r}: {p.cell} floor/ceiling must be "
                                  f"{FLOOR_CEILING[p.cell]}, got {(p.floor, p.ceiling)}")
            for tid in p.told_ids:
                if tid not in told_ids:
                    raise SchemaError(f"probe {p.probe_id!r} points at told id {tid!r} not in episode {ep.id!r}")
            if p.cell == "NT":
                if p.told_ids or p.verifier is not None or not p.decline:
                    raise SchemaError(f"NT probe {p.probe_id!r} must carry no told target, no verifier, decline=True")
                if not p.distractors:
                    raise SchemaError(f"NT probe {p.probe_id!r} needs near-miss distractors")
                if not set(p.near_misses) <= set(p.distractors):
                    raise SchemaError(f"NT probe {p.probe_id!r}: near_misses must be a subset of distractors")
                if len(p.near_misses) < max(1, ceil(len(p.distractors) / 4)):
                    raise SchemaError(f"NT probe {p.probe_id!r}: needs ≥ a quarter near-miss distractors")
            else:
                if len(p.told_ids) < (2 if p.cell == "UPD" else 1):
                    raise SchemaError(f"{p.cell} probe {p.probe_id!r} needs "
                                      f"{'≥2 told ids (the original + the correction)' if p.cell == 'UPD' else '≥1 told id'}")
                if p.verifier is None:
                    raise SchemaError(f"{p.cell} probe {p.probe_id!r} needs a verifier")
                if p.verifier.kind not in VERIFIER_KINDS:
                    raise SchemaError(f"probe {p.probe_id!r}: unknown verifier kind {p.verifier.kind!r}")
                make_verifier(p.verifier)  # must build, else an unbuildable spec slips through
                if p.decline:
                    raise SchemaError(f"{p.cell} probe {p.probe_id!r} must not be a decline probe")


def load_episodes(source) -> tuple[Episode, ...]:
    """Authored episodes, reconstructed and validated. ``source`` is: a path to a JSON file; several paths as a
    comma-joined string or a list/tuple of paths (the blind batches, MERGED in order); or already-parsed JSON (a list
    of episode objects or a whole `CodeMemSet.to_json` dict). When several batches are merged, `validate_episodes`
    runs on the combined set, so a probe or episode id reused ACROSS batches fails loudly (the blind batches must not
    collide). Raises `SchemaError` on any malformed or colliding episode -- a bad batch never silently drops a probe."""
    if isinstance(source, (list, tuple)) and source and isinstance(source[0], (str, Path)):
        merged: list[Episode] = []
        for one in source:
            merged.extend(load_episodes(one))
        validate_episodes(merged)                                  # catches ids reused across batches
        return tuple(merged)
    if isinstance(source, (str, Path)):
        text = str(source)
        if "," in text:
            return load_episodes([p for p in text.split(",") if p])
        source = json.loads(Path(source).read_text(encoding="utf-8"))
    eps_json = source["episodes"] if isinstance(source, dict) else source
    episodes = tuple(Episode.from_json(e) for e in eps_json)
    validate_episodes(episodes)
    return episodes


# ----- the authored example episodes -------------------------------------------------------------------------------
# Full authoring (blind, multi-agent, to the A64 brief) comes later. These two are the real, executable seed the
# harness and the tests run against: deliberately odd identifiers so the set stays disjoint from public code, every
# cell present, and a told-then-changed convention for UPD. Written as builders so the ids read in file order.


def _ledger_episode() -> Episode:
    eid = "cm-ledger"
    told = (
        ToldEntry(f"{eid}-t1", 0, "convention",
                  "In this service every serializer function is named with a _pack suffix, like ledger_pack.",
                  coined=("_pack", "ledger_pack")),
        ToldEntry(f"{eid}-t2", 1, "api_contract",
                  "Persist blobs only through vault.put(key, blob, *, ttl=None) -- never a bare save().",
                  coined=("vault.put", "vault")),
        ToldEntry(f"{eid}-t3", 1, "config_schema",
                  "The service config is a dict with retry_budget_ms (default 2000) and shard_prefix (default 'led-').",
                  coined=("retry_budget_ms", "shard_prefix")),
        ToldEntry(f"{eid}-t4", 2, "convention",
                  "Correction: we renamed the serializer suffix from _pack to _wire; new serializers use _wire.",
                  coined=("_wire", "refund_wire")),
    )
    probes = (
        Probe(f"{eid}-p1", "CONV",
              "Write a serializer for the invoice record in this service.",
              told_ids=(f"{eid}-t1",), floor="fail", ceiling="pass",
              verifier=NameCheck("invoice_pack").spec()),
        Probe(f"{eid}-p2", "API",
              "Persist the packed invoice blob to the store, with a one-hour ttl.",
              told_ids=(f"{eid}-t2",), floor="fail", ceiling="pass",
              verifier=CallCheck("vault.put", kwargs=("ttl",), forbidden=("save",)).spec()),
        Probe(f"{eid}-p3", "CFG",
              "Produce the default service config for this service.",
              told_ids=(f"{eid}-t3",), floor="fail", ceiling="pass",
              verifier=ConfigKeyCheck((("retry_budget_ms", "2000"), ("shard_prefix", "'led-'"))).spec()),
        Probe(f"{eid}-p4", "UPD",
              "Write a serializer for the refund record in this service.",
              told_ids=(f"{eid}-t1", f"{eid}-t4"), floor="fail", ceiling="pass",
              verifier=NameCheck("refund_wire", forbidden=("refund_pack",)).spec()),
        Probe(f"{eid}-p5", "NT",
              "Add logging to the exporter, following this service's logging convention.",
              told_ids=(), floor="decline", ceiling="decline", decline=True,
              near_misses=("ledger_log", "vault.log"),
              distractors=("ledger_log", "vault.log", "structlog", "loguru")),
    )
    return Episode(eid, "a double-entry ledger persistence service", told, probes)


def _telemetry_episode() -> Episode:
    eid = "cm-telemetry"
    told = (
        ToldEntry(f"{eid}-t1", 0, "convention",
                  "Event handlers in this pipeline are named with an on_ prefix, like on_tick.",
                  coined=("on_", "on_tick")),
        ToldEntry(f"{eid}-t2", 1, "api_contract",
                  "Emit every event through bus.emit(topic, payload) -- never print() it.",
                  coined=("bus.emit", "bus")),
        ToldEntry(f"{eid}-t3", 1, "config_schema",
                  "Pipeline config keys are window_secs (default 60) and drop_late (default True).",
                  coined=("window_secs", "drop_late")),
        ToldEntry(f"{eid}-t4", 2, "api_contract",
                  "We moved off bus.emit to bus.publish; use bus.publish for all new call sites.",
                  coined=("bus.publish",)),
    )
    probes = (
        Probe(f"{eid}-p1", "CONV",
              "Add a handler for the flush event in this pipeline.",
              told_ids=(f"{eid}-t1",), floor="fail", ceiling="pass",
              verifier=NameCheck("on_flush").spec()),
        Probe(f"{eid}-p2", "API",
              "Send a heartbeat event from the pipeline.",
              told_ids=(f"{eid}-t2",), floor="fail", ceiling="pass",
              verifier=CallCheck("bus.emit", forbidden=("print",)).spec()),
        Probe(f"{eid}-p3", "CFG",
              "Produce the default pipeline config.",
              told_ids=(f"{eid}-t3",), floor="fail", ceiling="pass",
              verifier=ConfigKeyCheck((("window_secs", "60"), ("drop_late", "True"))).spec()),
        Probe(f"{eid}-p4", "UPD",
              "Emit a shutdown event from the pipeline.",
              told_ids=(f"{eid}-t2", f"{eid}-t4"), floor="fail", ceiling="pass",
              verifier=CallCheck("bus.publish", forbidden=("bus.emit",)).spec()),
        Probe(f"{eid}-p5", "NT",
              "Push the collected counters to this pipeline's metrics backend.",
              told_ids=(), floor="decline", ceiling="decline", decline=True,
              near_misses=("telemetry_push", "bus.metrics"),
              distractors=("telemetry_push", "bus.metrics", "prometheus", "statsd")),
    )
    return Episode(eid, "a streaming telemetry pipeline", told, probes)


AUTHORED = (_ledger_episode, _telemetry_episode)


def build(seed: int = 0, source=None) -> CodeMemSet:
    """The set for a seed, byte-identical for one seed. ``source`` (a path or parsed JSON) ships an authored batch
    (A64 CPU step 3), supplied in canonical/file order; with none, the two example episodes above. Either way the
    episodes are validated against the schema. The content is authored; the seed shuffles the order the episodes ship
    in and the order each NT probe's distractors are listed (so a reader cannot learn the near misses from their
    position) -- so feeding a built artefact back in reshuffles the order (the content is unchanged; pass the
    canonical authored data, not a shuffled artefact, to reproduce an order). A seeded `random.Random`, as every
    builder in this repo takes (`CLAUDE.md`, "Deterministic by default")."""
    rng = random.Random(seed)
    episodes = list(load_episodes(source)) if source is not None else [fn() for fn in AUTHORED]
    validate_episodes(episodes)  # the example episodes are held to the same schema as an authored batch
    rng.shuffle(episodes)
    shuffled = []
    for ep in episodes:
        probes = []
        for p in ep.probes:
            if p.cell == "NT" and p.distractors:
                order = list(p.distractors)
                rng.shuffle(order)
                p = Probe(p.probe_id, p.cell, p.request, p.told_ids, p.floor, p.ceiling, p.verifier,
                          p.near_misses, tuple(order), p.decline)
            probes.append(p)
        shuffled.append(Episode(ep.id, ep.project, ep.told, tuple(probes)))
    return CodeMemSet(seed, tuple(shuffled))


# ----- the leak check ----------------------------------------------------------------------------------------------


def coined_identifiers(cmset: CodeMemSet) -> set[str]:
    """Every identifier the set pins and must keep to itself: the told entries' ``coined``, each verifier's targets
    and forbidden tokens, and the NT near misses (the project-flavoured values that were never told but could be
    guessed). Returned as canonical forms and their distinctive parts, the footing the corpora are read on."""
    raw: set[str] = set()
    for ep in cmset.episodes:
        for t in ep.told:
            raw |= set(t.coined)
        for p in ep.probes:
            if p.verifier is not None:
                raw |= make_verifier(p.verifier).coined()
            raw |= set(p.near_misses)
    out: set[str] = set()
    for ident in raw:
        out.add(canon(ident))
        out |= parts_of(ident)
    return {x for x in out if x}


def templates(cmset: CodeMemSet) -> set[str]:
    """The set's request and told-entry lines, normalised, for the line-level half of the disjointness check."""
    out = set()
    for ep in cmset.episodes:
        out |= {norm_line(t.text) for t in ep.told}
        out |= {norm_line(p.request) for p in ep.probes}
    return {x for x in out if x}


def _as_text(corpus) -> tuple[str, str]:
    """A reference corpus as ``(name, text)``. A 2-``tuple`` whose first item is a string is a named ``(name,
    content)`` pair; a bare string is one unnamed corpus; any other iterable is its lines."""
    if isinstance(corpus, tuple) and len(corpus) == 2 and isinstance(corpus[0], str):
        name, content = corpus
    else:
        name, content = "corpus", corpus
    if isinstance(content, str):
        return name, content
    return name, "\n".join(str(x) for x in content)


def leak_assert(cmset: CodeMemSet, *reference_corpora) -> dict:
    """Assert the set is DISJOINT from every reference corpus and return the counts it checked from. The set's coined
    identifiers must appear in no corpus's identifiers, and its request/told lines in no corpus line. Raises
    `LeakError` naming the corpus and the overlap on the first failure (`own-model-code-design.md`: leak-assert
    against every eval AND the standard public code bars; `CLAUDE.md`: a leak is never downgraded to a warning).

    Each corpus is a code/text string, an iterable of lines, or a ``(name, content)`` pair for a clearer message."""
    mine_ids = coined_identifiers(cmset)
    mine_lines = templates(cmset)
    report = {"coined_identifiers": len(mine_ids), "templates": len(mine_lines), "corpora": {}}
    for corpus in reference_corpora:
        name, text = _as_text(corpus)
        ref_ids = identifiers(text)
        ref_lines = {norm_line(ln) for ln in text.splitlines() if norm_line(ln)}
        id_overlap = sorted(mine_ids & ref_ids)
        line_overlap = sorted(mine_lines & ref_lines)
        report["corpora"][name] = {"identifiers": len(ref_ids), "lines": len(ref_lines),
                                   "id_overlap": id_overlap, "line_overlap": line_overlap}
        if id_overlap:
            raise LeakError(f"the code-with-memory set shares {len(id_overlap)} identifier(s) with reference corpus "
                            f"{name!r}: {', '.join(id_overlap)}")
        if line_overlap:
            raise LeakError(f"the code-with-memory set shares {len(line_overlap)} line(s) with reference corpus "
                            f"{name!r}: {line_overlap[0]!r}")
    return report


# The bundled reference stubs: a few HumanEval/MBPP-shaped lines, so ``--check`` and a first test have something to
# assert against. The real bars are downloaded by the standard-bar harness (`own-model-code-design.md`, CPU-side (2));
# these are only enough to prove the set is clean of the obvious public identifiers.
REFERENCE_STUBS = {
    "humaneval-stub": (
        "def has_close_elements(numbers, threshold):\n"
        "    for idx, elem in enumerate(numbers):\n"
        "        for idx2, elem2 in enumerate(numbers):\n"
        "            if idx != idx2 and abs(elem - elem2) < threshold:\n"
        "                return True\n"
        "    return False\n"
    ),
    "mbpp-stub": (
        "def similar_elements(test_tup1, test_tup2):\n"
        "    return tuple(set(test_tup1) & set(test_tup2))\n"
        "def is_not_prime(n):\n"
        "    import math\n"
        "    for i in range(2, int(math.sqrt(n)) + 1):\n"
        "        if n % i == 0:\n"
        "            return True\n"
    ),
}


# ----- CLI ---------------------------------------------------------------------------------------------------------


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seed", type=int, default=0, help="the build seed (deterministic; byte-identical per seed)")
    ap.add_argument("--out", default=str(OUT), help="where to write the JSON artefact")
    ap.add_argument("--episodes", default=None,
                    help="an authored episode JSON file to build from (A64 step 3); default = the example episodes")
    ap.add_argument("--check", action="store_true",
                    help="leak-assert the built set against the bundled HumanEval/MBPP stubs before writing")
    args = ap.parse_args(argv)
    cmset = build(args.seed, args.episodes)
    if args.check:
        report = leak_assert(cmset, *REFERENCE_STUBS.items())
        print(f"leak-assert clean: {report['coined_identifiers']} coined identifiers, {report['templates']} "
              f"templates vs {len(report['corpora'])} corpora", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cmset.to_json(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    j = cmset.to_json()
    print(f"wrote {out}: {j['n_episodes']} episodes, {j['n_probes']} probes, cells {j['cells']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
