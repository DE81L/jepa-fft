#!/usr/bin/env python3
"""Row A39's long-answer sets: chat prompts whose honest answer is long -- explanations and code --
with a few told facts and memory questions among them (`docs/plan/endgame.md`, Phase 6, "A39,
pre-registered 2026-09-30").

    python3 scripts/build_long_answers.py --manifest docs/log/a39-long-data.json

Writes ``configs/a39-long-dev.txt`` and ``configs/a39-long-test.txt``, each a `scripts/chat.py
--script` file: one turn per line, with a ``# cell: ...`` comment above each turn that
`scripts/eval_long_answers.py` reads back (chat.py skips comment lines, so the file is exactly
what was run). Four cells:

``explain``  "Explain how a B-tree works ..." -- an explanation, 40 in test;
``code``     "Write a Rust function that ..." -- code, 40 in test;
``tell``     a told fact, so the ask and tell routes run inside the same conversation and its
             history (their whole-turn bounds are read on these);
``ask``      a question about a told fact, with its gold, so the told-fact rows can be seen to
             be unchanged on the GPU (containment, and the reply against the floor arm's).

**Leak discipline** (CLAUDE.md): templates, topics and tasks, and the told people, places and
names, are split between dev and test, and the build asserts the two splits share none of them --
as sets, and each value as a substring of the other split's lines -- before anything is written.
It also asserts what the product will do with every line: one sentence
(`system.split_sentences`), routed ``chat`` for the long cells, ``tell`` and ``ask`` for the others
(`system.route`), because a prompt the router sends somewhere else measures nothing.

Numpy only at import (through `jepa.mind.system`); seconds on the VPS. One seed: nothing here is
a claim about a method.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jepa.mind.system import ASK, CHAT, TELL, route, split_sentences  # noqa: E402

SPLITS = ("dev", "test")
CELLS = ("explain", "code", "tell", "ask")
LONG_CELLS = ("explain", "code")
# The number of long prompts per cell and split. Test is the pre-registered "about 40 and 40";
# dev is half, for looking at before the test is run.
N_LONG = {"dev": 20, "test": 40}

EXPLAIN_TEMPLATES = {
    "dev": ["Explain how {x} works, step by step.",
            "Describe {x} to someone who has never heard of it.",
            "Explain in plain words why {x} matters.",
            "Can you explain the main ideas behind {x}?"],
    "test": ["Please explain {x} in detail, with an example.",
             "Describe how {x} works and where it is used.",
             "Could you explain what {x} is and how it came about?",
             "Give me a thorough explanation of {x}.",
             "Tell me how {x} works, as you would to a new student."],
}
EXPLAIN_TOPICS = {
    "dev": ["a hash table", "photosynthesis", "the TCP handshake", "compound interest", "quicksort",
            "the water cycle", "public key cryptography", "garbage collection", "the greenhouse effect",
            "a database index"],
    "test": ["a Bloom filter", "a B-tree", "inflation", "the Doppler effect", "a neural network",
             "plate tectonics", "DNS resolution", "the Krebs cycle"],
}
CODE_TEMPLATES = {
    "dev": ["Write a Python function that {x}.",
            "Write a short Python script that {x}, with comments.",
            "Can you write a JavaScript function that {x}?"],
    "test": ["Please write a Python function that {x} and add a docstring and a test.",
             "Write a Rust function that {x}.",
             "Could you write a Go program that {x}?",
             "Write a Python class that {x}, with type hints.",
             "Make a small shell script that {x}."],
}
CODE_TASKS = {
    "dev": ["reverses the words in a sentence", "checks whether a string is a palindrome",
            "counts the vowels in a string", "merges two sorted lists", "computes the factorial of a number",
            "finds the largest number in a list", "removes duplicates from a list while keeping order",
            "converts Celsius to Fahrenheit", "returns the nth Fibonacci number", "flattens a nested list"],
    "test": ["parses a CSV file and sums one column", "validates an email address with a regular expression",
             "implements a simple LRU cache", "computes the moving average of a list of numbers",
             "finds all prime numbers below a limit", "counts word frequencies in a text file",
             "implements binary search over a sorted array", "rotates a square matrix by ninety degrees"],
}
# Told facts, with the question that asks for each and its gold. Invented names and places, so a
# reply cannot know them from anywhere but the memory.
TELL_TEMPLATES = {
    "dev": ("My {rel} {name} lives in {place}.", "Where does my {rel} {name} live?"),
    "test": ("My {rel} {name} moved to {place} last spring.", "Which town did my {rel} {name} move to?"),
}
TELL_VALUES = {
    "dev": [("sister", "Ingrid", "Tromsdal"), ("uncle", "Bertil", "Karvanger"), ("neighbour", "Osric", "Mellby"),
            ("cousin", "Fenna", "Oldhaven")],
    "test": [("brother", "Tamsin", "Wrenfield"), ("aunt", "Galwen", "Brisholm"), ("dentist", "Corvin", "Lathery"),
             ("flatmate", "Pellam", "Rusketon"), ("godmother", "Isaura", "Quenby"), ("coach", "Dorrit", "Hallowmere")],
}


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def long_prompts(split: str, rng: random.Random) -> list[dict]:
    """Every template crossed with every topic (task), a seeded draw of ``N_LONG`` per cell."""
    out = []
    for cell, templates, fills in (("explain", EXPLAIN_TEMPLATES, EXPLAIN_TOPICS), ("code", CODE_TEMPLATES, CODE_TASKS)):
        grid = [(ti, fi) for ti in range(len(templates[split])) for fi in range(len(fills[split]))]
        rng.shuffle(grid)
        if len(grid) < N_LONG[split]:
            raise ValueError(f"{cell}/{split}: {len(grid)} combinations for {N_LONG[split]} prompts")
        for ti, fi in sorted(grid[:N_LONG[split]]):
            out.append({"cell": cell, "template": f"{cell}-{split}-{ti}", "fill": fills[split][fi],
                        "text": templates[split][ti].format(x=fills[split][fi])})
    return out


def build(split: str, seed: int) -> list[dict]:
    """The turns of one split, in order: the told facts first (spread over the opening), then the
    long prompts interleaved with the memory questions, one question every few prompts."""
    rng = random.Random(f"{seed}:{split}")
    prompts = long_prompts(split, rng)
    rng.shuffle(prompts)
    tell_t, ask_t = TELL_TEMPLATES[split]
    tells = [{"cell": "tell", "template": f"tell-{split}", "fill": name,
              "text": tell_t.format(rel=rel, name=name, place=place)} for rel, name, place in TELL_VALUES[split]]
    asks = [{"cell": "ask", "template": f"ask-{split}", "fill": name, "gold": place,
             "text": ask_t.format(rel=rel, name=name)} for rel, name, place in TELL_VALUES[split]]
    turns: list[dict] = []
    # Two long prompts before the first fact, so the facts sit inside a conversation with history.
    turns += prompts[:2]
    rest = prompts[2:]
    for tell in tells:
        turns.append(tell)
        turns.append(rest.pop(0))
    every = max(1, len(rest) // (len(asks) + 1))
    for i, prompt in enumerate(rest):
        turns.append(prompt)
        if (i + 1) % every == 0 and asks:
            turns.append(asks.pop(0))
    turns += asks
    return turns


def routing(turns: list[dict]) -> dict:
    """What the product does with each line: one sentence, and the route its cell needs."""
    want = {"explain": CHAT, "code": CHAT, "tell": TELL, "ask": ASK}
    bad = []
    for t in turns:
        sentences = split_sentences(t["text"])
        got = route(t["text"])
        if len(sentences) != 1 or got != want[t["cell"]]:
            bad.append({"text": t["text"], "sentences": len(sentences), "route": got, "want": want[t["cell"]]})
    return {"n": len(turns), "bad": bad, "all_ok": not bad}


def leak_report(sets: dict[str, list[dict]]) -> dict:
    """Templates, fills and told values shared between the splits: none may be."""
    def of(split, key, cells=CELLS):
        return {t[key] for t in sets[split] if t["cell"] in cells}

    report = {}
    report["templates"] = {"shared": sorted(of("dev", "template") & of("test", "template"))}
    shared_text = sorted({tpl for tpl in EXPLAIN_TEMPLATES["dev"] + CODE_TEMPLATES["dev"]}
                         & {tpl for tpl in EXPLAIN_TEMPLATES["test"] + CODE_TEMPLATES["test"]})
    shared_tell = sorted(set(TELL_TEMPLATES["dev"]) & set(TELL_TEMPLATES["test"]))
    report["template_texts"] = {"shared": shared_text + shared_tell}
    report["fills"] = {"shared": sorted(of("dev", "fill") & of("test", "fill"))}
    values = {s: {v for triple in TELL_VALUES[s] for v in triple[1:]} for s in SPLITS}
    report["told_values"] = {"shared": sorted(values["dev"] & values["test"])}
    # A value of one split inside the other split's lines, as a whole word or not.
    texts = {s: " ".join(t["text"].lower() for t in sets[s]) for s in SPLITS}
    fills = {s: {t["fill"].lower() for t in sets[s]} | {v.lower() for v in values[s]} for s in SPLITS}
    report["substrings"] = {"dev_in_test": sorted(v for v in fills["dev"] if v in texts["test"]),
                            "test_in_dev": sorted(v for v in fills["test"] if v in texts["dev"])}
    report["all_disjoint"] = not any([report["templates"]["shared"], report["template_texts"]["shared"],
                                      report["fills"]["shared"], report["told_values"]["shared"],
                                      report["substrings"]["dev_in_test"], report["substrings"]["test_in_dev"]])
    return report


def render(split: str, turns: list[dict], seed: int) -> str:
    lines = [f"# Row A39 long-answer set, {split} split (scripts/build_long_answers.py, seed {seed}).",
             "# One turn per line; the '# cell:' comment above each is read by scripts/eval_long_answers.py",
             "# and skipped by scripts/chat.py. Do not edit by hand: rebuild."]
    for t in turns:
        meta = f"# cell: {t['cell']} | template: {t['template']}" + (f" | gold: {t['gold']}" if t.get("gold") else "")
        lines += [meta, t["text"]]
    return "\n".join(lines) + "\n"


def parse_script(path) -> list[dict]:
    """A built script read back: one dict per turn, with its cell, template and gold. The turns
    are exactly the lines `chat.read_script` runs, in order, which the evaluation asserts."""
    turns, meta = [], None
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("# cell:"):
            meta = dict(part.strip().split(": ", 1) for part in line[2:].split(" | "))
            continue
        if line.startswith("#"):
            continue
        if meta is None:
            raise ValueError(f"{path}: the turn {line!r} has no '# cell:' line above it")
        turns.append({"text": line, **meta})
        meta = None
    return turns


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out-dir", default="configs")
    ap.add_argument("--manifest", default="docs/log/a39-long-data.json")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    sets = {s: build(s, args.seed) for s in SPLITS}
    leaks = leak_report(sets)
    routes = {s: routing(sets[s]) for s in SPLITS}
    if not leaks["all_disjoint"]:
        raise SystemExit(f"the splits leak: {json.dumps(leaks, indent=1)}")
    for s in SPLITS:
        if not routes[s]["all_ok"]:
            raise SystemExit(f"{s}: lines the product would not route as their cell: {routes[s]['bad']}")
    out = Path(args.out_dir)
    files = {}
    for s in SPLITS:
        path = out / f"a39-long-{s}.txt"
        path.write_text(render(s, sets[s], args.seed), encoding="utf-8")
        back = parse_script(path)
        assert [t["text"] for t in back] == [t["text"] for t in sets[s]], "the file does not read back"
        files[path.name] = {"sha256": sha256(path), "turns": len(back),
                            "cells": {c: sum(t["cell"] == c for t in back) for c in CELLS}}
    manifest = {"row": "A39", "seed": args.seed, "files": files, "leaks": leaks, "routing": routes,
                "n_long": N_LONG}
    Path(args.manifest).parent.mkdir(parents=True, exist_ok=True)
    Path(args.manifest).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"files": files, "all_disjoint": leaks["all_disjoint"],
                      "routing_ok": all(r["all_ok"] for r in routes.values())}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
