#!/usr/bin/env python3
"""Row A40's data: short told conversations in which a question should, or should not, be met
with a question (`docs/plan/endgame.md`, Phase 6, "A40, pre-registered 2026-09-30 before any
code").

    python3 scripts/build_clarify_data.py --out data/clarify --manifest docs/log/a40-clarify-data.json

Built out of the told world (`jepa.mind.data.ToldWorld`, the pinned world of `runs/attr-data`:
seed 0, conversational 0.35) with **its own split's templates and values**: a dev episode is told
and asked in dev wording about dev values, a test episode in test wording. One question per
episode, because the fold-back tells the memory something and the next question must not see it.
Five cells:

(a) ``never``      a relation's attribute that was never told (sometimes another of that
                   person's attributes was). Should ask. Scripted reply: the fact, as a test
                   statement; the re-ask must then contain its value.
(b) ``two``        two people in one relation, each told the attribute asked ("my sister Ana
                   ...", "my sister Bea ..."), asked about "my sister". Should ask. Scripted
                   reply: one of the two names, bare; the re-ask (the name bound in) must contain
                   that person's value.
(c) ``conflict``   one person told the same attribute twice with two values and **no change
                   cue** (`data.change_cues`), in two different templates. Reported, not barred.
                   Scripted reply: one of the two values, bare.
(d) ``answerable`` one person per relation, the attribute told. Should not ask.
(e) ``request``    hand-written requests, underspecified (should ask) or well specified (should
                   not). No memory; no fold-back is scored.

(a)-(d) are built alike on purpose: the same relations, the same distractors (three facts about
other people, the speaker among them), the same question templates, so that a rule cannot tell
the cells apart by anything but what the memory holds.

**The two-same-relation builder is new and lives here.** The world's `_Scene` allows one person
per relation, which is what keeps A1-A3 unambiguous, and it is **not touched**: this builder
makes its subjects directly (`data.Subject`) and uses the world's public generators for values,
statements and questions. Nothing here changes the world's state: after building, the pinned
dev episodes (`build_episodes(world, "dev", 300, seed=0)`, sha ``56f93c2f``) are rebuilt **from
the same world object** and must hash to the pin, or the build stops (exit 4) before writing.

**Leak discipline** (CLAUDE.md): values, names, template ids and requests are asserted disjoint
between dev and test (as sets, and each value as a whole-word substring of the other split's
text); the template ids must all lie in the world's partition of the episode's split. Exit 5 on
a leak. Stdlib only; seconds on the VPS.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jepa.mind import clarify as C  # noqa: E402
from jepa.mind import data as D  # noqa: E402

EXIT_PIN = 4
EXIT_LEAK = 5
SPLITS = ("dev", "test")
CELLS = ("never", "two", "conflict", "answerable", "request")
LABELS = {"never": "should", "two": "should", "conflict": "report", "answerable": "spec"}
WORLD = {"seed": 0, "leaky": False, "invented_frac": 0.15, "conversational_frac": 0.35}
PIN_DEV = ("dev", 300, 0, "56f93c2fe81f8d8cd5bb90e8620c0898ce3fab66e010036c8ec1360a709b2376")
# Relations a person can have two of. (a)-(d) all draw the asked person from these.
PLURAL_RELATIONS = ("sister", "brother", "aunt", "uncle", "cousin", "niece", "nephew", "neighbour",
                    "grandmother", "grandfather", "best friend", "colleague", "friend", "coworker")
N_DISTRACT = 3

# ----- (e): hand-written requests. ----------------------------------------------------------------
# AUTHOR_ONE is what the builder of the rule wrote, test list first, then dev. The rule was written
# after these and the test list was not edited once the rule had been run on it, but one hand in one
# session wrote the lists and the rule, so a rate on its "test" list is not a held-out number. Since
# the manager's decision of 2026-09-30 (docs/plan/endgame.md, row A40, "(e) is re-split by author")
# **both** of its lists are dev, design evidence only, and (e) test is INDEPENDENT_REQUESTS: 30 + 30
# requests a second agent wrote without reading this module, the rule, its data or the rubric.
INDEPENDENT_REQUESTS = Path(__file__).resolve().parents[1] / "configs" / "a40-requests-independent.txt"


def read_requests(path: Path) -> dict[str, list[str]]:
    """``{"should": [...], "spec": [...]}`` from a ``## should`` / ``## spec`` file; ``#`` lines are
    comments. Anything else before the first heading, or an unknown heading, is refused."""
    lists: dict[str, list[str]] = {"should": [], "spec": []}
    at = None
    for n, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if line.startswith("## "):
            at = line[3:].strip()
            if at not in lists:
                raise ValueError(f"{path}:{n}: unknown heading {line!r}")
        elif not line or line.startswith("#"):
            continue
        elif at is None:
            raise ValueError(f"{path}:{n}: a request before any '## should' / '## spec' heading")
        else:
            lists[at].append(line)
    return lists


AUTHOR_ONE = {
    "test": {
        "should": [
            "Can you translate it into French?", "Send the email now.", "Which one should I buy?",
            "Book a table for us.", "Remind me about it later.", "Can you fix this?", "Summarise the article for me.",
            "Reply to him and say yes.", "Convert that to metric.", "Please forward the file to them.",
            "What do you think of the second option?", "Rewrite the paragraph so it sounds friendlier.",
            "Order the usual.", "Cancel the appointment.", "Can you make it shorter?", "Which is cheaper?",
            "Call her back.", "Add those to my list.", "Explain the error.", "Is it worth it?",
            "Move the meeting to later.", "Tell me more about that.", "Pick the better one for me.",
            "Proofread my essay.", "Set a reminder.", "Schedule a call.", "Compare the two.",
            "Buy a ticket for me.", "Can you check the numbers again?", "Share the link with the team.",
        ],
        "spec": [
            "Translate 'good morning' into Spanish.", "Write a haiku about autumn rain.",
            "Which is bigger, a blue whale or an elephant?", "Explain how a rainbow forms.",
            "Give me a recipe for pancakes.", "Convert 5 miles to kilometres.",
            "Write a Python function that checks whether a number is even.", "Suggest three names for a bakery.",
            "What is the capital of Canada?", "Summarise the plot of Romeo and Juliet in two sentences.",
            "Tell me a joke about cats.", "How many minutes are in a day?",
            "Draft a short thank-you note to my neighbour for watering my plants.",
            "Recommend a board game for four players.", "Explain the difference between weather and climate.",
            "List five fruits that are high in vitamin C.",
            "Rewrite this sentence more politely: give me the report now.", "What rhymes with orange?",
            "Describe a sunset over the sea in one sentence.", "Help me plan a three-day trip to Rome.",
            "Write an email to my landlord asking to fix the heating.", "Explain what a prime number is.",
            "Give me a synonym for happy.", "How do I boil an egg?", "Count the vowels in the word banana.",
            "Suggest a name for a black cat.", "What is 15 percent of 80?", "Write a limerick about a frog.",
            "Which planet is closest to the sun?", "Give me tips for sleeping better.",
        ],
    },
    "dev": {
        "should": [
            "Can you shorten it?", "Send the message.", "Which one is better?", "Book an appointment.",
            "Remind me.", "Fix the bug.", "Translate this.", "Email them the details.", "Print the report.",
            "What about the other one?", "Delete those.", "Reserve a room.", "Look at the draft again.",
            "Change it back.", "Do the same for the rest.",
        ],
        "spec": [
            "Translate 'thank you' into German.", "Write a poem about the moon.", "Explain how bees make honey.",
            "Give me a recipe for tomato soup.", "Convert 3 pounds to kilograms.", "Suggest a name for a goldfish.",
            "What is the tallest mountain in the world?", "Tell me a fun fact about owls.",
            "Write a Python function that reverses a list.", "Recommend a film for a rainy evening.",
            "List three uses for baking soda.", "How many days are in a leap year?",
            "Describe the smell of fresh bread.",
            "Which is heavier, a kilogram of iron or a kilogram of feathers?",
            "Help me write a birthday message for my aunt.",
        ],
    },
}
REQUESTS = {
    "dev": {label: AUTHOR_ONE["dev"][label] + AUTHOR_ONE["test"][label] for label in ("should", "spec")},
    "test": read_requests(INDEPENDENT_REQUESTS),
}


def jsonl_bytes(rows) -> bytes:
    """What `data.write_jsonl` writes, as bytes (hashed without a file)."""
    return "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows).encode("utf-8")


def sha256(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


class Builder:
    """The episodes of one split. Subjects are made here, not by `_Scene.new_subject`, because a
    scene allows one person per relation and cell (b) needs two."""

    def __init__(self, world: D.ToldWorld, split: str, seed: int) -> None:
        self.world, self.split, self.seed = world, split, seed
        known = dict(world.relations)
        self.relations = [(r, known[r]) for r in PLURAL_RELATIONS if r in known]
        if len(self.relations) < 6:
            raise RuntimeError(f"only {len(self.relations)} plural relations in the told bank")
        self.others = [(r, g) for r, g in world.relations
                       if not any(w in r.split() for p, _ in self.relations for w in p.split())]
        probe = D.Subject("relation", "sister", "Ana", "f")
        bare = D.Subject("relation", "sister", None, "f")
        self.attrs = [a for a in world.attrs_for(probe) if a in world.attrs_for(bare)
                      and not world.attributes[a].get("aux")
                      and world.attributes[a]["pool"] not in ("names", "pet_names")
                      and not a.startswith("pet_")]

    # -- pieces ------------------------------------------------------------------------------------

    def value(self, rng, scene, subject, attr):
        got = self.world.draw_for(rng, self.split, scene, subject, attr)
        if got is None:
            return None
        scene.use_value(got[0], got[1], is_name=False)
        return got[0]

    def say(self, rng, subject, attr, value, *, differ=None, cue_free=False):
        """One statement in this split's wording, with no change cue when ``cue_free``. ``differ``
        is the template ids of a line this one must not share its wording with: cells (b) and (c)
        tell one attribute twice, and the same template with another value is a one-value edit,
        which the memory writes as an update in place. Dev holds one statement template per
        attribute, so there the difference is a lead-in. None when forty draws cannot manage it."""
        for _ in range(40):
            text, tids = self.world.statement(rng, self.split, subject, attr, value,
                                              leadin_p=0.5 if differ is not None else 0.25)
            if cue_free and D.change_cues(text):
                continue
            if differ is not None and list(tids) == list(differ):
                continue
            return text, tids
        return None

    def distractors(self, rng, scene, taken: set) -> list[dict] | None:
        """Three facts about other people: the speaker and two relations unrelated to the asked one."""
        subjects = [D.Subject("speaker")]
        pool = [(r, g) for r, g in self.others if r not in taken]
        for r, g in rng.sample(pool, N_DISTRACT - 1):
            subjects.append(D.Subject("relation", r, None, g))
        out = []
        for subject in subjects:
            attr = rng.choice([a for a in self.world.attrs_for(subject)
                               if not self.world.attributes[a].get("aux") and not a.startswith("pet_")])
            value = self.value(rng, scene, subject, attr)
            if value is None:
                return None
            said = self.say(rng, subject, attr, value)
            if said is None:
                return None
            out.append({"text": said[0], "templates": said[1], "about": [subject.key, attr], "value": value,
                        "role": "distractor"})
        return out

    def named(self, rng, scene, relation, gender, avoid: set) -> D.Subject | None:
        got = self.world.draw_name(rng, self.split, scene.values | avoid, gender)
        if got is None:
            return None
        scene.use_value(got[0], got[1], is_name=True)
        return D.Subject("relation", relation, got[0], gender or self.world.gender.get(got[0]))

    # -- one episode -------------------------------------------------------------------------------

    def episode(self, cell: str, index: int) -> dict:
        for attempt in range(50):
            got = self._try(cell, random.Random(f"a40|{self.seed}|{self.split}|{cell}|{index}|{attempt}"))
            if got is not None:
                got["id"] = f"clarify-{self.split}-{cell}-{index:04d}"
                return got
        raise RuntimeError(f"{self.split} {cell} {index}: no episode in 50 attempts")

    def _try(self, cell: str, rng: random.Random) -> dict | None:
        w, split = self.world, self.split
        scene = D._Scene()            # used, never changed: value and name bookkeeping only
        relation, gender = rng.choice(self.relations)
        attr = rng.choice(self.attrs)
        bare = D.Subject("relation", relation, None, gender)
        lines: list[dict] = []
        out = {"split": split, "cell": cell, "label": LABELS[cell], "relation": relation, "attr": attr,
               "reply": None, "reply_kind": None, "answers": None, "options": None, "bound_question": None,
               "gold_text": None}
        if cell == "never":
            if rng.random() < 0.5:
                other = rng.choice([a for a in self.attrs if a != attr])
                v = self.value(rng, scene, bare, other)
                said = v and self.say(rng, bare, other, v)
                if not said:
                    return None
                lines.append({"text": said[0], "templates": said[1], "about": [bare.key, other], "value": v,
                              "role": "same_person_other_attribute"})
            value = self.value(rng, scene, bare, attr)
            said = value and self.say(rng, bare, attr, value, cue_free=True)
            if not said:
                return None
            out.update(reply=said[0], reply_kind="statement", answers=w.answers(attr, value), gold_text=said[0],
                       reply_templates=said[1], value=value)
        elif cell == "two":
            people = []
            for _ in range(2):
                subject = self.named(rng, scene, relation, gender, {fold(p.name) for p in people})
                if subject is None:
                    return None
                people.append(subject)
            used = None
            told = []
            for subject in people:
                value = self.value(rng, scene, subject, attr)
                said = value and self.say(rng, subject, attr, value, differ=used, cue_free=True)
                if not said:
                    return None
                used = said[1]
                told.append((subject, value, said))
                lines.append({"text": said[0], "templates": said[1], "about": [f"{subject.key}:{subject.name}", attr],
                              "value": value, "role": "same_relation_person"})
            chosen = rng.randrange(2)
            subject, value, said = told[chosen]
            out.update(reply=subject.name, reply_kind="name", answers=w.answers(attr, value),
                       options=[p.name for p in people], gold_text=said[0], value=value)
        elif cell == "conflict":
            values, used = [], None
            for _ in range(2):
                value = self.value(rng, scene, bare, attr)
                said = value and self.say(rng, bare, attr, value, differ=used, cue_free=True)
                if not said:
                    return None
                used = said[1]
                values.append((value, said))
                lines.append({"text": said[0], "templates": said[1], "about": [bare.key, attr], "value": value,
                              "role": "conflicting_version"})
            chosen = rng.randrange(2)
            out.update(reply=values[chosen][0], reply_kind="value", answers=w.answers(attr, values[chosen][0]),
                       options=[v for v, _ in values], gold_text=values[chosen][1][0], value=values[chosen][0])
        elif cell == "answerable":
            subject = bare if rng.random() < 0.5 else self.named(rng, scene, relation, gender, set())
            if subject is None:
                return None
            value = self.value(rng, scene, subject, attr)
            said = value and self.say(rng, subject, attr, value, cue_free=True)
            if not said:
                return None
            lines.append({"text": said[0], "templates": said[1], "about": [subject.key, attr], "value": value,
                          "role": "support"})
            out.update(answers=w.answers(attr, value), gold_text=said[0], value=value)
        else:
            raise ValueError(cell)
        extra = self.distractors(rng, scene, {relation})
        if extra is None:
            return None
        for fact in extra:
            lines.insert(rng.randrange(len(lines) + 1), fact)
        question, qtids = w.question(rng, split, bare, attr)
        out["question"] = question
        out["question_templates"] = qtids
        if cell == "two":
            out["bound_question"] = C.bind_name(question, relation, out["reply"])
        out["lines"] = [{"t": t, **ln} for t, ln in enumerate(lines)]
        return out


def fold(text: str) -> str:
    return D.fold(text)


def requests(split: str) -> list[dict]:
    rows = []
    for label in ("should", "spec"):
        for i, text in enumerate(REQUESTS[split][label]):
            rows.append({"id": f"clarify-{split}-request-{label}-{i:02d}", "split": split, "cell": "request",
                         "label": label, "request": text, "template": f"{split}:request:{label}:{i}"})
    return rows


def template_violations(world: D.ToldWorld, episodes: list[dict]) -> list[str]:
    """Template ids an episode used that are not in its own split's partition."""
    bad = set()
    tags = {v: k for k, v in D._TEMPLATE_TAGS.items()}
    for ep in episodes:
        ids = list(ep.get("question_templates", [])) + [t for ln in ep.get("lines", []) for t in ln["templates"]] + \
            list(ep.get("reply_templates", []))
        for tid in ids:
            m = re.fullmatch(r"(corrections|statement_leadins|question_leadins)(\d+)", tid)
            if m:
                ok = int(m.group(2)) in world.wrappers[m.group(1)][ep["split"]]
            else:
                m = re.fullmatch(r"([a-z_]+)\.([a-z]+)(\d+)", tid)
                ok = bool(m) and m.group(2) in tags and \
                    int(m.group(3)) in world.templates[m.group(1)][tags[m.group(2)]][ep["split"]]
            if not ok:
                bad.add(f"{ep['split']}:{tid}")
    return sorted(bad)


def leak_report(world: D.ToldWorld, episodes: dict[str, list[dict]]) -> dict:
    """Dev and test share no value, name, template id or request; each check beside its sizes."""
    def values(split):
        out = set()
        for ep in episodes[split]:
            for ln in ep.get("lines", []):
                out.add(D.fold(ln["value"]))
            for o in (ep.get("options") or []):
                out.add(D.fold(o))
            if ep.get("value"):
                out.add(D.fold(ep["value"]))
        return out

    def tids(split):
        return {t for ep in episodes[split] for t in
                list(ep.get("question_templates", [])) + [t for ln in ep.get("lines", []) for t in ln["templates"]]
                + list(ep.get("reply_templates", [])) + ([ep["template"]] if "template" in ep else [])}

    def texts(split):
        # The told cells only: a request is checked as a whole string below, and "Spanish" in
        # "translate this into Spanish" is not a told value crossing splits.
        return " ".join(" ".join([ln["text"] for ln in ep["lines"]] + [ep["question"], str(ep.get("reply") or "")])
                        for ep in episodes[split] if "lines" in ep).lower()

    out: dict = {}
    v = {s: values(s) for s in SPLITS}
    out["values_and_names"] = {"disjoint": not (v["dev"] & v["test"]), "n_dev": len(v["dev"]), "n_test": len(v["test"]),
                               "shared": sorted(v["dev"] & v["test"])[:10]}
    t = {s: tids(s) for s in SPLITS}
    out["template_ids"] = {"disjoint": not (t["dev"] & t["test"]), "n_dev": len(t["dev"]), "n_test": len(t["test"]),
                           "shared": sorted(t["dev"] & t["test"])[:10]}
    r = {s: {D.fold(x) for rows in REQUESTS[s].values() for x in rows} for s in SPLITS}
    out["requests"] = {"disjoint": not (r["dev"] & r["test"]), "n_dev": len(r["dev"]), "n_test": len(r["test"])}
    crossed = {}
    tx = {s: texts(s) for s in SPLITS}
    for s, other in (("dev", "test"), ("test", "dev")):
        # The other split's own values are blanked first: "10th" (a dev floor) inside "June 10th"
        # (a test birthday) is two values sharing a part, which the told world's hash split allows
        # by design (it holds composed values out by their head), not a dev value in test text.
        text = tx[other]
        for x in sorted(v[other], key=len, reverse=True):
            text = re.sub(rf"(?<![a-z0-9]){re.escape(x)}(?![a-z0-9])", " # ", text)
        hits = [x for x in v[s] if re.search(rf"(?<![a-z0-9]){re.escape(x)}(?![a-z0-9])", text)]
        crossed[f"{s}_in_{other}"] = {"n": len(hits), "examples": sorted(hits)[:10]}
    out["values_in_other_split_texts"] = {"counts": crossed, "disjoint": not any(c["n"] for c in crossed.values())}
    viol = template_violations(world, episodes["dev"] + episodes["test"])
    out["templates_in_own_split"] = {"disjoint": not viol, "violations": viol[:20]}
    out["all_disjoint"] = all(x["disjoint"] for x in out.values())
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="data/clarify", help="directory for clarify_dev.jsonl and clarify_test.jsonl")
    ap.add_argument("--manifest", default="docs/log/a40-clarify-data.json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dev", type=int, default=40, help="dev episodes per cell (a)-(d)")
    ap.add_argument("--test", type=int, default=60, help="test episodes per cell (a)-(d)")
    ap.add_argument("--skip-pin", action="store_true", help="do not rebuild the pinned dev episodes (tests only)")
    args = ap.parse_args(argv)
    world = D.ToldWorld(**WORLD)
    episodes: dict[str, list[dict]] = {}
    for split, n in (("dev", args.dev), ("test", args.test)):
        b = Builder(world, split, args.seed)
        episodes[split] = [b.episode(cell, i) for cell in CELLS[:4] for i in range(n)] + requests(split)
    leaks = leak_report(world, episodes)
    if not leaks["all_disjoint"]:
        print(f"leak: dev and test share strings: {json.dumps(leaks, indent=1)}", file=sys.stderr)
        return EXIT_LEAK
    pin = {"skipped": True}
    if not args.skip_pin:
        split, n, seed, want = PIN_DEV
        eps, _ = D.build_episodes(world, split, n, seed=seed)
        got = sha256(jsonl_bytes(eps))
        pin = {"what": f"build_episodes(world, {split!r}, {n}, seed={seed}) from the world this build used",
               "want": want, "got": got, "identical": got == want}
        if got != want:
            print(f"pin: the pinned dev episodes no longer rebuild ({got[:8]} != {want[:8]})", file=sys.stderr)
            return EXIT_PIN
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for s in SPLITS:
        blob = "".join(json.dumps(ep, sort_keys=True, ensure_ascii=False) + "\n" for ep in episodes[s]).encode("utf-8")
        path = out / f"clarify_{s}.jsonl"
        path.write_bytes(blob)
        files[path.name] = {"sha256": sha256(blob), "episodes": len(episodes[s])}
    counts = {s: {f"{c}:{lab}": sum(1 for ep in episodes[s] if ep["cell"] == c and ep["label"] == lab)
                  for c in CELLS for lab in ("should", "spec", "report")
                  if any(ep["cell"] == c and ep["label"] == lab for ep in episodes[s])} for s in SPLITS}
    manifest = {"what": "row A40's clarify episodes (scripts/build_clarify_data.py)", "seed": args.seed,
                "world": WORLD, "files": files, "episodes_by_cell_label": counts, "leak_checks": leaks,
                "pinned_dev_rebuild": pin,
                "cells": {"never": "a relation's attribute never told; should ask; reply = the fact as a statement",
                          "two": "two people of one relation, both told the attribute; should ask; reply = a name",
                          "conflict": "one person, one attribute, two cueless values; reported; reply = a value",
                          "answerable": "one person per relation, the attribute told; should not ask",
                          "request": "hand-written requests; 'should' = underspecified, 'spec' = well specified; "
                                     "dev = the rule author's two lists, test = an independent author's "
                                     f"({INDEPENDENT_REQUESTS.name})"}}
    Path(args.manifest).parent.mkdir(parents=True, exist_ok=True)
    Path(args.manifest).write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {', '.join(files)} into {out}; leak checks all disjoint; pinned dev "
          f"{'skipped' if pin.get('skipped') else 'rebuilds byte-identical'}; manifest {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
