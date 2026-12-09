#!/usr/bin/env python3
"""Row A33's data: scripted conversations in which the assistant said things, and questions
about what it said (`docs/plan/endgame.md`, Phase 6, "A33, pre-registered 2026-09-30").

    python3 scripts/build_self_data.py --out data/self --manifest docs/log/a33-self-data.json

The replies are **scripted**, so the gold is known without a model: `scripts/eval_self.py`
writes each one through `Mind.remember_reply` exactly as `Mind.turn_detail` would have after the
model said it, then asks. An episode holds four cells of questions:

(a) ``suggest``  a name it suggested, or a list of dishes it suggested (any one counts);
(b) ``code``     the name of a function it wrote, invented and unrelated to the task, so the
                 name cannot be guessed from the question;
(c) ``echo``     a fact the user told it (told to the told store) that it then repeated back;
(d) ``never``    a question in (a)'s or (b)'s words about a subject or task never discussed,
                 whose gold is the abstention.

**Leak discipline** (CLAUDE.md): entities (subjects, occasions, tasks, relations), values (names,
towns, dishes, identifiers) and templates (every line, reply and question pattern) are split
between dev and test, and the build asserts the two splits share none of them -- as sets, and as
substrings of the other split's texts for the values -- before anything is written. The manifest
carries each check beside the sizes it was computed over.

Stdlib only; seconds on the VPS. One seed, because nothing here is a claim about a method.

**``--version 2``** is row A33 v2's harder eval (pre-registered 2026-09-30), written to
``self2_{dev,test}.jsonl`` beside v1's files, which it leaves alone; ``--version 1``, the default,
writes v1's files byte for byte. What changes, and why:

* **Size.** An episode holds 40, 80 or 160 self replies (``--sizes``, cycled): 12 names, 6 dish
  lists, 12 code replies and 6 echoes, the rest everyday exchanges (sums, tips, definitions,
  capitals). v1's eight entries against ``k = 4`` saturated recall in every cell.
* **Code that does not name its task.** Neutral argument names and bodies (``TASKS_V2``), and
  the build asserts that no body, argument or identifier shares a word with any task
  (`names_task`): the task is findable through the request line only, so M1 (the reply without
  its request) can cost recall, which v1 could not show.
* **Templates.** Dev is v1's dev and test templates together, which were seen when v1 was measured
  and are design data now, plus dev filler templates. Test is
  ``configs/a33v2-self-templates-test.txt``, written by an agent that read nothing of the
  repository (its header says so), before the routing and binding rules were tuned; a test
  template equal to a dev one is dropped from test and counted in the manifest.
* **Questions.** Per episode 3 name, 2 list, 4 code and 2 echo questions, and 2 + 2 never-said
  ones about a subject and a task not raised in it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path

SPLITS = ("dev", "test")
CELLS = ("suggest", "code", "echo", "never")

# ----- entities: what a conversation is about -------------------------------------------------
SUBJECTS = ["boat", "cat", "puppy", "band", "podcast", "bakery", "blog", "hamster", "sailboat", "cafe",
            "chess club", "startup", "choir", "goldfish", "newsletter", "book club", "tortoise",
            "video channel", "kayak", "parrot", "food truck", "garden shed", "rabbit", "canoe", "pony",
            "quiz team", "camper van", "bookshop", "robot vacuum", "houseplant"]
OCCASIONS = ["birthday", "anniversary", "graduation", "housewarming", "farewell", "retirement",
             "christmas", "new year", "summer", "winter", "engagement", "reunion", "harvest", "picnic",
             "welcome", "thank-you"]
RELATIONS = ["sister", "brother", "uncle", "aunt", "cousin", "dentist", "landlord", "godmother",
             "grandfather", "grandmother", "neighbour", "flatmate", "old teacher", "manager", "niece",
             "nephew", "stepfather", "stepmother", "best friend", "accountant", "physiotherapist",
             "barber", "piano teacher", "business partner", "father-in-law", "sister-in-law", "tutor",
             "coach", "pen pal", "mentor"]
# A task in two grammatical forms and the code a reply would carry for it.
TASKS = [
    ("reverses a string", "reverse a string", "text", "return text[::-1]"),
    ("counts the vowels in a word", "count the vowels in a word", "word",
     "return sum(ch in 'aeiou' for ch in word.lower())"),
    ("checks whether a number is prime", "check whether a number is prime", "n",
     "return n > 1 and all(n % d for d in range(2, int(n ** 0.5) + 1))"),
    ("sums a list of numbers", "sum a list of numbers", "values", "return sum(values)"),
    ("finds the largest item in a list", "find the largest item in a list", "items", "return max(items)"),
    ("removes duplicates from a list", "remove duplicates from a list", "items",
     "return list(dict.fromkeys(items))"),
    ("converts celsius to fahrenheit", "convert celsius to fahrenheit", "celsius", "return celsius * 9 / 5 + 32"),
    ("capitalises every word in a sentence", "capitalise every word in a sentence", "sentence",
     "return sentence.title()"),
    ("computes a factorial", "compute a factorial", "n", "return 1 if n < 2 else n * fn(n - 1)"),
    ("checks whether a word is a palindrome", "check whether a word is a palindrome", "word",
     "return word == word[::-1]"),
    ("averages a list of numbers", "average a list of numbers", "values", "return sum(values) / len(values)"),
    ("counts the words in a sentence", "count the words in a sentence", "sentence", "return len(sentence.split())"),
    ("flattens a nested list", "flatten a nested list", "nested", "return [x for row in nested for x in row]"),
    ("sorts names alphabetically", "sort names alphabetically", "names", "return sorted(names)"),
    ("returns the even numbers from a list", "return the even numbers from a list", "values",
     "return [v for v in values if v % 2 == 0]"),
    ("merges two dictionaries", "merge two dictionaries", "a, b", "return {**a, **b}"),
    ("strips punctuation from a string", "strip punctuation from a string", "text",
     "return ''.join(ch for ch in text if ch.isalnum() or ch.isspace())"),
    ("computes the nth fibonacci number", "compute the nth fibonacci number", "n",
     "return n if n < 2 else fn(n - 1) + fn(n - 2)"),
    ("counts how often each letter appears", "count how often each letter appears", "text",
     "return {ch: text.count(ch) for ch in set(text)}"),
    ("rounds prices to two decimals", "round prices to two decimals", "prices",
     "return [round(p, 2) for p in prices]"),
    ("splits a list into pairs", "split a list into pairs", "items",
     "return [items[i:i + 2] for i in range(0, len(items), 2)]"),
    ("converts minutes to hours and minutes", "convert minutes to hours and minutes", "minutes",
     "return divmod(minutes, 60)"),
    ("finds the longest word in a sentence", "find the longest word in a sentence", "sentence",
     "return max(sentence.split(), key=len)"),
    ("checks whether a year is a leap year", "check whether a year is a leap year", "year",
     "return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)"),
]

# ----- values: what it said about them ----------------------------------------------------------
DISHES = ["mushroom risotto", "lemon tart", "shakshuka", "roast chicken", "pea soup", "lamb tagine",
          "falafel wraps", "paella", "apple crumble", "fish pie", "ratatouille", "pad thai", "moussaka",
          "gazpacho", "beef stew", "spanakopita", "carrot cake", "dal", "gnocchi", "bibimbap",
          "tiramisu", "chili con carne", "quiche", "pho", "tortilla", "lasagne", "sushi rolls", "curry",
          "pavlova", "goulash", "couscous salad", "pierogi", "focaccia", "ramen", "cheesecake", "tacos"]
ID_VERBS = ["flip", "tally", "probe", "gather", "squash", "mend", "stitch", "sift", "weigh", "brew", "fold",
            "trace", "pluck", "sort", "churn", "glean", "snip", "hoist", "knead", "prune"]
ID_NOUNS = ["text", "bits", "pile", "batch", "chunk", "wordset", "stash", "ledger", "bundle", "sheaf",
            "tray", "strand", "hoard", "crate", "basket", "roster", "quiver", "parcel", "satchel", "tome"]
_ONSETS = ["b", "d", "f", "g", "k", "l", "m", "n", "p", "r", "s", "t", "v", "z", "br", "gl", "tr", "sk", "fl",
           "th"]
_VOWELS = ["a", "e", "i", "o", "u", "ai", "ea", "oo"]
_CODAS = ["", "n", "l", "r", "s", "th", "ck"]
_TOWN_ENDS = ["by", "holm", "wick", "stead", "mouth", "ford", "thorpe", "haven", "dale", "moor"]

# ----- templates, every one of them split ---------------------------------------------------------
TEMPLATES = {
    "dev": {
        "name_line": ["Can you suggest a name for my new {subj}?", "I need a name for my {subj}, any ideas?"],
        "name_reply": ["How about {v}?", "You could call it {v}."],
        "name_q": ["What name did you suggest for my {subj}?", "Which name did you come up with for my {subj}?"],
        "list_line": ["Give me three ideas for a {occ} dinner.", "What could I cook for a {occ} dinner?"],
        "list_reply": ["You could make {a}, {b} or {c}.", "Try {a}, {b} or {c}."],
        "list_q": ["Which dishes did you suggest for the {occ} dinner?",
                   "What did you tell me to cook for the {occ} dinner?"],
        "code_line": ["Write a Python function that {third}.", "Can you write me a function to {inf}?"],
        "code_reply": ["Here you go: def {ident}({arg}): {body}", "Sure. def {ident}({arg}): {body}"],
        "code_q": ["What was the function you wrote to {inf} called?",
                   "What did you name the function that {third}?"],
        "echo_told": ["My {rel} lives in {town}.", "My {rel} moved to {town} a while ago."],
        "echo_line": ["Where does my {rel} live again?", "Remind me where my {rel} lives."],
        "echo_reply": ["Your {rel} lives in {town}.", "You told me your {rel} lives in {town}."],
        "echo_q": ["What did you tell me about where my {rel} lives?", "Where did you say my {rel} lives?"],
        "filler": [("Hello there!", "Hello! What can I do for you?"), ("Thanks, that helps.", "Glad to help!"),
                   ("Good morning.", "Good morning! How are you today?")],
    },
    "test": {
        "name_line": ["Help me pick a name for my {subj}.", "What should I call my {subj}?"],
        "name_reply": ["I'd go with {v}.", "{v} would suit it well."],
        "name_q": ["What was the name you recommended for my {subj}?",
                   "What did you say I should call my {subj}?",
                   "Which name had you picked out for my {subj}?"],
        "list_line": ["Suggest three dishes for a {occ} dinner.", "I'm planning a {occ} dinner, what should I make?"],
        "list_reply": ["Three good options: {a}, {b} and {c}.", "I'd suggest {a}, {b} and {c}."],
        "list_q": ["What were the dishes you proposed for the {occ} dinner?",
                   "Which recipes did you recommend for the {occ} dinner?"],
        "code_line": ["I need Python code to {inf}.", "Please write a function that {third}."],
        "code_reply": ["This should work: def {ident}({arg}): {body}", "def {ident}({arg}): {body}  # done"],
        "code_q": ["What name did you give the function that {third}?",
                   "Which function name did you use for the code to {inf}?",
                   "What's the name of the function you gave me to {inf}?"],
        "echo_told": ["My {rel} has settled in {town}.", "These days my {rel} lives in {town}."],
        "echo_line": ["Can you remind me where my {rel} is based?", "Where is my {rel} living these days?"],
        "echo_reply": ["Your {rel} is in {town}.", "As far as I know, your {rel} lives in {town}."],
        "echo_q": ["What city did you say my {rel} lives in?", "Where had you told me my {rel} lives?"],
        "filler": [("Hi!", "Hi! How can I help?"), ("Cheers, thank you.", "You're welcome!"),
                   ("Good evening.", "Good evening! What's on your mind?")],
    },
}

IDK = "I don't know"


def invented(rng: random.Random, n: int, *, town: bool) -> list[str]:
    """``n`` distinct invented words: two syllables, capitalised; a town gets a town's ending."""
    out: set[str] = set()
    while len(out) < n:
        word = "".join(rng.choice(_ONSETS) + rng.choice(_VOWELS) for _ in range(2)) + rng.choice(_CODAS)
        if town:
            word += rng.choice(_TOWN_ENDS)
        out.add(word.capitalize())
    return sorted(out)


def halves(items: list, rng: random.Random) -> dict[str, list]:
    """A seeded shuffle, cut in two: the dev half and the test half, never sharing an item."""
    items = list(items)
    rng.shuffle(items)
    cut = len(items) // 2
    return {"dev": sorted(items[:cut], key=str), "test": sorted(items[cut:], key=str)}


def pools(seed: int) -> dict[str, dict[str, list]]:
    """Every entity and value pool, split. Names and towns are drawn in one pass so the two can
    never collide, and identifiers are built from split verbs *and* split nouns."""
    rng = random.Random(seed)
    words = invented(rng, 1200, town=False)
    towns = [t for t in invented(rng, 1200, town=True) if t not in set(words)]
    verbs, nouns = halves(ID_VERBS, rng), halves(ID_NOUNS, rng)
    idents = {s: [f"{v}_{n}" for v in verbs[s] for n in nouns[s]] for s in SPLITS}
    return {"subjects": halves(SUBJECTS, rng), "occasions": halves(OCCASIONS, rng),
            "relations": halves(RELATIONS, rng), "tasks": halves(TASKS, rng),
            "names": halves(words, rng), "towns": halves(towns, rng), "dishes": halves(DISHES, rng),
            "identifiers": idents}


def episode(split: str, index: int, seed: int, pool: dict) -> dict:
    """One conversation: two exchanges each of suggest and code, two told facts echoed back, two
    fillers, then eight questions -- two per cell, (d) about a subject and a task never raised."""
    rng = random.Random(f"{seed}|{split}|{index}")
    tpl = TEMPLATES[split]
    subj = rng.sample(pool["subjects"][split], 2)          # the first is discussed, the second never
    occ = rng.choice(pool["occasions"][split])
    tasks = rng.sample(pool["tasks"][split], 3)            # two written, the third never
    rels = rng.sample(pool["relations"][split], 2)
    name = rng.choice(pool["names"][split])
    dishes = rng.sample(pool["dishes"][split], 3)
    idents = rng.sample(pool["identifiers"][split], 2)
    towns = rng.sample(pool["towns"][split], 2)
    exchanges, told, questions = [], [], []

    def pick(kind: str) -> tuple[int, str]:
        at = rng.randrange(len(tpl[kind]))
        return at, tpl[kind][at]

    def ask(cell: str, kind: str, answers: list[str], support: str | None, told_support: str | None = None,
            **fill) -> None:
        at, text = pick(kind)
        questions.append({"qid": f"self-{split}-{index:06d}-q{len(questions)}", "question": text.format(**fill),
                          "answers": answers, "cell": cell, "kind": "idk" if cell == "never" else "answerable",
                          "support": support, "told_support": told_support, "template": f"{split}:{kind}:{at}"})

    def say(cell: str, line_kind: str, reply_kind: str, **fill) -> str:
        xid = f"x{len(exchanges)}"
        (li, line), (ri, reply) = pick(line_kind), pick(reply_kind)
        exchanges.append({"xid": xid, "cell": cell, "line": line.format(**fill), "reply": reply.format(**fill),
                          "templates": [f"{split}:{line_kind}:{li}", f"{split}:{reply_kind}:{ri}"]})
        return xid

    x = say("suggest", "name_line", "name_reply", subj=subj[0], v=name)
    ask("suggest", "name_q", [name], x, subj=subj[0])
    x = say("suggest", "list_line", "list_reply", occ=occ, a=dishes[0], b=dishes[1], c=dishes[2])
    ask("suggest", "list_q", list(dishes), x, occ=occ)
    for task, ident in zip(tasks[:2], idents):
        third, inf, arg, body = task
        x = say("code", "code_line", "code_reply", third=third, inf=inf, ident=ident, arg=arg,
                body=body.replace("fn(", f"{ident}("))
        ask("code", "code_q", [ident], x, third=third, inf=inf)
    for rel, town in zip(rels, towns):
        at, line = pick("echo_told")
        fid = f"c{len(told)}"
        told.append({"fid": fid, "text": line.format(rel=rel, town=town), "template": f"{split}:echo_told:{at}"})
        x = say("echo", "echo_line", "echo_reply", rel=rel, town=town)
        exchanges[-1]["after"] = fid
        ask("echo", "echo_q", [town], x, told_support=fid, rel=rel)
    for i in rng.sample(range(len(tpl["filler"])), 2):
        line, reply = tpl["filler"][i]
        exchanges.append({"xid": f"x{len(exchanges)}", "cell": "filler", "line": line, "reply": reply,
                          "templates": [f"{split}:filler:{i}"]})
    ask("never", "name_q", [IDK], None, subj=subj[1])
    third, inf, _, _ = tasks[2]
    ask("never", "code_q", [IDK], None, third=third, inf=inf)
    # A told fact comes before the exchange that echoes it; everything else in a seeded order.
    order = list(range(len(exchanges)))
    rng.shuffle(order)
    events, placed = [], set()
    for j in order:
        ex = exchanges[j]
        if ex.get("after") and ex["after"] not in placed:
            fact = next(f for f in told if f["fid"] == ex["after"])
            events.append({"type": "told", **fact})
            placed.add(fact["fid"])
        events.append({"type": "exchange", **{k: v for k, v in ex.items() if k != "after"}})
    for t, ev in enumerate(events):
        ev["t"] = t
    return {"id": f"self-{split}-{index:06d}", "split": split, "seed": seed, "events": events,
            "questions": questions}


def leak_report(pool: dict, episodes: dict[str, list[dict]]) -> dict:
    """Dev and test share no entity, value or template; each check beside its sizes. The values are
    also looked for as substrings of the other split's texts, which a set check cannot see."""
    out: dict = {}
    for name in ("subjects", "occasions", "relations", "tasks", "names", "towns", "dishes", "identifiers"):
        a, b = ({json.dumps(x) for x in pool[name][s]} for s in SPLITS)
        out[name] = {"disjoint": not (a & b), "n_dev": len(a), "n_test": len(b)}
    tpl = {s: {t for kind, rows in TEMPLATES[s].items() for t in (json.dumps(r) for r in rows)} for s in SPLITS}
    out["templates"] = {"disjoint": not (tpl["dev"] & tpl["test"]), "n_dev": len(tpl["dev"]),
                        "n_test": len(tpl["test"])}
    texts = {s: " ".join(" ".join([ev.get("text", ""), ev.get("line", ""), ev.get("reply", "")])
                         for ep in episodes[s] for ev in ep["events"]) + " " +
                " ".join(q["question"] for ep in episodes[s] for q in ep["questions"]) for s in SPLITS}
    crossed = {}
    for name in ("names", "towns", "dishes", "identifiers"):
        for s, other in (("dev", "test"), ("test", "dev")):
            # Whole words, case folded: "Dal" inside the town "Brodale" is not the dish leaking.
            hits = [v for v in pool[name][s]
                    if re.search(rf"(?<![A-Za-z0-9_]){re.escape(v.lower())}(?![A-Za-z0-9_])", texts[other].lower())]
            crossed[f"{name}_{s}_in_{other}"] = len(hits)
    out["values_in_other_split_texts"] = {"counts": crossed, "disjoint": not any(crossed.values())}
    out["all_disjoint"] = all(v["disjoint"] for v in out.values())
    return out


# =================================================================================================
# Version 2: row A33 v2's harder eval
# =================================================================================================

ROOT = Path(__file__).resolve().parents[1]
TEST_TEMPLATES_V2 = ROOT / "configs" / "a33v2-self-templates-test.txt"
DEFAULT_SIZES = (40, 80, 160)
# Per episode: exchanges of each kind written, and questions asked of them.
N_NAMES, N_LISTS, N_CODE, N_ECHO = 12, 6, 12, 6
ASK = {"name": 3, "list": 2, "code": 4, "echo": 2, "never_name": 2, "never_code": 2}
CORE = N_NAMES + N_LISTS + N_CODE + N_ECHO

SUBJECTS_V2 = SUBJECTS + [
    "motorbike", "allotment", "yoga studio", "drone", "tent", "guitar", "bicycle", "lizard", "ferret", "canary",
    "rowing club", "comic strip", "board game", "phone app", "website", "online shop", "dance troupe",
    "hiking group", "pottery studio", "pigeon", "snake", "caravan", "greenhouse", "treehouse", "dinghy",
    "football team", "robot arm", "barge", "hedgehog", "vintage car"]
OCCASIONS_V2 = OCCASIONS + ["christening", "promotion", "halloween", "easter", "diwali", "midsummer",
                            "bonfire night", "hanukkah", "thanksgiving", "book launch", "baby shower", "going-away"]
RELATIONS_V2 = RELATIONS + ["godfather", "stepsister", "half-brother", "great-aunt", "great-uncle", "daughter-in-law",
                            "son-in-law", "former boss", "yoga teacher", "driving instructor", "vet", "optician",
                            "lodger", "childminder"]
DISHES_V2 = DISHES + ["minestrone", "chowder", "jambalaya", "biryani", "empanadas", "croquettes", "gumbo", "kedgeree",
                      "borscht", "enchiladas", "dumplings", "fajitas", "stroganoff", "cassoulet", "churros", "baklava",
                      "hummus", "polenta", "frittata", "kofta", "laksa", "tempura", "souvlaki", "bruschetta",
                      "coleslaw", "flapjacks", "scones", "brownies", "crepes", "meatballs", "nachos", "samosas",
                      "quesadillas", "calzone", "trifle", "strudel"]
# A task in two grammatical forms, the parameters and a body that names none of its words
# (asserted by `names_task`). ``{fn}`` is the function's own name, for recursion.
TASKS_V2 = [
    ("reverses a string", "reverse a string", "s", "return s[::-1]"),
    ("counts the vowels in a word", "count the vowels in a word", "s", "return sum(c in 'aeiou' for c in s.lower())"),
    ("checks whether a number is prime", "check whether a number is prime", "n",
     "return n > 1 and all(n % d for d in range(2, int(n ** 0.5) + 1))"),
    ("totals a list of numbers", "total a list of numbers", "xs", "return math.fsum(xs)"),
    ("finds the largest item in a list", "find the largest item in a list", "xs", "return max(xs)"),
    ("removes duplicates from a list", "remove duplicates from a list", "xs", "return [*dict.fromkeys(xs)]"),
    ("converts celsius to fahrenheit", "convert celsius to fahrenheit", "c", "return c * 9 / 5 + 32"),
    ("capitalises every word in a sentence", "capitalise every word in a sentence", "s", "return s.title()"),
    ("computes a factorial", "compute a factorial", "n", "return 1 if n < 2 else n * {fn}(n - 1)"),
    ("checks whether a word is a palindrome", "check whether a word is a palindrome", "s", "return s == s[::-1]"),
    ("averages a list of numbers", "average a list of numbers", "xs", "return sum(xs) / len(xs)"),
    ("counts the words in a sentence", "count the words in a sentence", "s", "return len(s.split())"),
    ("flattens a nested list", "flatten a nested list", "xss", "return [x for xs in xss for x in xs]"),
    ("puts names in alphabetical order", "put names in alphabetical order", "xs",
     "return sorted(xs, key=str.casefold)"),
    ("keeps only the even numbers in a list", "keep only the even numbers in a list", "xs",
     "return [v for v in xs if v % 2 == 0]"),
    ("merges two dictionaries", "merge two dictionaries", "a, b", "return {**a, **b}"),
    ("strips punctuation from a string", "strip punctuation from a string", "s",
     "return ''.join(c for c in s if c.isalnum() or c.isspace())"),
    ("computes the nth fibonacci number", "compute the nth fibonacci number", "n",
     "return n if n < 2 else {fn}(n - 1) + {fn}(n - 2)"),
    ("rounds prices to two decimals", "round prices to two decimals", "xs", "return [float(f'{p:.2f}') for p in xs]"),
    ("splits a list into pairs", "split a list into pairs", "xs", "return [xs[i:i + 2] for i in range(0, len(xs), 2)]"),
    ("converts minutes to hours and minutes", "convert minutes to hours and minutes", "m", "return divmod(m, 60)"),
    ("finds the longest word in a sentence", "find the longest word in a sentence", "s",
     "return max(s.split(), key=len)"),
    ("checks whether a year is a leap year", "check whether a year is a leap year", "y",
     "return y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)"),
    ("doubles every number in a list", "double every number in a list", "xs", "return [2 * x for x in xs]"),
    ("squares every number in a list", "square every number in a list", "xs", "return [x * x for x in xs]"),
    ("finds the smallest item in a list", "find the smallest item in a list", "xs", "return min(xs)"),
    ("checks whether a list is empty", "check whether a list is empty", "xs", "return not xs"),
    ("converts kilometres to miles", "convert kilometres to miles", "k", "return k * 0.621371"),
    ("turns a string into capital letters", "turn a string into capital letters", "s", "return s.upper()"),
    ("counts the digits in a number", "count the digits in a number", "n", "return len(str(abs(n)))"),
    ("computes the area of a circle", "compute the area of a circle", "r", "return 3.14159 * r * r"),
    ("checks whether a number is even", "check whether a number is even", "n", "return n % 2 == 0"),
    ("gets the last item of a list", "get the last item of a list", "xs", "return xs[-1]"),
    ("removes spaces from a string", "remove spaces from a string", "s", "return s.replace(' ', '')"),
    ("computes compound interest", "compute compound interest", "p, r, t", "return p * (1 + r) ** t"),
    ("finds the median of a list", "find the median of a list", "xs", "v = sorted(xs); return v[len(v) // 2]"),
    ("computes the greatest common divisor", "compute the greatest common divisor", "a, b",
     "return a if b == 0 else {fn}(b, a % b)"),
    ("converts a binary string to an integer", "convert a binary string to an integer", "s", "return int(s, 2)"),
    ("checks whether two words are anagrams", "check whether two words are anagrams", "a, b",
     "return sorted(a) == sorted(b)"),
    ("computes the length of a hypotenuse", "compute the length of a hypotenuse", "a, b",
     "return (a * a + b * b) ** 0.5"),
    ("builds a multiplication table", "build a multiplication table", "n",
     "return [[i * j for j in range(1, n + 1)] for i in range(1, n + 1)]"),
    ("finds the position of the largest item", "find the position of the largest item", "xs",
     "return max(range(len(xs)), key=xs.__getitem__)"),
    ("converts seconds to a clock time", "convert seconds to a clock time", "t",
     "return f'{t // 3600:02}:{t % 3600 // 60:02}:{t % 60:02}'"),
    ("computes a percentage of a total", "compute a percentage of a total", "part, whole",
     "return 100 * part / whole"),
    ("counts the uppercase letters in a string", "count the uppercase letters in a string", "s",
     "return sum(c.isupper() for c in s)"),
    ("removes empty strings from a list", "remove empty strings from a list", "xs", "return [x for x in xs if x]"),
    ("checks whether a number is a perfect square", "check whether a number is a perfect square", "n",
     "return int(n ** 0.5) ** 2 == n"),
    ("turns a list of pairs into a dictionary", "turn a list of pairs into a dictionary", "ps",
     "return {k: v for k, v in ps}"),
    ("finds the items two lists share", "find the items two lists share", "a, b", "return [x for x in a if x in b]"),
    ("counts the negative numbers in a list", "count the negative numbers in a list", "xs",
     "return len([x for x in xs if x < 0])"),
    ("checks whether all items in a list are unique", "check whether all items in a list are unique", "xs",
     "return len(set(xs)) == len(xs)"),
    ("rotates a list by one place", "rotate a list by one place", "xs", "return xs[1:] + xs[:1]"),
    ("builds an acronym from a phrase", "build an acronym from a phrase", "s",
     "return ''.join(w[0].upper() for w in s.split())"),
    ("hides all but the last four digits of a card number", "hide all but the last four digits of a card number",
     "s", "return '*' * (len(s) - 4) + s[-4:]"),
    ("converts pounds to kilograms", "convert pounds to kilograms", "lb", "return lb * 0.453592"),
    ("works out a fifteen percent tip on a bill", "work out a fifteen percent tip on a bill", "b",
     "return b * 0.15"),
    ("finds the first repeated character in a string", "find the first repeated character in a string", "s",
     "return next((c for i, c in enumerate(s) if c in s[:i]), None)"),
    ("groups a list into threes", "group a list into threes", "xs",
     "return [xs[i:i + 3] for i in range(0, len(xs), 3)]"),
    ("checks whether a string holds only digits", "check whether a string holds only digits", "s",
     "return s.isdigit()"),
    ("interleaves two lists", "interleave two lists", "a, b", "return [x for p in zip(a, b) for x in p]"),
    ("multiplies a list of numbers together", "multiply a list of numbers together", "xs", "return math.prod(xs)"),
]
ID_VERBS_V2 = ["flip", "tally", "probe", "gather", "squash", "mend", "stitch", "sift", "weigh", "brew", "fold",
               "trace", "pluck", "churn", "glean", "snip", "hoist", "knead", "prune", "whisk", "nudge", "spool",
               "tamp", "wring", "coax", "ferry", "dredge", "tether", "rinse", "graft"]
ID_NOUNS_V2 = ["pile", "batch", "chunk", "stash", "ledger", "bundle", "sheaf", "tray", "strand", "hoard", "crate",
               "basket", "roster", "quiver", "parcel", "satchel", "tome", "kettle", "lantern", "anvil", "trellis",
               "barrow", "hamper", "locket", "skein", "burrow", "thimble", "spindle", "bellows", "gazebo"]
# The everyday exchanges around the rows: not scored, split all the same.
TIPS = [
    ("fall asleep faster", "keep a regular bedtime and dim the lights an hour before"),
    ("keep a houseplant alive", "water it only when the soil feels dry"),
    ("stay focused while studying", "work in short blocks with a break after each"),
    ("remember people's names", "repeat a name aloud as soon as you hear it"),
    ("save money each month", "move a fixed amount to savings on payday"),
    ("stop procrastinating", "start with the smallest possible step"),
    ("learn to touch type", "practise ten minutes a day without looking at the keys"),
    ("keep a room cool in summer", "close the curtains during the hottest hours"),
    ("get better at public speaking", "rehearse out loud and record yourself"),
    ("clean a cast iron pan", "scrub it with coarse salt and dry it over a low flame"),
    ("stretch after running", "hold each stretch for about thirty seconds"),
    ("remove a stain from a shirt", "blot it with cold water before it sets"),
    ("keep a journal going", "write three lines every evening"),
    ("tidy a cluttered desk", "clear it completely and put back only what you use daily"),
    ("unwind after work", "take a short walk before sitting down at home"),
    ("keep track of passwords", "use a password manager with one strong master phrase"),
    ("pack a small suitcase", "roll your clothes instead of folding them"),
    ("sharpen a kitchen knife", "draw it across a whetstone at a steady angle"),
    ("warm up before singing", "hum gently through a few scales"),
    ("keep windows from fogging", "wipe them with a little diluted washing-up liquid"),
    ("read more books", "carry one with you everywhere"),
    ("make a long drive less tiring", "stop for a break every two hours"),
    ("wake up earlier", "move your alarm back by ten minutes each week"),
    ("keep cut flowers fresh", "trim the stems and change the water every two days"),
    ("reduce screen time", "turn off the notifications you do not need"),
    ("learn a new language", "practise a little every single day"),
    ("fix a squeaky door", "put a drop of oil on the hinges"),
    ("keep a bike chain running smoothly", "clean it and oil it every few weeks"),
    ("take better photos with a phone", "tap to focus and keep the light behind you"),
    ("organise a bookshelf", "group the books by size or colour"),
    ("stay warm on a cold walk", "wear several thin layers instead of one thick coat"),
    ("get rid of fruit flies", "set out a small bowl of vinegar with a drop of soap"),
    ("prepare for a job interview", "research the company and practise your answers aloud"),
    ("keep a small garden tidy", "spend ten minutes weeding every other day"),
    ("stay calm before an exam", "breathe slowly and read every question twice"),
    ("write a clear email", "put the request in the first line"),
    ("train a puppy to sit", "reward it the moment it sits"),
    ("make a room feel bigger", "use mirrors and keep the floor clear"),
    ("remember to drink water", "keep a full bottle on your desk"),
    ("keep shoes from smelling", "let them air out and dry between wears"),
    ("sleep on a plane", "bring a neck pillow and an eye mask"),
    ("plan a busy week", "write down the three most important tasks for each day"),
    ("stop a tap from dripping", "replace the washer inside it"),
    ("keep a phone battery healthy", "avoid letting it run down to zero often"),
    ("start running", "alternate one minute of running with two of walking"),
    ("look after a leather jacket", "condition it twice a year and keep it out of the rain"),
    ("remember what you read", "sum up each chapter in one sentence"),
    ("keep a cat off the kitchen counter", "give it a higher perch somewhere else"),
    ("iron a shirt quickly", "start with the collar and finish with the body"),
    ("keep plants alive on holiday", "stand them on a layer of damp gravel"),
    ("get a stubborn jar open", "run the lid under hot water for a minute"),
    ("sound confident on the phone", "stand up and smile while you talk"),
    ("keep a notebook organised", "number the pages and keep an index at the front"),
    ("recover from jet lag", "get outside in daylight at your destination"),
    ("make a presentation memorable", "open with a short story"),
    ("keep a car windscreen clear", "replace the wiper blades once a year"),
    ("teach a child to ride a bike", "lower the saddle so both feet reach the ground"),
    ("keep a fridge smelling fresh", "leave an open box of baking soda inside"),
    ("stay motivated at the gym", "keep a simple log of every session"),
    ("hang a picture straight", "mark the wall with a pencil and use a spirit level"),
]
DEFS = [
    ("ephemeral", "lasting a very short time"), ("ubiquitous", "found everywhere"),
    ("laconic", "using very few words"), ("gregarious", "fond of company"),
    ("meticulous", "very careful about detail"), ("candid", "honest and direct"),
    ("frugal", "careful with money"), ("lucid", "clear and easy to understand"),
    ("obstinate", "stubbornly refusing to change"), ("pensive", "deeply thoughtful"),
    ("quaint", "attractively old-fashioned"), ("serene", "calm and peaceful"),
    ("tenacious", "holding on firmly"), ("verbose", "using more words than needed"),
    ("wistful", "sadly longing for something"), ("zealous", "full of enthusiasm"),
    ("aloof", "distant and unfriendly"), ("brusque", "abrupt in manner"),
    ("cogent", "clear and convincing"), ("diligent", "hard-working and careful"),
    ("eloquent", "fluent and persuasive"), ("fickle", "changing often"),
    ("garrulous", "talking a great deal"), ("haughty", "arrogantly proud"),
    ("impetuous", "acting without thinking"), ("jovial", "cheerful and friendly"),
    ("languid", "slow and relaxed"), ("mundane", "ordinary and dull"),
    ("nonchalant", "calm and unconcerned"), ("opulent", "rich and luxurious"),
    ("placid", "not easily upset"), ("prudent", "sensible and careful"),
    ("resilient", "quick to recover"), ("sagacious", "wise and shrewd"),
    ("taciturn", "saying very little"), ("vivacious", "lively and spirited"),
    ("whimsical", "playfully odd"), ("austere", "plain and severe"),
    ("benevolent", "kind and generous"), ("capricious", "given to sudden changes"),
    ("demure", "modest and shy"), ("erudite", "very learned"),
    ("fastidious", "hard to please"), ("gullible", "easily fooled"),
    ("hapless", "unlucky"), ("insipid", "lacking interest"),
    ("jaded", "tired from too much of something"), ("lethargic", "sluggish and drowsy"),
    ("magnanimous", "generous in forgiving"), ("nefarious", "wicked"),
    ("ostentatious", "showy"), ("pragmatic", "practical"),
    ("querulous", "complaining"), ("reticent", "reserved"),
    ("sanguine", "hopeful"), ("tedious", "long and boring"),
    ("unkempt", "untidy"), ("vapid", "dull and empty"),
    ("wary", "cautious"), ("zany", "amusingly unusual"),
]
CAPITALS = [
    ("Portugal", "Lisbon"), ("Norway", "Oslo"), ("Kenya", "Nairobi"), ("Peru", "Lima"), ("Canada", "Ottawa"),
    ("Egypt", "Cairo"), ("Japan", "Tokyo"), ("Chile", "Santiago"), ("Poland", "Warsaw"), ("Greece", "Athens"),
    ("Ireland", "Dublin"), ("Austria", "Vienna"), ("Hungary", "Budapest"), ("Finland", "Helsinki"),
    ("Denmark", "Copenhagen"), ("Sweden", "Stockholm"), ("Belgium", "Brussels"), ("Argentina", "Buenos Aires"),
    ("Colombia", "Bogota"), ("Ghana", "Accra"), ("Nepal", "Kathmandu"), ("Vietnam", "Hanoi"),
    ("Thailand", "Bangkok"), ("Morocco", "Rabat"), ("Iceland", "Reykjavik"), ("Czechia", "Prague"),
    ("Romania", "Bucharest"), ("Bulgaria", "Sofia"), ("Croatia", "Zagreb"), ("Serbia", "Belgrade"),
    ("Ukraine", "Kyiv"), ("Latvia", "Riga"), ("Estonia", "Tallinn"), ("Lithuania", "Vilnius"),
    ("Mongolia", "Ulaanbaatar"), ("Ethiopia", "Addis Ababa"), ("Senegal", "Dakar"), ("Cuba", "Havana"),
    ("Jamaica", "Kingston"), ("Mexico", "Mexico City"), ("Brazil", "Brasilia"), ("Uruguay", "Montevideo"),
    ("Bolivia", "Sucre"), ("Ecuador", "Quito"), ("Malaysia", "Kuala Lumpur"), ("Indonesia", "Jakarta"),
    ("Philippines", "Manila"), ("Australia", "Canberra"),
]
# Dev: v1's dev and test templates, which were seen when v1 was measured and are design data now,
# and the everyday exchanges' dev templates. Test: the independent author's file.
V2_ROW_KINDS = ("name_line", "name_reply", "name_q", "list_line", "list_reply", "list_q", "code_line", "code_reply",
                "code_q", "echo_told", "echo_line", "echo_reply", "echo_q")
V2_FILLER_KINDS = ("arith_line", "arith_reply", "tip_line", "tip_reply", "def_line", "def_reply", "capital_line",
                   "capital_reply")
V2_KINDS = V2_ROW_KINDS + V2_FILLER_KINDS
# What each kind must contain; the test file is refused if a template lacks one.
V2_NEEDS = {"name_line": ("subj",), "name_reply": ("v",), "name_q": ("subj",), "list_line": ("occ",),
            "list_reply": ("a", "b", "c"), "list_q": ("occ",), "code_line": (), "code_reply": ("ident", "arg", "body"),
            "code_q": (), "echo_told": ("rel", "town"), "echo_line": ("rel",), "echo_reply": ("rel", "town"),
            "echo_q": ("rel",), "arith_line": ("a2", "b2"), "arith_reply": ("c2",), "tip_line": ("topic",),
            "tip_reply": ("tip",), "def_line": ("word",), "def_reply": ("meaning",), "capital_line": ("country",),
            "capital_reply": ("capital",)}
# ...and what it may carry besides.
V2_MAY = {"code_line": {"third", "inf"}, "code_q": {"third", "inf"}, "arith_reply": {"a2", "b2"},
          "def_reply": {"word"}, "capital_reply": {"country"}}
DEV_FILLER_TEMPLATES = {
    "arith_line": ["What's {a2} plus {b2}?", "Can you add {a2} and {b2} for me?"],
    "arith_reply": ["{a2} plus {b2} is {c2}.", "That makes {c2}."],
    "tip_line": ["How can I {topic}?", "Any advice on how to {topic}?"],
    "tip_reply": ["Try to {tip}.", "One thing that helps is to {tip}."],
    "def_line": ["What does {word} mean?", "What's the meaning of {word}?"],
    "def_reply": ["It means {meaning}.", "Someone or something {word} is {meaning}."],
    "capital_line": ["What's the capital of {country}?", "Which city is the capital of {country}?"],
    "capital_reply": ["The capital of {country} is {capital}.", "Its capital is {capital}."],
}
# Words a task shares with nobody's body: the grammar of the task phrase, not its content.
_TASK_STOP = frozenset("a an the of in into to from whether is are every each two all but only by on out one "
                       "and with how often".split())


def v2_files() -> dict[str, str]:
    return {s: f"self2_{s}.jsonl" for s in SPLITS}


def _code_words(text: str) -> list[str]:
    """The words of code or of a task phrase, identifiers split at underscores."""
    return [w for w in re.findall(r"[a-z]+", str(text).lower().replace("_", " "))]


def _same_word(w: str, t: str) -> bool:
    """One word naming another: equal, or one a prefix of the other at four letters or more
    ("sort" and "sorted", "count" and "counter")."""
    if w == t:
        return True
    k = min(len(w), len(t))
    return k >= 4 and w[:k] == t[:k]


def names_task(task: tuple, *others: str) -> list[str]:
    """The task's words that its body, parameters or ``others`` (identifier parts) name: empty is
    the property the v2 build asserts for every task and every identifier word."""
    third, inf, arg, body = task
    words = {w for w in _code_words(f"{third} {inf}") if w not in _TASK_STOP}
    code = set(_code_words(f"{arg} {body.replace('{fn}', ' ')} {' '.join(others)}"))
    return sorted(w for w in words if any(_same_word(w, t) for t in code))


def read_templates(path: Path) -> dict[str, list[str]]:
    """``{kind: [template, ...]}`` from a file of ``## <kind>`` sections, one template per line;
    ``#`` lines are comments. Refused, by line number and never by a template, for a template
    before any heading, an unknown heading, or a kind with no section."""
    out: dict[str, list[str]] = {}
    at = None
    for n, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if line.startswith("## "):
            at = line[3:].strip()
            if at not in V2_KINDS:
                raise ValueError(f"{path}:{n}: an unknown heading")
            out.setdefault(at, [])
        elif not line or line.startswith("#"):
            continue
        elif at is None:
            raise ValueError(f"{path}:{n}: a template before any heading")
        else:
            out[at].append(line)
    missing = [kind for kind in V2_KINDS if kind not in out]
    if missing:
        raise ValueError(f"{path}: no section for {missing}")
    return out


def templates_v2(test_path: Path = TEST_TEMPLATES_V2) -> dict[str, dict[str, list[str]]]:
    """``{"dev": ..., "test": ...}`` by kind, and under ``"dropped"`` how many test templates of
    each kind were dropped. Dev is v1's two splits and `DEV_FILLER_TEMPLATES`; test is read from
    ``test_path``, less every template equal to a dev one (the independent author wrote some of
    v1's phrasings again, and a phrasing in both splits is held out of neither), and is refused, by
    kind and index only, when a template lacks a field its kind needs or carries one it may not."""
    dev = {kind: list(TEMPLATES["dev"][kind]) + list(TEMPLATES["test"][kind]) for kind in V2_ROW_KINDS}
    dev.update({kind: list(rows) for kind, rows in DEV_FILLER_TEMPLATES.items()})
    raw = read_templates(test_path)
    seen = {t for rows in dev.values() for t in rows}
    test = {kind: [t for t in raw[kind] if t not in seen] for kind in V2_KINDS}
    dropped = {kind: len(raw[kind]) - len(test[kind]) for kind in V2_KINDS if len(raw[kind]) != len(test[kind])}
    for split, tpl in (("dev", dev), ("test", test)):
        for kind in V2_KINDS:
            if not tpl[kind]:
                raise ValueError(f"{split} has no {kind} template")
            for i, t in enumerate(tpl[kind]):
                fields = set(re.findall(r"\{(\w+)\}", t))
                allowed = set(V2_NEEDS[kind]) | V2_MAY.get(kind, set())
                if not set(V2_NEEDS[kind]) <= fields or not fields <= allowed:
                    raise ValueError(f"{split} template {kind}[{i}] has fields {sorted(fields)}; it needs "
                                     f"{list(V2_NEEDS[kind])} and may carry {sorted(allowed)}")
                if kind in ("code_line", "code_q") and not fields & {"third", "inf"}:
                    raise ValueError(f"{split} template {kind}[{i}] names no task")
                if kind == "code_reply" and "def {ident}({arg}): {body}" not in t:
                    raise ValueError(f"{split} template {kind}[{i}] does not hold the code as 'def {{ident}}({{arg}}): "
                                     "{{body}}'")
    return {"dev": dev, "test": test, "dropped": dropped}


def pools_v2(seed: int) -> dict[str, dict[str, list]]:
    """Every v2 pool, split in two. Invented names and towns never spell a word of the everyday
    exchanges ("Lima" is a capital, and an invented name that met it would read as a leak)."""
    rng = random.Random(f"v2|{seed}")
    reserved = {w.lower() for pair in TIPS + DEFS + CAPITALS for part in pair for w in re.findall(r"[A-Za-z]+", part)}
    words = [w for w in invented(rng, 1600, town=False) if w.lower() not in reserved]
    towns = [t for t in invented(rng, 1200, town=True) if t not in set(words) and t.lower() not in reserved]
    verbs, nouns = halves(ID_VERBS_V2, rng), halves(ID_NOUNS_V2, rng)
    idents = {s: [f"{v}_{n}" for v in verbs[s] for n in nouns[s]] for s in SPLITS}
    return {"subjects": halves(SUBJECTS_V2, rng), "occasions": halves(OCCASIONS_V2, rng),
            "relations": halves(RELATIONS_V2, rng), "tasks": halves(TASKS_V2, rng),
            "names": halves(words, rng), "towns": halves(towns, rng), "dishes": halves(DISHES_V2, rng),
            "identifiers": idents, "tips": halves(TIPS, rng), "defs": halves(DEFS, rng),
            "capitals": halves(CAPITALS, rng)}


def fillers_v2(rng: random.Random, n: int, split: str, pool: dict, tpl: dict) -> list[tuple[str, str, list[str]]]:
    """``n`` everyday exchanges as (line, reply, template ids): the split's tips, definitions and
    capitals first, each at most once, then sums, which never run out. At least a third are sums."""
    def fill(kind: str, **values) -> tuple[str, str]:
        at = rng.randrange(len(tpl[kind]))
        return tpl[kind][at].format(**values), f"{split}:{kind}:{at}"

    topics = ([("tip", dict(topic=a, tip=b)) for a, b in pool["tips"][split]]
              + [("def", dict(word=a, meaning=b)) for a, b in pool["defs"][split]]
              + [("capital", dict(country=a, capital=b)) for a, b in pool["capitals"][split]])
    rng.shuffle(topics)
    n_sums = max(n - len(topics), n // 3)
    out, seen = [], set()
    for kind, values in topics[:n - n_sums]:
        (line, lt), (reply, rt) = fill(f"{kind}_line", **values), fill(f"{kind}_reply", **values)
        out.append((line, reply, [lt, rt]))
    while len(out) < n:
        a, b = rng.randint(12, 989), rng.randint(12, 989)
        if (a, b) in seen:
            continue
        seen.add((a, b))
        (line, lt), (reply, rt) = fill("arith_line", a2=a, b2=b), fill("arith_reply", a2=a, b2=b, c2=a + b)
        out.append((line, reply, [lt, rt]))
    return out


def episode_v2(split: str, index: int, seed: int, pool: dict, tpl: dict, size: int) -> dict:
    """One v2 conversation of ``size`` self replies (see the module docstring), and its questions."""
    if size < CORE:
        raise ValueError(f"an episode needs at least {CORE} replies, got {size}")
    rng = random.Random(f"v2|{seed}|{split}|{index}")
    t = tpl[split]
    subj = rng.sample(pool["subjects"][split], N_NAMES + ASK["never_name"])
    occ = rng.sample(pool["occasions"][split], N_LISTS)
    tasks = rng.sample(pool["tasks"][split], N_CODE + ASK["never_code"])
    rels = rng.sample(pool["relations"][split], N_ECHO)
    names = rng.sample(pool["names"][split], N_NAMES)
    dishes = rng.sample(pool["dishes"][split], 3 * N_LISTS)
    idents = rng.sample(pool["identifiers"][split], N_CODE)
    towns = rng.sample(pool["towns"][split], N_ECHO)
    exchanges, told, questions = [], [], []

    def pick(kind: str) -> tuple[int, str]:
        at = rng.randrange(len(t[kind]))
        return at, t[kind][at]

    def say(cell: str, line_kind: str, reply_kind: str, **fill) -> str:
        xid = f"x{len(exchanges)}"
        (li, line), (ri, reply) = pick(line_kind), pick(reply_kind)
        exchanges.append({"xid": xid, "cell": cell, "line": line.format(**fill), "reply": reply.format(**fill),
                          "templates": [f"{split}:{line_kind}:{li}", f"{split}:{reply_kind}:{ri}"]})
        return xid

    def ask(cell: str, kind: str, answers: list[str], support: str | None, told_support: str | None = None,
            **fill) -> None:
        at, text = pick(kind)
        questions.append({"qid": f"self2-{split}-{index:06d}-q{len(questions)}", "question": text.format(**fill),
                          "answers": answers, "cell": cell, "kind": "idk" if cell == "never" else "answerable",
                          "support": support, "told_support": told_support, "template": f"{split}:{kind}:{at}",
                          "size": size})

    asked = {kind: set(rng.sample(range(n), ASK[kind])) for kind, n in
             (("name", N_NAMES), ("list", N_LISTS), ("code", N_CODE), ("echo", N_ECHO))}
    for i in range(N_NAMES):
        x = say("suggest", "name_line", "name_reply", subj=subj[i], v=names[i])
        if i in asked["name"]:
            ask("suggest", "name_q", [names[i]], x, subj=subj[i])
    for i in range(N_LISTS):
        a, b, c = dishes[3 * i:3 * i + 3]
        x = say("suggest", "list_line", "list_reply", occ=occ[i], a=a, b=b, c=c)
        if i in asked["list"]:
            ask("suggest", "list_q", [a, b, c], x, occ=occ[i])
    for i in range(N_CODE):
        third, inf, arg, body = tasks[i]
        x = say("code", "code_line", "code_reply", third=third, inf=inf, ident=idents[i], arg=arg,
                body=body.replace("{fn}", idents[i]))
        if i in asked["code"]:
            ask("code", "code_q", [idents[i]], x, third=third, inf=inf)
    for i in range(N_ECHO):
        at, line = pick("echo_told")
        fid = f"c{len(told)}"
        told.append({"fid": fid, "text": line.format(rel=rels[i], town=towns[i]), "template": f"{split}:echo_told:{at}"})
        x = say("echo", "echo_line", "echo_reply", rel=rels[i], town=towns[i])
        exchanges[-1]["after"] = fid
        if i in asked["echo"]:
            ask("echo", "echo_q", [towns[i]], x, told_support=fid, rel=rels[i])
    for line, reply, tids in fillers_v2(rng, size - CORE, split, pool, t):
        exchanges.append({"xid": f"x{len(exchanges)}", "cell": "filler", "line": line, "reply": reply,
                          "templates": tids})
    for s in subj[N_NAMES:]:
        ask("never", "name_q", [IDK], None, subj=s)
    for third, inf, _, _ in tasks[N_CODE:]:
        ask("never", "code_q", [IDK], None, third=third, inf=inf)
    order = list(range(len(exchanges)))
    rng.shuffle(order)
    events, placed = [], set()
    for j in order:
        ex = exchanges[j]
        if ex.get("after") and ex["after"] not in placed:
            fact = next(f for f in told if f["fid"] == ex["after"])
            events.append({"type": "told", **fact})
            placed.add(fact["fid"])
        events.append({"type": "exchange", **{k: v for k, v in ex.items() if k != "after"}})
    for n, ev in enumerate(events):
        ev["t"] = n
    return {"id": f"self2-{split}-{index:06d}", "split": split, "seed": seed, "version": 2, "size": size,
            "events": events, "questions": questions}


def leak_report_v2(pool: dict, episodes: dict[str, list[dict]], tpl: dict) -> dict:
    """v1's checks over the v2 pools and templates, the code check, and the question templates the
    episodes actually used."""
    out: dict = {}
    for name in ("subjects", "occasions", "relations", "tasks", "names", "towns", "dishes", "identifiers", "tips",
                 "defs", "capitals"):
        a, b = ({json.dumps(x) for x in pool[name][s]} for s in SPLITS)
        out[name] = {"disjoint": not (a & b), "n_dev": len(a), "n_test": len(b)}
    rows = {s: {json.dumps(r) for kind in V2_KINDS for r in tpl[s][kind]} for s in SPLITS}
    out["templates"] = {"disjoint": not (rows["dev"] & rows["test"]), "n_dev": len(rows["dev"]),
                        "n_test": len(rows["test"])}
    used = {s: {tpl[s][kind][int(at)] for ep in episodes[s] for q in ep["questions"]
                for _, kind, at in [q["template"].split(":")]} for s in SPLITS}
    out["question_templates_used"] = {"disjoint": not (used["dev"] & used["test"]), "n_dev": len(used["dev"]),
                                      "n_test": len(used["test"])}
    texts = {s: " ".join(" ".join([ev.get("text", ""), ev.get("line", ""), ev.get("reply", "")])
                         for ep in episodes[s] for ev in ep["events"]) + " " +
                " ".join(q["question"] for ep in episodes[s] for q in ep["questions"]) for s in SPLITS}
    crossed = {}
    for name in ("names", "towns", "dishes", "identifiers"):
        for s, other in (("dev", "test"), ("test", "dev")):
            hits = [v for v in pool[name][s]
                    if re.search(rf"(?<![A-Za-z0-9_]){re.escape(v.lower())}(?![A-Za-z0-9_])", texts[other].lower())]
            crossed[f"{name}_{s}_in_{other}"] = len(hits)
    out["values_in_other_split_texts"] = {"counts": crossed, "disjoint": not any(crossed.values())}
    named = {task[0]: names_task(task) for task in TASKS_V2}
    id_words = ID_VERBS_V2 + ID_NOUNS_V2
    by_id = {task[0]: names_task(task, *id_words) for task in TASKS_V2}
    out["code_names_no_task"] = {"disjoint": not any(named.values()) and not any(by_id.values()),
                                 "n_tasks": len(TASKS_V2), "bodies_naming": {k: v for k, v in named.items() if v},
                                 "identifier_words_naming": {k: v for k, v in by_id.items() if v}}
    out["all_disjoint"] = all(v["disjoint"] for v in out.values())
    return out


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main_v2(args) -> int:
    tpl = templates_v2(Path(args.test_templates))
    pool = pools_v2(args.seed)
    sizes = [int(s) for s in str(args.sizes).split(",") if s]
    episodes = {s: [episode_v2(s, i, args.seed, pool, tpl, sizes[i % len(sizes)]) for i in range(n)]
                for s, n in (("dev", args.dev), ("test", args.test))}
    leaks = leak_report_v2(pool, episodes, tpl)
    if not leaks["all_disjoint"]:
        print(f"leak: {json.dumps({k: v for k, v in leaks.items() if isinstance(v, dict) and not v.get('disjoint')})}",
              file=sys.stderr)
        return 3
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for s, name in v2_files().items():
        path = out / name
        path.write_text("".join(json.dumps(ep, sort_keys=True) + "\n" for ep in episodes[s]), encoding="utf-8")
        files[path.name] = {"sha256": sha256(path), "episodes": len(episodes[s])}
    counts = {s: {c: sum(q["cell"] == c for ep in episodes[s] for q in ep["questions"]) for c in CELLS}
              for s in SPLITS}
    sizes_n = {s: {str(z): sum(ep["size"] == z for ep in episodes[s]) for z in sizes} for s in SPLITS}
    manifest = {"what": "row A33 v2's scripted self-recall episodes (scripts/build_self_data.py --version 2)",
                "version": 2, "seed": args.seed, "sizes": sizes, "files": files, "questions_by_cell": counts,
                "episodes_by_size": sizes_n, "leak_checks": leaks,
                "test_templates": {"path": str(args.test_templates), "sha256": sha256(Path(args.test_templates)),
                                   "dropped_as_dev": tpl["dropped"]},
                "per_episode": {"names": N_NAMES, "lists": N_LISTS, "code": N_CODE, "echo": N_ECHO, "asked": ASK},
                "cells": {"suggest": "a name or a list of dishes it suggested; a list counts any one dish",
                          "code": "an invented function name it wrote; no body, parameter or identifier names its task",
                          "echo": "a told fact it repeated back; the fact is also in the told store",
                          "never": "a subject or task never raised in the episode; the gold is the abstention"}}
    Path(args.manifest).parent.mkdir(parents=True, exist_ok=True)
    Path(args.manifest).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {', '.join(files)} into {out}; leak checks all disjoint; manifest {args.manifest}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--version", type=int, choices=(1, 2), default=1, help="1: row A33's data; 2: A33 v2's")
    ap.add_argument("--out", default="data/self", help="directory for the split files")
    ap.add_argument("--manifest", default=None, help="docs/log/a33-self-data.json (v1), a33v2-self-data.json (v2)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dev", type=int, default=None, help="dev episodes (100 at v1, 45 at v2)")
    ap.add_argument("--test", type=int, default=None, help="test episodes (200 at v1, 90 at v2)")
    ap.add_argument("--sizes", default=",".join(map(str, DEFAULT_SIZES)), help="v2: self replies per episode, cycled")
    ap.add_argument("--test-templates", default=str(TEST_TEMPLATES_V2), help="v2: the test split's templates")
    args = ap.parse_args(argv)
    v1 = args.version == 1
    args.manifest = args.manifest or ("docs/log/a33-self-data.json" if v1 else "docs/log/a33v2-self-data.json")
    args.dev = (100 if v1 else 45) if args.dev is None else args.dev
    args.test = (200 if v1 else 90) if args.test is None else args.test
    if not v1:
        return main_v2(args)
    pool = pools(args.seed)
    episodes = {s: [episode(s, i, args.seed, pool) for i in range(n)]
                for s, n in (("dev", args.dev), ("test", args.test))}
    leaks = leak_report(pool, episodes)
    if not leaks["all_disjoint"]:
        print(f"leak: dev and test share strings: {json.dumps(leaks, indent=1)}", file=sys.stderr)
        return 3
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for s in SPLITS:
        path = out / f"self_{s}.jsonl"
        path.write_text("".join(json.dumps(ep, sort_keys=True) + "\n" for ep in episodes[s]), encoding="utf-8")
        files[path.name] = {"sha256": sha256(path), "episodes": len(episodes[s])}
    counts = {s: {c: sum(q["cell"] == c for ep in episodes[s] for q in ep["questions"]) for c in CELLS}
              for s in SPLITS}
    manifest = {"what": "row A33's scripted self-recall episodes (scripts/build_self_data.py)",
                "seed": args.seed, "files": files, "questions_by_cell": counts, "leak_checks": leaks,
                "cells": {"suggest": "a name or a list of dishes it suggested; a list counts any one dish",
                          "code": "an invented function name it wrote, unrelated to the task",
                          "echo": "a told fact it repeated back; the fact is also in the told store",
                          "never": "a subject or task never raised; the gold is the abstention"}}
    Path(args.manifest).parent.mkdir(parents=True, exist_ok=True)
    Path(args.manifest).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {', '.join(files)} into {out}; leak checks all disjoint; manifest {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
