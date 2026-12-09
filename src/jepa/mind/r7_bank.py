"""Row A14 R7a's train-only phrasing bank: one-sentence updates, event-phrased, cue inside.

Pre-registered in `docs/plan/endgame.md` row A14 ("R7, pre-registered 2026-09-30", R7a). R6
slightly hurt one-sentence updates, and the stale misses cluster on event-phrased changes
("handed in my notice and am X now") that lack the question's words. This bank gives the reader
more of that shape in **training only** (`data.ToldWorld(bank_update_frac=...)`, refused off the
train split).

**The style rule it is written from** (not a paraphrase of any dev or test template): one
sentence; an *event* verb that implies the attribute without naming its noun ("signed a lease
in {v}" for a city, "headhunted" for an employer, "rebooted the hub" for a wifi password); and a
change cue (`data.change_cues`) inside the sentence ("recently", "lately", "instead", "now",
"actually", "since then", "again", "wrong", "correcting"). The attribute's noun is avoided where
the value alone reads naturally; a few attributes keep a noun the value cannot stand without
("the {v} floor"). Syntax is `told_bank`'s (`data.render`); no digit and no first name.

**Why the asserts, not trust** (`check_bank`): the bank was written after the R6 diagnosis read
dev and test templates, so its disjointness is **by assert**: no template equal to any existing
template, wrapper or correction; no content-word 3-gram (placeholders counted as tokens, case
folded, stopwords dropped) shared with any dev or test template or wrapper; every template renders
as one sentence carrying a cue, for the speaker and for a third person. `scripts/r7_train_data.py`
exits 5 on any of them.

Numpy-free and torch-free; `data` is imported lazily so `data` can import this module lazily.
"""
from __future__ import annotations

import re

# The bank itself: attribute -> templates. Template ids are ``r7bank.<attr>.b<index>``.
BANK: dict[str, list[str]] = {
    "city": [
        "{S} signed a lease in {v} recently and [have|has] unpacked.",
        "Since the spring {s} [have|has] been renting in {v} instead.",
        "The removal van dropped everything off in {v}, so that's where {s} [sleep|sleeps] at night now.",
        "{S} sold up and [have|has] lately resettled in {v}.",
    ],
    "hometown": [
        "Actually, {s} spent the first years of {my} life in {v}.",
        "My mistake: {s} [was|was] brought up in {v}.",
        "Scratch the earlier town, {s} went to primary school in {v}.",
    ],
    "country_visited": [
        "{S} flew home from {v} recently.",
        "{S} [have|has] toured {v} since then.",
        "{S} [am|is] fresh off a flight from {v} again.",
    ],
    "nationality": [
        "{S} took the oath recently and [am|is] {v} on paper.",
        "I had it wrong, {s} [was|was] born {v}.",
        "{S} naturalised last year and [hold|holds] {v} papers these days.",
    ],
    "job": [
        "{S} retrained over the winter and [am|is] a qualified {v} these days.",
        "{S} resigned and [have|has] started as {a} {v} instead.",
        "After the redundancy, {s} recently qualified as {a} {v}.",
        "{S} [have|has] gone freelance as {a} {v} lately.",
    ],
    "employer": [
        "{S} signed with {v} recently and [start|starts] on Monday.",
        "{S} resigned last month and [have|has] gone to {v} instead.",
        "{V} headhunted {oo} recently.",
        "{S} got onboarded at {v}, so that's where the badge says now.",
    ],
    "school": [
        "Actually, {s} enrolled at {v}, not the other one.",
        "I had the wrong one: the certificate on {p} wall is from {v}.",
        "{S} transferred and finished at {v} instead.",
    ],
    "major": [
        "{S} switched courses and ended up reading {v}.",
        "Actually, {s} wrote {my} dissertation on {v}.",
        "{S} dropped the first course and read {v} instead.",
    ],
    "language": [
        "{S} took evening classes and [chat|chats] away in {v} now.",
        "Actually, {s} [have|has] learnt {v} since then.",
        "{S} [have|has] recently become conversational in {v}.",
    ],
    "fav_food": [
        "{S} [have|has] been cooking {v} nonstop lately.",
        "{S} tasted {v} on holiday and [crave|craves] nothing else now.",
        "Actually, {s} [devour|devours] {v} whenever it's on offer.",
    ],
    "fav_colour": [
        "{S} repainted everything {v} recently.",
        "{S} [have|has] been dressing head to toe in {v} lately.",
        "Actually, {s} [reach|reaches] for {v} every time these days.",
    ],
    "fav_band": [
        "{S} [have|has] had {v} on repeat lately.",
        "{S} saw {v} live recently and [rave|raves] about nobody else.",
        "Actually, {s} [stream|streams] {v} all day, every day.",
    ],
    "fav_film": [
        "{S} rewatched {v} again last night and [call|calls] it the best.",
        "{S} saw {v} at the cinema recently and [have|has] talked of nothing else.",
        "Actually, {s} [quote|quotes] {v} constantly these days.",
    ],
    "fav_book": [
        "{S} reread {v} recently and [press|presses] it on everyone.",
        "Actually, {s} [keep|keeps] {v} on the bedside table now.",
        "{S} [have|has] been devouring {v} lately, cover to cover.",
    ],
    "fav_sport": [
        "{S} [have|has] been glued to {v} lately.",
        "{S} took up watching {v} recently and never [miss|misses] it.",
        "Actually, {s} [follow|follows] {v} religiously now.",
    ],
    "team": [
        "{S} bought {a} {v} scarf recently and [cheer|cheers] for nobody else.",
        "{S} [have|has] switched allegiance to {v} lately.",
        "{S} renewed {a} {v} season pass recently.",
    ],
    "fav_drink": [
        "{S} [have|has] been sipping {v} at every meal lately.",
        "Actually, {s} [stock|stocks] the fridge with {v} now.",
        "{S} discovered {v} recently and [order|orders] nothing else.",
    ],
    "coffee_order": [
        "{S} [ask|asks] the barista for {a} {v} instead.",
        "Actually, {s} [grab|grabs] {a} {v} on the way in now.",
        "{S} recently started ordering {a} {v}.",
    ],
    "cuisine": [
        "{S} [have|has] been booking {v} restaurants lately.",
        "Actually, {s} [cook|cooks] {v} most nights now.",
        "{S} took {a} {v} cookery class recently and [am|is] hooked.",
    ],
    "hobby": [
        "{S} signed up for {v} recently and [give|gives] every weekend to it.",
        "Actually, {s} [have|has] got into {v} since then.",
        "{S} bought all the gear for {v} lately.",
    ],
    "instrument": [
        "{S} started lessons on the {v} recently.",
        "Actually, {s} [have|has] swapped over to the {v}.",
        "{S} bought a second-hand {v} lately and [play|plays] it daily.",
    ],
    "pet_name": [
        "{S} renamed {my} {x} {v} recently.",
        "Actually, everyone calls {p} {x} {v} now.",
        "{S} [have|has] started calling {my} {x} {v} instead.",
    ],
    "pet_species": [
        "{S} brought home {a} {v} from the shelter recently.",
        "Actually, {s} [have|has] started caring for {a} {v} instead.",
        "{S} [have|has] lately been fostering {a} {v}.",
    ],
    "car": [
        "{S} [have|has] recently traded the hatchback for {a} {v}.",
        "Actually, {s} [have|has] been commuting in {a} {v}.",
        "{S} collected the keys to {a} {v} lately.",
    ],
    "allergy": [
        "{S} tested positive for {v} recently.",
        "Actually, {s} [break|breaks] out in hives around {v}.",
        "{S} [have|has] started reacting to {v} lately.",
    ],
    "birthday": [
        "Actually, {s} [blow|blows] out the candles on {v}.",
        "I had the date wrong, the cake for {o} comes out on {v}.",
        "{P} cake and candles are actually on {v}.",
    ],
    "age": [
        "{S} celebrated turning {v} recently.",
        "Another candle on the cake: {s} [have|has] reached {v}.",
        "{S} [have|has] hit {v} since then.",
    ],
    "shoe_size": [
        "{S} got measured recently and [fit|fits] size {v}.",
        "Actually, {s} [buy|buys] trainers in {v} now.",
        "{P} feet have grown lately and {s} [take|takes] {v}.",
    ],
    "floor": [
        "{S} carried the boxes up to the {v} landing recently.",
        "Actually, the lift takes {o} up to the {v} level now.",
        "{S} swapped flats in the building and [am|is] on the {v} storey instead.",
    ],
    "phone": [
        "{S} [have|has] been texting from {a} {v} lately.",
        "Actually, {s} unboxed {a} {v} recently.",
        "{S} smashed the old handset and [am|is] on {a} {v} instead.",
    ],
    "name": [
        "Actually, everybody knows {s} as {v}.",
        "I had it wrong: {p} passport says {v}.",
        "Correction, {s} was christened {v}.",
    ],
    "wedding_year": [
        "Actually, {s} exchanged vows in {v}.",
        "I had it wrong: {p} ceremony was in {v}.",
        "Correcting myself, {s} married in {v}.",
    ],
    "grad_year": [
        "Actually, {s} collected {my} diploma in {v}.",
        "I had it wrong: {s} threw the mortarboard in {v}.",
        "Correcting myself, {s} left campus for good in {v}.",
    ],
    "gym_day": [
        "{S} [lift|lifts] weights on {v} now.",
        "Actually, {s} [have|has] rebooked {my} sessions for {v}.",
        "{S} [sweat|sweats] it out on {v} lately.",
    ],
    "wifi_password": [
        "{S} rebooted the hub recently and the network key is {v}.",
        "Actually, visitors log on with {v} at {p} house now.",
        "{S} typed {v} into the settings lately to lock the network.",
    ],
    "door_code": [
        "{S} reprogrammed the keypad recently to {v}.",
        "Actually, {v} unlocks the entrance at {p} place now.",
        "{S} [have|has] set the lock to {v} again.",
    ],
    "parking_spot": [
        "{S} got reassigned to {v} in the garage recently.",
        "Actually, {s} [leave|leaves] the car in {v} now.",
        "The attendant moved {o} to {v} lately.",
    ],
    "breed": [
        "Actually, a DNA test showed {s} to be mostly {v}.",
        "I had it wrong: {p} pedigree papers say {v}.",
        "The breeder corrected me, {s} comes from {v} lines.",
    ],
    "fav_toy": [
        "{S} has been carrying {a} {v} everywhere lately.",
        "Actually, {s} ignores everything except {my} {v} now.",
        "{S} chewed through the old one and plays with {a} {v} instead.",
    ],
    "fav_treat": [
        "{S} has been begging for {v} lately.",
        "Actually, {s} sits nicely only for {v} now.",
        "{S} turned up {my} nose at the old snack and wants {v} instead.",
    ],
}

TID_RE = re.compile(r"r7bank\.([a-z_]+)\.b(\d+)")
# Function words a content 3-gram skips (the generator's own list plus the contractions and
# auxiliaries it does not carry): what is left are the words a template is recognisable by.
_EXTRA_STOP = frozenset("am i'm i've it's that's i'd so".split())
_ALT = re.compile(r"\[([^\[\]|]*)\|([^\[\]|]*)\]")
_SLOT = re.compile(r"\{(\w+)\}")


class BankLeak(ValueError):
    """The bank shares a template or a content 3-gram with evaluation wording, or breaks its rule."""


def tid(attr: str, index: int) -> str:
    return f"r7bank.{attr}.b{index}"


def is_bank_tid(t: str) -> bool:
    return TID_RE.fullmatch(str(t)) is not None


def branches(template: str) -> list[str]:
    """Both sides of every ``[first|third]`` alternation (first-person text, third-person text)."""
    return [_ALT.sub(lambda m: m.group(i + 1), template) for i in (0, 1)]


def tokens(text: str) -> list[str]:
    """Content tokens of one branch: slots as ``slot_<name>`` (case folded, so {S} is {s}),
    words lower-cased, stopwords dropped."""
    from .data import _STOPWORDS  # noqa: PLC0415

    text = _SLOT.sub(lambda m: f" slot_{m.group(1).lower()} ", text)
    words = re.findall(r"[a-z0-9_]+(?:'[a-z]+)?", text.lower())
    return [w for w in words if w not in _STOPWORDS and w not in _EXTRA_STOP]


def trigrams(template: str) -> set[tuple[str, str, str]]:
    out = set()
    for b in branches(template):
        t = tokens(b)
        out |= {tuple(t[i:i + 3]) for i in range(len(t) - 2)}
    return out


def world_templates(world, splits=("train", "dev", "test")) -> dict[str, str]:
    """``{label: template}`` for every template and wrapper of ``world`` in ``splits``: the
    attribute kinds (statements, questions, updates and their conversational twins), the
    conversational families, and the correction / lead-in wrappers."""
    from . import told_bank as tb  # noqa: PLC0415

    out: dict[str, str] = {}
    for attr, kinds in world.templates.items():
        for kind, parts in kinds.items():
            for s in splits:
                for i in parts[s]:
                    out[f"{s}:{attr}.{kind}{i}"] = world.attributes[attr][kind][i]
    for name, kinds in world.family_templates.items():
        for kind, parts in kinds.items():
            for s in splits:
                for i in parts[s]:
                    out[f"{s}:family.{name}.{kind}{i}"] = world.family_items[name][kind][i]
    for name, parts in world.wrappers.items():
        for s in splits:
            for i in parts[s]:
                out[f"{s}:{name}{i}"] = getattr(tb, name.upper())[i]
    return out


def _render_checks(attr: str, template: str, who: str) -> list[str]:
    """The rule on real renderings: one sentence, a cue, no digit outside the value, for the
    speaker and for a third person (a named relation; the dog for pet attributes)."""
    from .data import Subject, change_cues, render, split_sentences  # noqa: PLC0415

    subjects = {"pet": [Subject("pet", "dog", "Biscuit")], "relation": [Subject("relation", "sister")]}.get(
        who, [Subject("speaker"), Subject("relation", "sister", None, "f")])
    bad = []
    for subj in subjects:
        text = render(template, subj, "Zzvalue", "hamster")
        if len(split_sentences(text)) != 1:
            bad.append(f"{attr}: {text!r} is not one sentence")
        if not change_cues(text.replace("Zzvalue", "")):
            bad.append(f"{attr}: {text!r} carries no change cue")
        if re.search(r"\d", template):
            bad.append(f"{attr}: {template!r} has a digit")
    return bad


def check_bank(world, bank: dict[str, list[str]] | None = None) -> dict:
    """Every assert of the pre-registration on the bank itself; raises `BankLeak` with all problems.

    ``world`` is the told world (`scripts/r4_train_data.WORLD`); its dev and test partition is what
    the 3-gram rule reads, and its every template and wrapper (any split) what equality reads."""
    from . import told_bank as tb  # noqa: PLC0415

    bank = BANK if bank is None else bank
    existing = world_templates(world)
    every = set(existing.values())
    for a, spec in world.attributes.items():       # every template of the bank file, partitioned or not
        for k, v in spec.items():
            if isinstance(v, list) and all(isinstance(t, str) for t in v):
                every |= set(v)
    every |= set(tb.CORRECTIONS) | set(tb.STATEMENT_LEADINS) | set(tb.QUESTION_LEADINS)
    held = {k: v for k, v in existing.items() if not k.startswith("train:")}
    held_grams: dict[tuple, list[str]] = {}
    for label, t in held.items():
        for g in trigrams(t):
            held_grams.setdefault(g, []).append(label)
    problems, equal, shared = [], [], []
    per_template = []
    for attr, templates in sorted(bank.items()):
        if attr not in world.attributes:
            problems.append(f"{attr} is not an attribute")
            continue
        if len(set(templates)) != len(templates):
            problems.append(f"{attr}: a template is listed twice")
        for i, t in enumerate(templates):
            row = {"tid": tid(attr, i), "template": t}
            if t in every:
                equal.append(row["tid"])
            hits = sorted({(" ".join(g), lab) for g in trigrams(t) for lab in held_grams.get(g, [])})
            if hits:
                shared.append({"tid": row["tid"], "template": t, "shared": [list(h) for h in hits[:5]]})
            problems += _render_checks(attr, t, world.attributes[attr]["who"])
            per_template.append(row)
    if equal:
        problems.append(f"{len(equal)} bank template(s) equal an existing template or wrapper: {equal[:5]}")
    if shared:
        problems.append(f"{len(shared)} bank template(s) share a content 3-gram with a dev/test template: "
                        f"{[(s['tid'], s['shared'][0]) for s in shared[:5]]}")
    report = {"n_templates": sum(len(v) for v in bank.values()), "n_attributes": len(bank),
              "attributes_without_bank": sorted(set(world.attributes) - set(bank)),
              "equal_existing": equal, "trigram_shared": shared, "n_heldout_templates": len(held),
              "problems": problems, "ok": not problems}
    if problems:
        raise BankLeak("; ".join(problems[:6]))
    return report


def rendering_regex(template: str) -> re.Pattern:
    """A pattern that matches any rendering of ``template`` (slots as non-empty text, both
    branches, the first letter of either case: `render(mid=True)` lower-cases it after a lead-in)."""
    pats = []
    for b in branches(template):
        parts = _SLOT.split(b)
        out = []
        for j, p in enumerate(parts):
            out.append(".+?" if j % 2 else re.escape(p))
        body = "".join(out)
        if body and body[0].isalpha():
            body = f"[{body[0].upper()}{body[0].lower()}]" + body[1:]
        pats.append(body)
    return re.compile("(?:" + "|".join(pats) + ")")


def find_renderings(episodes, bank: dict[str, list[str]] | None = None) -> dict:
    """Lines and questions of ``episodes`` that some bank template renders to (searched, so a
    lead-in or wrapper around one counts too); ``{"n": count, "by_tid": {...}, "examples": [...]}``."""
    bank = BANK if bank is None else bank
    # A rendering contains, lower-cased, the longest literal run of one of its branches: a
    # substring test first, the (slow, lazily backtracking) regex only on a candidate.
    pats = [(tid(a, i), [max(_SLOT.split(b)[::2], key=len).strip().lower() for b in branches(t)], rendering_regex(t))
            for a, ts in bank.items() for i, t in enumerate(ts)]
    by, examples, n = {}, [], 0
    for ep in episodes:
        texts = [ln["text"] for ln in ep["lines"]] + [q["question"] for q in ep["questions"]]
        for text in texts:
            low = text.lower()
            for t, lits, p in pats:
                if not any(lit in low for lit in lits):
                    continue
                if p.search(text):
                    n += 1
                    by[t] = by.get(t, 0) + 1
                    if len(examples) < 5:
                        examples.append({"episode": ep["id"], "tid": t, "text": text})
                    break
    return {"n": n, "by_tid": dict(sorted(by.items())), "examples": examples}
