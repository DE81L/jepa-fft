"""Row A14, M3: the post-read binding check (``Mind(bind_check=True)``, off by default).

The reader binds by attribute and not by person: asked "what pet does my dog's owner..." or
"what language is my colleague fluent in?", it will read a value off the recalled entry that
carries *that attribute*, whoever the entry is about (`docs/log/a14-cross-attribution.md`: on the
shipped arm 0.091 of all questions, 0.204 of never-told ones, are answered with a value told about
someone else). This module is the check pre-registered for it in `docs/plan/endgame.md`, row A14:
**keep the answer only if an entry carrying the span, or that entry's bridge, names the
question's subject**; otherwise the answer becomes the system's refusal. It reads nothing but
strings -- the question, the answer and the reader's reconstructions of the entries the question
recalled, which the snap corrector already has in hand -- so it is numpy-free and model-free.

The terms, made concrete (and minimal):

* **The subject** of a question is who it is about, in three forms, any of which may name it:
  a *relation* ("my younger sister", "your uncle", "Gunnar's uncle" -- a closed-class noun after a
  possessive determiner, `RELATION_PHRASES`, with its owner: the user for my/your, the named
  person for "Gunnar's", anyone for his/her/their), a *name* (a capitalised token that is not a
  function word, "Citlali", "Doudiatum"; a name that only owns a relation, the "Gunnar" of
  "Gunnar's uncle", is the owner and not the subject, and never a bridge to it either), and *the
  user* (a first-person word, singular or plural, the question uses outside a relation: "what
  pet do **I** have?"; a bare pet noun in such a question is the user's pet, so "what kind of dog
  do I have?" is answered by "my dog is a pharaoh hound"). The pre-registration says
  "relation noun" for the chat case and the brief says "person name" for the suite; both are the
  question's subject here, and an entry names the subject if it names **any** of the three
  (a union, so a stray capitalised word in a question can only make the check more lenient).
* **An entry carrying the span** is a reconstruction that contains the answer at a whole-token
  boundary after normalisation -- `jepa.mind.data.contains`, the suite's own scorer, with the
  entry in the prediction's place.
* **That entry's bridge** (two-hop): the carrying entry names a bridge entity -- a capitalised
  token of it that is neither a function word nor part of the span ("Bonzo" in "Bonzo is a
  Gordon setter.") -- and **another recalled entry names both the subject and that entity**
  ("My dog is called Bonzo."). One link, not a chain of links: the told world's two-hop questions
  are exactly one bridge deep.

Three cases the rule as first written did not decide, decided and recorded in the audit:

* **The span is in no entry** (``"unplaced"``): the answer is **kept**. The check judges *whose*
  value an answer is, and an answer the reconstructions do not hold at all cannot be attributed
  to anyone -- it is invention, a different failure counted apart by
  `scripts/rescore_records.py --cross`, and rejecting it would charge A1 for every value the
  reconstruction spelled differently from the reader.
* **The question names no subject** (``"no_subject"``): the answer is kept, for the same reason.

* **The carrying entry names nobody** (``"unattributable"``, decided 2026-09-28 in
  `docs/plan/endgame.md` row A14, "M3's bar amended"): no relation, no first-person word and no
  capitalised name outside the span, so the person is at most a pronoun ("Seacliff Hotels took
  her on as a fishmonger.", asked for the firm). The rule judges whether an entry names the
  *wrong* person and a pronoun names none, so the answer is kept. Only when no carrier names the
  subject directly or through a bridge. The limit of "no capitalised name": asked for the *job*,
  the same line still names "Seacliff Hotels", which this rule cannot tell from a person, and is
  refused.
"""

from __future__ import annotations

import re
from typing import Sequence

from . import told_bank as _bank

# Reasons, as the audit spells them. The first three keep the answer; REJECTED refuses it.
KEPT_DIRECT = "direct"
KEPT_BRIDGE = "bridge"
KEPT_UNPLACED = "unplaced"
KEPT_NO_SUBJECT = "no_subject"
KEPT_UNATTRIBUTABLE = "unattributable"
REJECTED = "rejected"
REASONS = (KEPT_DIRECT, KEPT_BRIDGE, KEPT_UNPLACED, KEPT_NO_SUBJECT, KEPT_UNATTRIBUTABLE, REJECTED)

# Who a relation belongs to when the determiner says "the speaker": the user asks with "my" and
# the assistant says "your", and both mean the one person the memory is about.
USER = "@user"
_USER_DETERMINERS = frozenset({"my", "your", "our"})
# Determiners that own a relation without saying whose: they match any owner.
_OPEN_DETERMINERS = frozenset({"his", "her", "their", "its"})
# Plural too: "We moved to Verona last spring." is the user's home.
FIRST_PERSON = frozenset({"i", "me", "my", "mine", "myself", "we", "us", "our", "ours", "ourselves"})
# Pet nouns: "what kind of dog do I have?" asks about the user's dog, which "my dog is a pharaoh
# hound" names (`mentions`, the bare pet noun of a first-person text).
_PETS = frozenset(p.lower() for p in list(_bank.PET_RELATIONS) + list(_bank.PET_KINDS))

# The closed class of relation nouns: the told world's own (shared by every split, like "the";
# what is held out is names, values and templates, `told_bank.RELATIONS`), its pets, and
# "landlady", which `configs/a14j-twohop-turns.txt` uses and the told bank does not.
RELATION_PHRASES: tuple[tuple[str, ...], ...] = tuple(sorted(
    {tuple(p.lower().split()) for p in
     [r for r, _ in _bank.RELATIONS] + list(_bank.PET_RELATIONS) + list(_bank.PET_KINDS) + ["landlady"]},
    key=len, reverse=True))

# Words that are capitalised only because a sentence starts with them, and are never a subject
# or a bridge. Function words, the question words, and the told bank's shared closed classes of
# lead-ins and corrections (the same list `data.ToldWorld` screens names against); no held-out
# template word is listed, so on an unseen template a stray capital can only make the check more
# lenient (a spurious name matches nothing, or matches as a bridge), never stricter.
_FUNCTION = frozenset("""
a an the and or but so if then than as at by for from in into of off on onto out over to up with
without about after before during since until apart also just only even still again
i me my mine myself you your yours we us our he him his she her hers they them their it its
this that these those there here who whom whose what which when where why how
is are was were am be been being do does did done have has had can could will would shall should
may might must let lets not no yes oh ok okay well now today one some any every all
remind tell say said says please remember know
""".split())
_STOP = _FUNCTION | frozenset(
    w for phrase in list(_bank.STATEMENT_LEADINS) + list(_bank.QUESTION_LEADINS) + list(_bank.CORRECTIONS)
    for w in re.findall(r"[a-z][a-z\-]*", str(phrase).lower()))

_TOKEN = re.compile(r"([A-Za-z][A-Za-z\-]*)(['’]s\b)?")


def _tokens(text: str) -> list[tuple[str, bool, bool]]:
    """``(lower, capitalised, possessive)`` per word; an apostrophe-s is the possessive marker
    and not a word of its own ("Masako's" is Masako, possessive)."""
    return [(m.group(1).lower(), m.group(1)[0].isupper(), bool(m.group(2))) for m in _TOKEN.finditer(str(text))]


def _relation_at(low: list[str], i: int) -> tuple[str, ...] | None:
    """The longest relation phrase starting at token ``i``, or None."""
    for phrase in RELATION_PHRASES:
        if tuple(low[i:i + len(phrase)]) == phrase:
            return phrase
    return None


def mentions(text: str) -> dict:
    """Who ``text`` names: ``relations`` as ``(owner, phrase)`` pairs, ``names`` (lower-cased
    capitalised non-function tokens), ``owners`` (names that only own a relation), and ``user``
    (a first-person word used outside a relation)."""
    toks = _tokens(text)
    low = [t for t, _, _ in toks]
    relations: set[tuple[str | None, str]] = set()
    consumed: set[int] = set()
    owners: set[str] = set()
    for i, (word, cap, poss) in enumerate(toks):
        determiner = word in _USER_DETERMINERS or word in _OPEN_DETERMINERS
        named_owner = poss and cap and word not in _STOP
        if not (determiner or named_owner):
            continue
        phrase = _relation_at(low, i + 1)
        if phrase is None:
            continue
        owner = USER if word in _USER_DETERMINERS else (word if named_owner else None)
        relations.add((owner, " ".join(phrase)))
        consumed.add(i)
        if named_owner:
            owners.add(word)
    names = {word for word, cap, _ in toks if cap and word not in _STOP and word not in FIRST_PERSON}
    user = any(word in FIRST_PERSON and i not in consumed for i, (word, _, _) in enumerate(toks))
    # A pet noun with no determiner ("what kind of dog do I have?") is the user's pet when the
    # text is about the user.
    bare_pets = {word for i, (word, _, _) in enumerate(toks)
                 if word in _PETS and (i == 0 or low[i - 1] not in _USER_DETERMINERS | _OPEN_DETERMINERS)
                 and not (i > 0 and toks[i - 1][2])}
    if user:
        relations |= {(USER, pet) for pet in bare_pets}
    return {"relations": relations, "names": names, "owners": owners, "user": user}


def subject_of(question: str) -> dict:
    """The question's subject: its relations, its names less the ones that only own a relation,
    and whether it asks about the user. Empty everywhere is a question that names nobody."""
    got = mentions(question)
    return {"relations": set(got["relations"]), "names": got["names"] - got["owners"], "user": bool(got["user"]),
            "owners": set(got["owners"])}


def has_subject(subject: dict) -> bool:
    return bool(subject["relations"] or subject["names"] or subject["user"])


def names_subject(entry: str, subject: dict) -> bool:
    """Does this reconstruction name the question's subject -- any of its three forms?"""
    got = mentions(entry)
    if subject["user"] and got["user"]:
        return True
    words = {t for t, _, _ in _tokens(entry)}
    if subject["names"] & words:
        return True
    for owner, phrase in subject["relations"]:
        for owner2, phrase2 in got["relations"]:
            if phrase == phrase2 and (owner is None or owner2 is None or owner == owner2):
                return True
    return False


def carries(entry: str, span: str) -> bool:
    """Does the reconstruction hold the answer? The suite's containment scorer, entry in the
    prediction's place (`jepa.mind.data.contains`: whole-token, normalised)."""
    from .data import contains  # data is numpy-only; lazily, so this module imports alone

    return bool(span.strip()) and contains(entry, [span]) > 0


def bridge_entities(entry: str, span: str) -> set[str]:
    """The capitalised non-function tokens of an entry that are not part of the span: what the
    entry could be naming the subject *through*."""
    inside = {t for t, _, _ in _tokens(span)}
    return mentions(entry)["names"] - inside


def check(question: str, answer: str, entries: Sequence[str]) -> dict:
    """The rule, on one answer. Returns the audit: ``kept`` (bool), ``reason`` (one of
    `REASONS`), ``carriers`` (indices of the entries holding the span), ``via`` (the bridge
    entry's index on a two-hop keep, else None) and ``subject`` (as lists, for a record)."""
    entries = [str(e) for e in entries]
    subject = subject_of(question)
    audit = {"subject": {"relations": sorted([o or "", p] for o, p in subject["relations"]),
                         "names": sorted(subject["names"]), "user": subject["user"]},
             "carriers": [], "via": None}
    if not has_subject(subject):
        return {"kept": True, "reason": KEPT_NO_SUBJECT, **audit}
    carrying = [i for i, e in enumerate(entries) if carries(e, answer)]
    audit["carriers"] = carrying
    if not carrying:
        return {"kept": True, "reason": KEPT_UNPLACED, **audit}
    if any(names_subject(entries[i], subject) for i in carrying):
        return {"kept": True, "reason": KEPT_DIRECT, **audit}
    for i in carrying:
        # The owner of the subject is not a bridge to it: "Gunnar has a rabbit" is linked to
        # "Gunnar's uncle is called Bram" through Gunnar, who is not the uncle.
        through = bridge_entities(entries[i], answer) - subject.get("owners", set())
        if not through:
            continue
        for j, other in enumerate(entries):
            if j != i and names_subject(other, subject) and through & {t for t, _, _ in _tokens(other)}:
                return {"kept": True, "reason": KEPT_BRIDGE, **audit, "via": j}
    if any(names_nobody(entries[i], answer) for i in carrying):
        return {"kept": True, "reason": KEPT_UNATTRIBUTABLE, **audit}
    return {"kept": False, "reason": REJECTED, **audit}


def names_nobody(entry: str, span: str) -> bool:
    """An entry that names no one: no relation, no first-person word, and no capitalised name
    outside the span -- the person is at most a pronoun ("Fevro Insurance took her on", asked for
    the firm). It cannot be naming the wrong person, so an answer it carries is kept."""
    got = mentions(entry)
    return not got["relations"] and not got["user"] and not bridge_entities(entry, span)


__all__ = ["FIRST_PERSON", "KEPT_BRIDGE", "KEPT_DIRECT", "KEPT_NO_SUBJECT", "KEPT_UNATTRIBUTABLE", "KEPT_UNPLACED",
           "REASONS", "REJECTED", "RELATION_PHRASES", "USER", "bridge_entities", "carries", "check", "has_subject",
           "mentions", "names_nobody", "names_subject", "subject_of"]
