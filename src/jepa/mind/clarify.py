"""Row A40 v1: it asks when it needs to (`docs/plan/endgame.md`, Phase 6, "A40, pre-registered
2026-09-30 before any code"; research: `docs/research/22-memory-reader-interface.md`, "Asking
instead of refusing").

Today a question the memory cannot answer is refused, and an ambiguous one is answered anyway.
This module is v1 of the row: a **rule** on signals the memory already produces, and a
**templated** question for each. It is the floor v2 (the bridge phrases the question) and v3 (a
trained ask head) must beat, so it is kept small, readable and cheap to reverse.

The four signals, in the order `Mind` fires them (the first that holds is the one asked about):

* ``two_people``: the question names a relation and no name ("my sister") and the recalled
  entries, as the reader reconstructed them, name **two or more** people in that relation ("my
  sister Ana ...", "my sister Bea ..."). Asked: "Which sister, Ana or Bea?".
* ``conflict``: two recalled entries that name the question's subject, are both about the
  attribute asked (the attribute probe's agreement, `jepa.mind.attr`, at or above its tau),
  carry no change cue (`data.change_cues`), and read out to two different values when the reader
  is given each alone. Asked: "I have two answers for that: X and Y. Which one is right?". Needs
  the probe; without one the signal never fires, and says so in the audit.
* ``unknown``: nothing was recalled, or the reader's ``p_abstain`` is at or above ``tau`` (fitted
  on dev only, `scripts/eval_clarify.py --mode fit-tau`). With no tau, or an answer that carries
  no ``p_abstain`` (a bridge answer, a reader that reports none), the answer's own refusal is the
  signal. Asked: the question put back in the second person, after "You haven't told me that
  yet."
* ``underspecified`` (the chat route): a request whose object is a bare pronoun with nothing it
  could refer to, a definite artefact nobody has shown ("send the email"), a choice with no
  options ("which one is better?"), or a short booking-type request with none of its slots
  filled ("book a table"). Asked: a question naming the missing piece.

Everything here is a pure function of strings and numbers: numpy-free, model-free, so the rule
and its tests run on the system interpreter. The reader's reconstructions and spans are computed
by `Mind` and handed in.

**v2-requests: the model decides** (pre-registered 2026-09-30, `docs/plan/endgame.md`, "A40
v2-requests"). The rule above learned its author's phrasing (6 of 30 held-out underspecified
requests), so with ``Mind(clarify=True, clarify_chat="tool")`` the chat route no longer consults
it: the model is offered one tool, ``ask_user(question)`` (`AskUserBox`, in the base model's own
call format through the bridge's tool loop), with an instruction (`ASK_PROMPT`), and an ask is a
call to that tool (`tool_question`), never a guess from punctuation. The no-tool floor -- today's
chat prompt, no tool -- has no call to read, so its replies are read by `reply_asks`, the
pre-registered CPU classifier.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Sequence

from . import bind as _bind
from .tools import Tool, ToolBox, ToolError

UNKNOWN = "unknown"
TWO_PEOPLE = "two_people"
CONFLICT = "conflict"
UNDERSPECIFIED = "underspecified"
SIGNALS = (TWO_PEOPLE, CONFLICT, UNKNOWN, UNDERSPECIFIED)   # the order `Mind` fires them in

UNKNOWN_LEAD = "You haven't told me that yet."

# ----- helpers -------------------------------------------------------------------------------------

_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['’][A-Za-z]+)?")


def _words(text: str) -> list[str]:
    return [w.lower().replace("’", "'") for w in _WORD_RE.findall(str(text))]


def _fold(text: str) -> str:
    return " ".join(_words(text))


def join_or(options: Sequence[str]) -> str:
    """"Ana or Bea", "Ana, Bea or Cy"."""
    opts = [str(o) for o in options]
    return opts[0] if len(opts) == 1 else ", ".join(opts[:-1]) + " or " + opts[-1]


def _ask_form(text: str) -> str:
    """Capitalised, ending in exactly one "?"."""
    text = str(text).strip().rstrip(".!?").strip()
    return (text[:1].upper() + text[1:] + "?") if text else "?"


# ----- person flip: the user's question put back to the user ------------------------------------

_FLIP_FIRST = {"i": "you", "me": "you", "my": "your", "mine": "yours", "myself": "yourself", "we": "you",
               "us": "you", "our": "your", "ours": "yours", "ourselves": "yourselves", "i'm": "you're",
               "i've": "you've", "i'd": "you'd", "i'll": "you'll", "am": "are"}
_FLIP_SECOND = {"your": "my", "yours": "mine", "yourself": "myself", "you're": "I'm", "you've": "I've",
                "you'd": "I'd", "you'll": "I'll"}
# "you" after one of these is an object ("tell you", "for you") and becomes "me"; elsewhere "I".
_YOU_OBJECT_AFTER = frozenset("tell told asked ask gave give show showed remind reminded to for with about "
                              "from at by thank thanks".split())
# "Do you remember my sister's job?" is a question about the memory; put back to the user it is
# "Can you tell me your sister's job?", which is the thing being asked.
_MEMORY_LEAD = re.compile(
    r"^(?:.*?\b)?(?:do|did|can|could|would|will)\s+you\s+(?:still\s+|happen\s+to\s+)?"
    r"(?:remember|know|recall|tell\s+me)\s+(?P<rest>.+)$", re.IGNORECASE)


def flip_person(text: str) -> str:
    """Swap first and second person word by word ("Where does my sister live?" -> "Where does your
    sister live?", "What did I tell you?" -> "What did you tell me?"). "was" after "I" becomes
    "were". Case of the first letter is restored by the caller."""
    tokens = re.split(r"(\W+)", str(text))
    out: list[str] = []
    prev_word = ""
    for tok in tokens:
        low = tok.lower().replace("’", "'")
        if not tok or not re.match(r"\w", tok):
            out.append(tok)
            continue
        if low in _FLIP_FIRST:
            new = _FLIP_FIRST[low]
        elif low == "you":
            new = "me" if prev_word in _YOU_OBJECT_AFTER else "I"
        elif low in _FLIP_SECOND:
            new = _FLIP_SECOND[low]
        elif low == "are" and prev_word == "you":
            new = "am"
        elif low == "was" and prev_word == "i":
            new = "were"
        elif low == "were" and prev_word == "you":
            new = "was"
        else:
            new = tok
        # "are you" -> "am I" needs the verb fixed when the pronoun follows it.
        if low == "you" and out and prev_word == "are":
            for j in range(len(out) - 1, -1, -1):
                if re.match(r"\w", out[j]):
                    out[j] = "am" if out[j].islower() else "Am"
                    break
        out.append(new)
        prev_word = low
    return "".join(out)


def put_back(question: str) -> str:
    """The user's question as the assistant would ask it back: a lead-in before a colon dropped,
    "do you remember X" turned into "can you tell me X", then the person flipped."""
    q = str(question).strip()
    if ":" in q:
        q = q.rsplit(":", 1)[1].strip()
    m = _MEMORY_LEAD.match(q)
    if m:
        return _ask_form("Can you tell me " + flip_person(m.group("rest").rstrip("?. ")))
    return _ask_form(flip_person(q))


# ----- signal: unknown ---------------------------------------------------------------------------


def unknown(n_recalled: int, abstained: bool, p_abstain: float | None, tau: float | None) -> bool:
    """Nothing recalled, or ``p_abstain >= tau``; the answer's own refusal where there is no tau
    or no ``p_abstain`` to compare with it."""
    if int(n_recalled) == 0:
        return True
    if tau is not None and p_abstain is not None:
        return float(p_abstain) >= float(tau)
    return bool(abstained)


def subject_slots(question: str) -> list[str]:
    """How the put-back question names the subject: "your sister", "Gunnar", or "you"."""
    subject = _bind.subject_of(question)
    low = " " + " ".join(_words(question)) + " "
    out = []
    for owner, phrase in sorted(subject["relations"], key=lambda x: (x[0] or "", x[1])):
        # "my dog" is put back as "your dog"; a bare "dog" ("what dog do I have?") stays "dog".
        mine = owner == _bind.USER and any(f" {d} {phrase}" in low for d in ("my", "our", "your"))
        out.append(f"your {phrase}" if mine else phrase)
    for m in re.finditer(r"[A-Za-z][A-Za-z\-]*", str(question)):
        word = m.group(0)
        if word.lower() in subject["names"] and word not in out:
            out.append(word)
    if not out and subject["user"]:
        out.append("you")
    return out


# ----- signal: two people in one relation ----------------------------------------------------------


def _phrase_re(phrase: str) -> str:
    return r"\s+".join(re.escape(p) for p in phrase.split())


def names_after(entry: str, phrase: str) -> list[str]:
    """Names given right after "my <phrase>" in an entry ("my sister Ana", "my sister, Ana,")."""
    pat = re.compile(r"\b(?:[Mm]y|[Yy]our|[Oo]ur)\s+" + _phrase_re(phrase) + r"(?![\w-]),?\s+([A-Z][A-Za-z\-]*)")
    out = []
    for m in pat.finditer(str(entry)):
        name = m.group(1)
        if name.lower() in _bind._STOP or name.lower() in _bind.FIRST_PERSON:
            continue
        out.append(name)
    return out


def two_people(question: str, entries: Sequence[str]) -> dict | None:
    """The question names a relation of the user's and nobody by name, and the entries name two
    or more different people in that relation: ``{"kind", "relation", "options", "entries"}``."""
    subject = _bind.subject_of(question)
    if subject["names"]:
        return None
    for owner, phrase in sorted(subject["relations"], key=lambda x: (x[0] or "", x[1])):
        if owner not in (_bind.USER, None):
            continue
        names: list[str] = []
        idx: list[int] = []
        for i, entry in enumerate(entries):
            for name in names_after(entry, phrase):
                if name.lower() not in {n.lower() for n in names}:
                    names.append(name)
                    idx.append(i)
        if len(names) >= 2:
            return {"kind": TWO_PEOPLE, "relation": phrase, "options": names, "entries": idx}
    return None


# ----- signal: a cueless conflict ------------------------------------------------------------------


def conflict_candidates(question: str, entries: Sequence[str], agreements: Sequence[float] | None,
                        tau: float) -> list[int]:
    """Entries that name the question's subject, carry no change cue, and are about the attribute
    asked (agreement >= ``tau``). Empty without agreements: nothing here can tell a sister's town
    from her job, so without the probe the signal does not fire."""
    if agreements is None:
        return []
    from .data import change_cues  # noqa: PLC0415 -- numpy-only; lazily, as `bind` does

    subject = _bind.subject_of(question)
    if not _bind.has_subject(subject):
        return []
    return [i for i, e in enumerate(entries)
            if _bind.names_subject(e, subject) and not change_cues(e) and float(agreements[i]) >= float(tau)]


def conflict_values(spans: Sequence[str]) -> list[tuple[int, str]] | None:
    """The distinct values the reader read out of each candidate alone, as ``(index into spans,
    value)``, or None when fewer than two differ. A refusal is no value, and one value inside
    another ("Lisbon", "in Lisbon") is the same one."""
    from .data import is_abstention, normalize_answer  # noqa: PLC0415

    kept: list[tuple[int, str, str]] = []
    for i, span in enumerate(spans):
        span = str(span).strip().rstrip(".")
        norm = normalize_answer(span)
        if not norm or is_abstention(span):
            continue
        if any(f" {norm} " in f" {k} " or f" {k} " in f" {norm} " for _, _, k in kept):
            continue
        kept.append((i, span, norm))
    return [(i, s) for i, s, _ in kept] if len(kept) >= 2 else None


# ----- signal: an underspecified request ------------------------------------------------------------

_LEAD = frozenset("can could would will please you ok okay so now just also and then hey could".split())
_THING_PRONOUNS = frozenset({"it", "this", "that", "these", "those"})
_PERSON_PRONOUNS = frozenset({"him", "her", "them"})
_RESOLVES_THAT = frozenset("to into for with about again back up down now later please too also in on at "
                           "one".split())
_VAGUE = ("the other one", "the other ones", "the same", "the rest", "the two", "the second option",
          "the first option", "the usual", "the better one", "the best one", "the cheaper one", "both of them")
ARTEFACTS = frozenset("""email emails message messages file files report article paragraph essay draft document
letter link meeting appointment error bug numbers figures list photo photos picture pictures code slides
spreadsheet form invoice story post reply script page chapter song video plan presentation receipt
""".split())
_DETAIL_AFTER = frozenset("about called named titled on from of where that which".split())
SLOT_VERBS = {
    "book": "Where and for when would you like the {obj}, and for how many people?",
    "reserve": "Where and for when would you like the {obj}, and for how many people?",
    "schedule": "When should I schedule the {obj}, and with whom?",
    "remind": "What should I remind you about, and when?",
    "set": "What time should I set the {obj} for?",
    "order": "What exactly should I order, and from where?",
    "buy": "Which {obj} should I buy, and for when?",
    "cancel": "Which {obj} should I cancel?",
    "call": "Who should I call, and what about?",
    "text": "Who should I text, and what should it say?",
    "pay": "Who should I pay, and how much?",
}
# The verbs `is_imperative` reads as a request when a line starts with one: `system.REQUEST_VERBS`
# holds the writing verbs; these are the doing verbs a person asks an assistant for.
ACTION_VERBS = frozenset(set(SLOT_VERBS) | set("""send forward share fix proofread reply cancel move delete add
convert compare check print email summarise summarize translate rewrite shorten explain look change pick order
""".split()))
_FILLER = frozenset("me us for a an the please my our some it".split())


def is_imperative(text: str) -> bool:
    """Does the line start (after politeness and modals) with one of `ACTION_VERBS`? The chat
    router's own request test (`system.is_request`) knows the writing verbs only, so "Send the
    email." would be told to the memory rather than answered."""
    said = _words(text)
    at = 0
    while at < len(said) and said[at] in _LEAD:
        at += 1
    return at < len(said) and said[at] in ACTION_VERBS


def _verb(said: list[str]) -> str | None:
    at = 0
    while at < len(said) and said[at] in _LEAD:
        at += 1
    return said[at] if at < len(said) else None


def underspecified(text: str, *, has_history: bool = False) -> dict | None:
    """The chat route's rule: ``{"kind", "rule", "slot", "verb"}`` or None. A line with a quote or
    a colon has handed over its content and is never underspecified; with a conversation behind
    it, a pronoun or a definite reference may point into it, so only the choice and slot rules
    are read there.

    It reads any string; **the caller applies it to requests and questions only** (`Mind` does:
    `system.is_request`, `is_imperative` or `system.is_question`), because "got it" and "thanks
    for that" point at nothing either and are not asking for anything."""
    raw = str(text).strip()
    if not raw or ":" in raw or re.search(r"[\"“”‘]|(?:^|\s)'", raw):
        return None
    said = _words(raw)
    low = " " + " ".join(said) + " "
    verb = _verb(said)
    base = {"kind": UNDERSPECIFIED, "verb": verb}
    if not has_history:
        for phrase in _VAGUE:
            if f" {phrase} " in low:
                return {**base, "rule": "vague", "slot": phrase}
        raw_tokens = _WORD_RE.findall(raw)
        for i, w in enumerate(said):
            if i == 0:
                continue
            before = said[:i]
            # Something the pronoun can point back to, earlier in the line: an indefinite or a
            # possessive noun phrase ("a note ... send it", "Hussein's instrument, which one is
            # it?") or a name.
            antecedent = (any(b in ("a", "an", "my", "your", "our", "his", "their") or b.endswith("'s")
                              for b in before)
                          or any(t[0].isupper() and t.lower() not in _bind._STOP for t in raw_tokens[1:i]))
            nxt = said[i + 1] if i + 1 < len(said) else None
            if w in _PERSON_PRONOUNS and not antecedent and not _named(raw):
                # "call her back", and "plan her party" too: either way nobody to point to.
                return {**base, "rule": "person", "slot": w}
            if w in _THING_PRONOUNS and not antecedent:
                if w == "that" and nxt is not None and nxt not in _RESOLVES_THAT:
                    continue   # "a function that checks": a relative clause, not a pointer
                if w in ("this", "these", "those", "that") and nxt is not None and nxt not in _RESOLVES_THAT:
                    if nxt in ARTEFACTS and not _detailed(said, i + 1):
                        return {**base, "rule": "definite", "slot": nxt}
                    continue
                return {**base, "rule": "thing", "slot": w}
            if w in ("the", "my", "our") and nxt in ARTEFACTS and not _detailed(said, i + 1):
                return {**base, "rule": "definite", "slot": nxt}
    # "Hussein's instrument, which one is it?" asks about someone; a choice with nobody in it
    # ("which one is better?") has nothing to choose from.
    if re.search(r"\bwhich (?:one|ones|of them|of these|of those|is|are|should|would)\b", low) \
            and " or " not in low and "between" not in low and "," not in raw \
            and not _named(raw) and not re.search(r"[A-Z]\w*['’]s\b", raw) \
            and not _bind.mentions(raw)["relations"]:
        return {**base, "rule": "choice", "slot": "options"}
    if verb in SLOT_VERBS and not re.search(r"\d", raw):
        content = [w for w in said if w not in _LEAD and w not in _FILLER]
        if len(content) <= 2:
            obj = next((w for w in content if w != verb), None)
            return {**base, "rule": "slots", "slot": verb, "obj": obj}
    return None


def _named(text: str) -> bool:
    """A capitalised word after the first: a person the pronoun can point to."""
    return any(w[0].isupper() and w.lower() not in _bind._STOP for w in _WORD_RE.findall(str(text))[1:])


def _detailed(said: list[str], at: int) -> bool:
    """Does something after the noun say which one ("the article about bees")?"""
    return at + 1 < len(said) and said[at + 1] in _DETAIL_AFTER


# ----- the question ------------------------------------------------------------------------------------


def question_for(signal: dict, original: str) -> str:
    """The templated question for one signal. Every template ends in "?" and names the slot
    (`slots`), which `quality` checks."""
    kind = signal["kind"]
    if kind == TWO_PEOPLE:
        return f"Which {signal['relation']}, {join_or(signal['options'])}?"
    if kind == CONFLICT:
        a, b = signal["options"][:2]
        return f"I have two answers for that: {a} and {b}. Which one is right?"
    if kind == UNKNOWN:
        return f"{UNKNOWN_LEAD} {put_back(original)}"
    rule, slot = signal.get("rule"), signal.get("slot")
    if rule == "person":
        return f"Who do you mean by \"{slot}\"?"
    if rule == "thing":
        return f"What do you mean by \"{slot}\"? Could you paste it or say which one?"
    if rule == "vague":
        return f"What do you mean by \"{slot}\"? Which ones are you choosing between?"
    if rule == "definite":
        return f"Which {slot} do you mean? Could you paste it or tell me more about it?"
    if rule == "choice":
        return "Which options are you choosing between?"
    if rule == "slots":
        template = SLOT_VERBS.get(str(slot), "What exactly would you like me to {verb}, and when?")
        return template.format(obj=signal.get("obj") or "booking", verb=slot)
    raise ValueError(f"no question for signal {signal!r}")


def slots(signal: dict, original: str = "") -> list[str]:
    """What the question must name: the people, the values, the subject, the missing piece."""
    kind = signal["kind"]
    if kind in (TWO_PEOPLE, CONFLICT):
        return [str(o) for o in signal["options"]]
    if kind == UNKNOWN:
        return subject_slots(original)
    rule = signal.get("rule")
    if rule == "choice":
        return ["options"]
    if rule == "slots":
        verb, obj = str(signal.get("slot")), signal.get("obj")
        return [obj] if obj and "{obj}" in SLOT_VERBS.get(verb, "") else [verb]
    return [str(signal.get("slot"))]


def quality(question: str, signal: dict, original: str = "") -> dict:
    """The CPU check on a question (pre-registered): it ends in "?" and names the slot."""
    want = slots(signal, original)
    q = str(question).lower()
    named = [s for s in want if s.lower() in q]
    return {"ends_in_question_mark": str(question).rstrip().endswith("?"), "slots": want,
            "names_slot": bool(want) and len(named) == len(want)}


# ----- the fold-back -----------------------------------------------------------------------------------

_VERBISH = frozenset("is are was were am be been lives live lived works work worked has have had moved "
                     "i i'm she's he's it's they're we're think".split())


def is_bare(reply: str) -> bool:
    """A short reply with no verb of its own ("Ana", "the first one", "Lisbon", "a nurse"): a
    referent to be bound into the question it answers, not a sentence to be told."""
    said = _words(reply)
    return 1 <= len(said) <= 4 and not any(w in _VERBISH for w in said)


_ORDINALS = {"first": 0, "1st": 0, "former": 0, "second": 1, "2nd": 1, "third": 2, "3rd": 2}


def pick(reply: str, options: Sequence[str]) -> int | None:
    """Which option the reply chose: the one option whose words it contains, or an ordinal
    ("the second one", "the latter"). None when it names none, or more than one."""
    said = _words(reply)
    hits = []
    for i, opt in enumerate(options):
        o = _words(opt)
        if o and any(said[j:j + len(o)] == o for j in range(len(said) - len(o) + 1)):
            hits.append(i)
    if len(hits) == 1:
        return hits[0]
    if hits:
        return None
    for w in said:
        if w in _ORDINALS and _ORDINALS[w] < len(options):
            return _ORDINALS[w]
        if w in ("latter", "last") and options:
            return len(options) - 1
    return None


def bind_name(question: str, relation: str, name: str) -> str:
    """The name bound into the question after its relation: "Where does my sister live?" with
    "Ana" -> "Where does my sister Ana live?" ("my sister's" -> "my sister Ana's")."""
    pat = re.compile(r"\b((?:[Mm]y|[Yy]our|[Oo]ur)\s+" + _phrase_re(relation) + r")(?![\w-])")
    return pat.sub(lambda m: f"{m.group(1)} {name}", str(question), count=1)


def clean_referent(reply: str) -> str:
    """A bare reply as a referent: stripped of edge punctuation and a leading article-free "just"."""
    return str(reply).strip().strip(".!?,;").strip()


def answer_statement(question: str, reply: str) -> str:
    """A bare reply to an ``unknown`` question, told as one sentence with the question it answers
    ("Where does my sister live: Lisbon."). One sentence, so the splitter keeps it whole."""
    return f"{str(question).strip().rstrip('?.! ')}: {clean_referent(reply)}."


# ----- tau ---------------------------------------------------------------------------------------------


def resolve_tau(value) -> tuple[float | None, dict | None]:
    """``--clarify-tau``: a number, or ``@path`` to `scripts/eval_clarify.py --mode fit-tau`'s JSON
    (its ``tau.value``), with provenance. None stays None. A missing file or a None value in it is
    a ValueError, never a default."""
    if value is None:
        return None, None
    text = str(value)
    if not text.startswith("@"):
        tau = float(text)
        if not 0.0 <= tau <= 1.0:
            raise ValueError(f"clarify tau must be in [0, 1], got {tau}")
        return tau, None
    path = Path(text[1:])
    if not path.is_file():
        raise ValueError(f"clarify tau file {path} does not exist")
    blob = path.read_bytes()
    got = (json.loads(blob).get("tau") or {}).get("value")
    if got is None:
        raise ValueError(f"{path} holds no tau.value")
    return float(got), {"path": str(path), "sha256": hashlib.sha256(blob).hexdigest(), "value": float(got)}


# ----- v2-requests: the model decides, through a tool call -------------------------------------------

ASK_USER = "ask_user"
# The prompt of v2-requests: the sentence the chat system message gains while the tool is offered,
# the tool's description and its one argument's. The pre-registration lets it be revised **at most
# three times, on dev only**, and runs the test once. A revision is one commit that edits these
# texts, adds one to ``revision`` and pins the new sha in `tests/test_clarify_v2.py` -- nothing
# else -- and then a new job (`configs/a40-v2-requests.json`). ``final`` ends the revising early:
# `scripts/eval_clarify.py` runs the test split only when the dev bars pass, or ``revision`` has
# reached the cap, or ``final`` is set, and every artefact records the revision and the texts'
# sha256 (`ask_prompt_sha`).
MAX_PROMPT_REVISIONS = 3
ASK_PROMPT = {
    "revision": 1,
    "final": False,
    # Revision 1 (2026-10-01, on dev only): at revision 0 the model asked in prose on about 33 of 45
    # underspecified dev requests ("Please provide the text you'd like me to shorten.") and called
    # ask_user on none. Its only two calls went to a tool that does not exist ("code"), so the call
    # path works and the channel was simply not chosen. The instruction now says the tool is the only
    # way to ask.
    "instruction": ("Do the request if it can be done as written. If it needs something you have not been shown "
                    "or told (a text, file, image, set of options, recipient, time or place), do not ask in "
                    "your reply: call ask_user with one short question. ask_user is the only way to ask the user "
                    "anything; a question written in your reply is never seen."),
    "tool": ("Ask the user one short question about something the request needs that you have not been shown "
             "or told. The question is shown to the user and your turn ends; their reply comes next."),
    "question": "the one short question to put to the user",
}
ASK_PROMPT_TEXTS = ("instruction", "tool", "question")
# The record's ``result`` for a call that put its question. Nothing reads it: the turn ends at the
# call (`AskUserBox.ends_turn`), so the model is never shown it.
ASK_USER_RESULT = "The question was put to the user; their reply is the next turn."


def ask_prompt_sha(prompt: dict | None = None) -> str:
    """The sha256 of the prompt's three texts: what a revision changes, and what an artefact of
    one prompt must never be read as an artefact of another by."""
    p = ASK_PROMPT if prompt is None else prompt
    blob = json.dumps({k: p[k] for k in ASK_PROMPT_TEXTS}, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


class AskUserBox(ToolBox):
    """v2's one tool, ``ask_user(question)``: row A17's box (`tools.ToolBox`) with its six tools
    replaced by this one, so the bridge's loop offers, parses, validates and records it exactly as
    it does theirs (`bridge.TextBridge._chat_with_tools`), in the base model's own format.

    Two attributes only this box has, and the loop reads both: ``instruction``, the sentence the
    chat system message gains while the box is offered (`bridge.chat_system`), and ``ends_turn``,
    the calls after which the turn is the user's -- a question put to the user is answered by the
    user's next turn, not by the model generating on. A call with no question in it is a refusal
    the model is shown (`tools.ToolError`) and ends nothing."""

    ends_turn = (ASK_USER,)

    def __init__(self, prompt: dict | None = None) -> None:
        self.prompt = dict(ASK_PROMPT if prompt is None else prompt)
        self.instruction = self.prompt["instruction"]
        super().__init__(None)
        self.counts = {ASK_USER: 0}

    def _build(self) -> list[Tool]:
        return [Tool(name=ASK_USER, description=self.prompt["tool"],
                     params={"question": {"type": "string", "description": self.prompt["question"]}},
                     required=("question",), call=self.ask_user)]

    def ask_user(self, question: str) -> str:
        if not str(question).strip():
            raise ToolError("ask_user needs the question to put to the user")
        return ASK_USER_RESULT


def tool_question(records) -> str | None:
    """The question of the first ``ask_user`` call that ran without an error, or None: v2's whole
    reading of "did it ask". The records come out of `tools.parse_tool_calls` over the model's own
    output, so an ask it did not make cannot be credited to it, and a question written as prose is
    an answer."""
    for record in records or ():
        if record.get("name") == ASK_USER and record.get("ran") and record.get("error") is None:
            question = str((record.get("arguments") or {}).get("question") or "").strip()
            if question:
                return question
    return None


# The no-tool floor's classifier (pre-registered): a reply is an ask when it **ends in "?", is under
# 30 words, and does no task**. "Does no task" is read three ways, each visible in the record: no
# code block; no list; and not a reply that says something and then closes on a generic offer ("The
# capital of Canada is Ottawa. Anything else?", "Here's one: ... Would you like another?"), which is
# how a short task ends. A reply that is only a question, or that explains what it lacks and then
# asks for it ("I can't see the file. Could you paste it?"), does no task.
ASK_MAX_WORDS = 30
_CLOSERS = "\"'”’)]*_ \t\n"
_LIST_LINE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+\S", re.M)
_OFFER = re.compile(r"\b(?:anything else|anything more|something else|any other|is there (?:anything|something)|"
                    r"(?:can|may|could) i (?:help|assist)|how (?:else )?(?:can|may) i help|"
                    r"(?:would|do) you (?:like|want) (?:another|more|a different)|"
                    r"(?:would|do) you (?:like|want) to (?:know|hear|learn|see|explore) more|want (?:another|more)|"
                    r"(?:would|do) you (?:like|want) me to (?:continue|expand|go on|elaborate|explain (?:more|further)|"
                    r"write (?:more|another)|add more))\b")
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])[\"'”’)\]*_]*\s+|\n+")


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_BREAK.split(str(text).strip()) if s and s.strip()]


def reply_asks(text: str) -> dict:
    """The pre-registered CPU classifier of a reply given with no tool: ``asks`` and the three
    readings behind it, so a rate can be re-derived from the record and a judge can overrule it."""
    raw = str(text).strip()
    n_words = len(_words(raw))
    ends = raw.rstrip(_CLOSERS).endswith("?")
    code = "```" in raw
    listed = bool(_LIST_LINE.search(raw))
    sentences = _sentences(raw)
    first_q = next((i for i, s in enumerate(sentences) if s.rstrip(_CLOSERS).endswith("?")), len(sentences))
    lead = sentences[:first_q]
    offer = bool(sentences) and bool(_OFFER.search(sentences[-1].lower()))
    does_task = code or listed or (bool(lead) and offer)
    return {"asks": bool(ends and n_words < ASK_MAX_WORDS and not does_task), "ends_in_question_mark": ends,
            "n_words": n_words, "code": code, "list": listed, "lead": " ".join(lead), "offer": offer,
            "does_task": does_task}


__all__ = ["ACTION_VERBS", "ARTEFACTS", "ASK_MAX_WORDS", "ASK_PROMPT", "ASK_PROMPT_TEXTS", "ASK_USER",
           "ASK_USER_RESULT", "AskUserBox", "CONFLICT", "MAX_PROMPT_REVISIONS", "SIGNALS", "SLOT_VERBS",
           "TWO_PEOPLE", "UNDERSPECIFIED", "UNKNOWN", "UNKNOWN_LEAD", "answer_statement", "ask_prompt_sha",
           "bind_name", "clean_referent", "conflict_candidates", "conflict_values", "flip_person", "is_bare",
           "is_imperative", "join_or", "names_after", "pick", "put_back", "quality", "question_for",
           "reply_asks", "resolve_tau", "slots", "subject_slots", "tool_question", "two_people",
           "underspecified", "unknown"]
