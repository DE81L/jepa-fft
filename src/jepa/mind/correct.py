"""Correcting a drafted answer against what the memory still holds (row A19, decision 26).

The bench measured on 2026-09-21 (`docs/log/bench-strings-qwen.md`, `docs/log/2026-09-21.md`)
says where the spelling of a rare string is lost, and it is not the memory. On the 1.5B reader a
told fact's invented string comes back **verbatim in the answer 0.483** of the time and
**verbatim in the reconstruction of the very entry that was recalled 0.640** of the time; on the
360M reader, 0.437 and 0.690. Told ``WJ-8928`` it answered ``JW-8928`` and reconstructed "The
cellar door opens with WJ-8928."; told ``926976`` it answered ``92698`` and reconstructed the
number exactly; told ``Driftmane`` it refused and reconstructed "We were told the duck is a
Driftmane.". The correction signal is therefore already present at inference time, in the same
entries the answer was read from, and this module is the two ways of using it:

* `snap`, deterministic and free -- the draft's rare-looking runs replaced by the nearest run the
  memory spells out, when it is within a small edit distance. No model call.
* `denoise_messages` / `denoise`, the model pass the user asked for ("we could run models as
  denoisers for text", 2026-09-20, decision 26; the design position is
  `docs/research/06-iterative-refinement-and-beyond-gpu.md`, Part A) -- the reader's own weights
  with its adapters off, re-reading the draft beside the reconstructions and rewriting it.

Both correctors are **bounded by the same thing**: the ceiling here is the reconstruction's own
rate (0.640 / 0.690), not 1.000, because nothing either of them does can recover a string the
entry no longer holds. Two-word names are the one kind where the reconstruction is no better than
the answer (0.017 / 0.183) and no readout change will help them.

**The failure mode to guard against is not missing a repair; it is making a right answer wrong.**
So every rule here is one-sided: a refusal is never touched, a run the memory already spells the
same way is never touched, a replacement must come out of the memory, and where two memory runs
are equally near nothing is replaced at all. The audit dict each function returns is what turns
that from a claim into a count: the bench reports a **damage rate** beside the repair rate from
these dicts, and a corrector whose damage does not sit well under its repair does not ship.

The standard library only -- no numpy and, above all, no torch: the model pass is a callable the
caller provides. So this module imports on the VPS's system interpreter and every rule in it is
testable without loading a checkpoint (`tests/test_correct.py`), which is the same arrangement
`bridge.py` uses for its four prompts and for the same reason.
"""
from __future__ import annotations

import re
from typing import Callable

from .system import is_abstention

# Punctuation stripped from the *edges* of a run and nowhere else -- the same set and the same
# rule as `scripts/bench_strings.py`'s ``norm_tokens``, deliberately: a corrector that split the
# text differently from the scorer would repair things the scorer cannot see and break things it
# can. The hyphen is an edge character ("WJ-8928," loses its comma, "-- WJ-8928" its dashes) and
# is never touched inside a run, because the hyphen inside a code is part of the code.
EDGE_PUNCT = "!\"#$%&'()*+,./:;<=>?@[\\]^_`{|}~‘’“”–—…-"

# Why a list of ordinary words and not a dictionary.
#
# First, what the list is *not* doing. What a rare string is here is decided structurally, by
# `is_rare_run`: a run with a digit in it (a code, a number, a year, half a date) or a run that
# is **capitalised** (a name, an invented breed). That rule is not a heuristic about this bench;
# it is what a name, a code and a number are in written English, and it is the thing that keeps
# ordinary nouns out -- "the kitten" and "the kitchen" are two edits apart and neither is ever a
# candidate, because neither is capitalised or numeric. This was not the first design: a word
# list alone was, and `tests/test_correct.py` caught it proposing "kitten" as a rare string.
#
# The list is the second line, and it exists for the capitalised ordinary word -- the first word
# of a sentence ("The", "Your"), and the month names, which are the case that made it
# non-optional: "June" and "July" are one edit apart and a date is exactly the kind of thing two
# recalled entries both carry. Three reasons it is a list in the repository:
#
# 1. **A dictionary would be the wrong instrument.** The strings this has to repair are built out
#    of ordinary English parts on purpose -- Brindlecoat, Tawnyplume, Driftmane, Nealingham --
#    and the way a reader loses them is by splitting them into their parts ("Tawny flannel" for
#    "Tawnyplume"). A dictionary lookup says "ordinary" for exactly the pieces that need
#    repairing, so it would suppress the repairs and pass the misspellings that happen not to be
#    words. The guard that actually keeps this conservative is not a vocabulary at all: it is the
#    edit distance to something the memory itself said.
# 2. **Reproducibility.** A number is a field in an artefact that has to be re-runnable
#    (CLAUDE.md). `/usr/share/dict/words` is not on the VPS, is a different file on the laptop
#    and is a different file again on any machine this is re-run on, so the same draft would be
#    corrected differently in the test and in the run. A list in the repository is the same list
#    everywhere.
# 3. **It only has to be a safety net.** An ordinary word in a draft is almost always in the
#    reconstructions too -- it came out of the same sentence -- and a run the memory already
#    spells the same way is skipped before the distance is ever computed.
#
# So: ordinary English, not this bench's vocabulary, and short enough to read.
COMMON_WORDS = frozenset("""
a able about above across after afternoon again against all almost alone along already also although always am
among an and another answer any anyone anything are around as ask asked at away
baby back bad bag bank be because become bed been before begin behind being believe below beside best better
between big bike bill birthday bit black blue boat book both bottle box boy bring brought brown building bus
business busy but buy by
cafe call called calls came can cannot car card care carry case cat catch centre center chair chance change
check child children church city class clean clear clock close coat coffee cold come comes coming company
could country course court cousin cover cup cut
dad dark date daughter day days dead deal dear decide deep dentist desk did die different dinner do doctor does
dog doing done door down draw dress drink drive driver drop dry during
each early east easy eat egg eight either else empty end enough evening ever every everyone everything exactly
except eye
face fact fall family far farm fast father feel few field fill find fine finish fire first fish five fix flat
floor food foot for forget found four free friday friend friends from front full fun
game garage garden gas gate get girl give given glass go goes going gold gone good got grandmother grandfather
great green grey gray ground group grow guess
had hair half hall hand happen happy hard has hat have having he head hear heard heart heavy held help her here
hers herself hey high him himself his hit hold holiday home hope horse hospital hot hotel hour hours house how
however hundred husband
i ice idea if ill in inside instead into is it its itself
january february march april may june july august september october november december
job join journey july jump just
keep kept key kind kitchen knew know known
lady land landlord large last late later laugh lead learn least leave led left leg less let letter library life
lift light like line list listen little live lived lives living local lock long look looked looking lose lost
lot love low lunch
machine made mail main make makes making man manager many map mark market match may maybe me meal mean meet meeting
member men message met middle might mile milk mind mine minute minutes miss mistake mobile money monday month
months more morning most mother mouth move much mum music must my myself
name named names near nearly neck need needs neighbour neighbor never new news next nice night nine no none nor
north nose not note nothing now number numbers nurse
of off offer office often oh oil old on once one only open opened opens or order other others our ours out
outside over own
page paper parcel parents park part party pass past pay people perhaps person phone photo pick picture piece
place plan plane plant play please point police poor post pound power press pretty price problem put
question quick quiet quite
radio rain rather reach read ready real really reason red remember rent repair rest return rich ride right ring
river road room round row run
sad safe said same saturday save saw say says school sea seat second see seem seen sell send sent september
service set seven several shall shape share she sheet shoe shop short should show shut sick side sign simple
since sing single sir sister sit six size sleep slow small smile snow so sold some someone something sometimes
son song soon sorry sort sound south speak spend spoke spring staff stand star start started state station stay
step still stone stop store story straight street strong student study such sudden summer sun sunday supper
sure surprise sweet swim
table take taken talk tall taxi tea teacher team tell ten tennis than thank that the their theirs them
themselves then there these they thing things think third this those though thought three through throw
thursday ticket tidy time times tired to today together told tomorrow tonight too took top touch toward town
train travel tree trip trouble true try tuesday turn twelve twenty two type
uncle under understand until up upon us use used uses using usually
van very view village visit voice
wait walk wall want wanted warm was wash watch water way we wear wednesday week weeks welcome well went were
west wet what when where whether which while white who whole whom whose why wide wife will win wind window
wine winter wish with within without woman women wood word words work worked working world worry would write
written wrong wrote
yard year years yellow yes yesterday yet you young your yours yourself
""".split())

# A whitespace run, with its separator kept, so a corrected draft keeps the spacing it came with:
# the bench's scorer strips surrounding punctuation but not the shape of the sentence, and a
# corrector that rebuilt the text with ``" ".join`` would quietly rewrite every answer it touched.
_SPLIT = re.compile(r"(\s+)")

__all__ = ["COMMON_WORDS", "DENOISE_RULE", "denoise", "denoise_messages", "edit_distance",
           "grounded_in", "is_rare_run", "rare_runs", "snap"]


# --------------------------------------------------------------------------------------
# What a rare string looks like
# --------------------------------------------------------------------------------------

def edit_distance(a: str, b: str) -> int:
    """Levenshtein, iterative, over strings short enough that nothing cleverer is warranted.

    The same implementation as `scripts/bench_strings.py`'s, because the bench's *near* rule and
    this module's *snap* rule have to mean the same "two edits apart" -- a repair the scorer
    would not even call near would be a repair of nothing.
    """
    if a == b:
        return 0
    if not a or not b:
        return len(a) + len(b)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def fold(run: str) -> str:
    """The form two runs are **compared** in: case-folded, letters and digits only.

    Where the hyphen goes is one of the things the answering pass gets wrong -- it answered
    ``PK-8-255`` for ``PK-825-P`` and ``KJ-4516`` for ``KJ-452-K`` -- so comparing the punctuation
    would put a code's own misspelling out of reach of any small distance. Nothing is *written*
    in this form: a replacement inserts the memory's run exactly as the memory spells it, hyphens
    and all, so the code's punctuation comes back with it.
    """
    return "".join(ch for ch in str(run).casefold() if ch.isalnum())


def _split_edges(piece: str) -> tuple[str, str, str]:
    """``(leading punctuation, the run itself, trailing punctuation)`` of one whitespace token."""
    start, end = 0, len(piece)
    while start < end and piece[start] in EDGE_PUNCT:
        start += 1
    while end > start and piece[end - 1] in EDGE_PUNCT:
        end -= 1
    return piece[:start], piece[start:end], piece[end:]


def is_rare_run(run: str, *, min_len: int = 4) -> bool:
    """Whether one run looks like a rare string rather than a word of English.

    The rule, written out because it is the thing that decides what may be touched:

    * shorter than ``min_len`` in its compared form (`fold`) and it is not a candidate at all --
      "KX" and "12" are too short for an edit distance of two to mean anything;
    * a run with a **digit** in it is always a candidate: codes, plain numbers, years and the
      numeric halves of dates are what this exists for, and no word list can hold them;
    * otherwise the run must be **capitalised**, which is what a name is in written English, and
      is how every proper noun, two-word name and invented breed the bench lost came back
      (`Thokrke`, `Ceblingham`, `Stilgakham`, `Tawny Pylum`) -- and how none of the ordinary
      nouns beside them did;
    * and a capitalised run must not be an ordinary English word (`COMMON_WORDS`), which for a
      hyphenated run means *every* alphabetic part of it is one. This catches the capital that
      only means "start of a sentence", and the months.

    One-sided on purpose, and the loss is stated rather than hidden: a rare string the reader
    wrote in lower case is not a candidate and is not repaired. Being a candidate only earns a
    run the right to be compared with what the memory said, and a candidate with nothing within
    ``max_edits`` of it is left alone either way.
    """
    body = fold(run)
    if len(body) < int(min_len):
        return False
    if any(ch.isdigit() for ch in body):
        return True
    if not str(run)[:1].isupper():
        return False
    low = str(run).casefold()
    if low in COMMON_WORDS:
        return False
    parts = [p for p in re.split(r"[-'’]+", low) if len(p) > 1]
    return not (len(parts) > 1 and all(p in COMMON_WORDS for p in parts))


def rare_runs(texts, *, min_len: int = 4) -> list[str]:
    """Every rare-looking run of ``texts``, in order, first spelling kept, duplicates dropped.

    ``texts`` is one string or an iterable of them (the reconstructions of what was recalled).
    Deduplicated by `fold`, so "WJ-8928" and "wj-8928." are one candidate and the memory's first
    spelling of it is the one a replacement would use.
    """
    if isinstance(texts, str):
        texts = [texts]
    out: list[str] = []
    seen: set[str] = set()
    for text in texts or ():
        for piece in _SPLIT.split(str(text or "")):
            _head, run, _tail = _split_edges(piece)
            key = fold(run)
            if run and key not in seen and is_rare_run(run, min_len=min_len):
                seen.add(key)
                out.append(run)
    return out


# --------------------------------------------------------------------------------------
# The deterministic arm
# --------------------------------------------------------------------------------------

def snap(draft: str, reconstructions, *, max_edits: int = 2, min_len: int = 4) -> tuple[str, dict]:
    """The draft with each rare-looking run pulled onto the nearest one the memory spells out.

    ``reconstructions`` are the reader's reconstructions of the entries it recalled -- all of
    them, not only the entry the answer came from, because that is what a real ask has in hand.

    What is replaced, and nothing else:

    * the draft must not be a refusal (`system.is_abstention`). "I don't know." is an answer this
      system is measured for giving and a corrector that turned it into a guess would be trading
      A3 for A19;
    * the run must look rare (`is_rare_run`) and the memory's run must too;
    * they must differ (a run the memory already spells the same way is left, and is recorded as
      considered so the audit shows the corrector looked);
    * they must be within ``max_edits`` in the compared form (`fold`);
    * and the nearest memory run must be **unambiguous**. Two memory runs equally near a draft
      run means the memory is offering two spellings and the corrector has no way to choose;
      choosing anyway is how a right answer becomes a wrong one, so nothing is replaced.

    Returns ``(text, audit)``. The audit names every replacement -- what, with what, how far --
    and every run that was looked at and left, with the reason. It is the only way the bench can
    count a **damage** (a right answer made wrong) beside a repair, and without both the arm
    cannot be judged.
    """
    max_edits, min_len = int(max_edits), int(min_len)
    audit: dict = {"corrector": "snap", "max_edits": max_edits, "min_len": min_len,
                   "changed": False, "replacements": [], "considered": [], "memory_runs": [],
                   "reason": None}
    text = "" if draft is None else str(draft)
    if not text.strip():
        audit["reason"] = "empty draft"
        return text, audit
    if is_abstention(text):
        audit["reason"] = "the draft is a refusal"
        return text, audit
    memory = rare_runs(reconstructions, min_len=min_len)
    audit["memory_runs"] = list(memory)
    if not memory:
        audit["reason"] = "no rare string in the memory"
        return text, audit

    folded = [fold(run) for run in memory]
    pieces = _SPLIT.split(text)
    for at, piece in enumerate(pieces):
        head, run, tail = _split_edges(piece)
        if not run or not is_rare_run(run, min_len=min_len):
            continue
        key = fold(run)
        distances = [edit_distance(key, other) for other in folded]
        best = min(distances)
        nearest = [memory[i] for i, d in enumerate(distances) if d == best]
        note = {"run": run, "nearest": nearest[0], "distance": best}
        if best == 0:
            note["verdict"] = "already in the memory"
        elif best > max_edits:
            note["verdict"] = f"nearest is {best} edits away, over max_edits"
        elif len({fold(n) for n in nearest}) > 1:
            note["verdict"] = "two memory runs are equally near, so neither is used"
            note["also"] = list(nearest[1:])
        else:
            pieces[at] = head + nearest[0] + tail
            note["verdict"] = "replaced"
            audit["replacements"].append({"from": run, "to": nearest[0], "distance": best, "at": at})
        audit["considered"].append(note)

    audit["changed"] = bool(audit["replacements"])
    if not audit["considered"]:
        audit["reason"] = "no rare string in the draft"
    return "".join(pieces), audit


# --------------------------------------------------------------------------------------
# The model arm
# --------------------------------------------------------------------------------------

# The fifth prompt this repository puts in front of a model, and the narrowest. It is not asked
# what the answer is -- the reader has already said -- only to reconcile one string in it with
# what the memory spells out. "Change nothing else" and "return it unchanged" are both stated
# because the two ways this pass can cost more than it pays are rewriting a right answer into a
# different sentence and inventing a third spelling of the string; the guard the caller passes
# catches the second, and only the instruction can discourage the first.
DENOISE_RULE = (
    "You are given some memories, a question that was asked about them, and a draft answer written from "
    "them. The draft may have misspelled a name, a code or a number that the memories spell out. Return "
    "the draft with that spelling corrected to the memories' spelling, exactly as the memories write it. "
    "Change nothing else: keep every other word, the wording and the punctuation as they are. If the draft "
    "already agrees with the memories, return the draft unchanged. Never write a name, a code or a number "
    "that is not in the memories. Reply with the corrected draft and nothing else.")

MEMORY_HEADER = "Memories:"


def denoise_messages(question: str, draft: str, reconstructions) -> list[dict]:
    """The chat messages for one correction pass, in the shape `bridge.build_phrase_messages` uses.

    A pure function of its arguments, like the four prompts in `bridge.py`, so what is asked is a
    tested string and not something only a GPU can show. The memories come first because they are
    the evidence and the draft is what is being judged against them; the draft is last, so the
    thing the model has to reproduce is the last thing it read.

    The memories are the **reconstructions** of the recalled entries, not the told sentences:
    this prompt has to work at inference time, where the told sentences are gone and eight gist
    vectors per entry are what is left.
    """
    lines = [MEMORY_HEADER]
    texts = [str(t).strip() for t in ([reconstructions] if isinstance(reconstructions, str) else
                                      list(reconstructions or ()))]
    lines += [f"{i}. {t}" for i, t in enumerate([t for t in texts if t], 1)] or ["(none)"]
    lines.append(f"Question: {str(question).strip()}")
    lines.append(f"Draft answer: {str(draft).strip()}")
    return [{"role": "system", "content": DENOISE_RULE},
            {"role": "user", "content": "\n".join(lines)}]


def grounded_in(reconstructions, *, min_len: int = 4) -> Callable[[str], bool]:
    """A ``keep_if`` for `denoise`: every rare-looking run of the rewrite is one the memory spells.

    The model arm's own failure mode is a **third** spelling -- told ``WJ-8928``, drafted
    ``JW-8928``, rewritten ``WJ-8298`` -- which would be neither the draft nor the memory and
    would read as a repair to nobody. This is the guard the caller passes so that cannot survive:
    a rewrite may only contain rare runs the memory already contains, compared by `fold` so the
    model is free to fix the punctuation of a code but not its letters.

    Ordinary English is not checked. The rewrite is one sentence of a life the memory is about
    and the instruction already says to change nothing but the string; policing its ordinary words
    would refuse every honest rephrasing and measure the wrong thing.
    """
    allowed = {fold(run) for run in rare_runs(reconstructions, min_len=min_len)}

    def keep_if(text: str) -> bool:
        return all(fold(run) in allowed for run in rare_runs(text, min_len=min_len))

    return keep_if


def denoise(question: str, draft: str, reconstructions, generate_fn, *,
            keep_if: Callable[[str], bool]) -> tuple[str, dict]:
    """One model correction pass over ``draft``, kept only if ``keep_if`` holds of the rewrite.

    ``generate_fn`` takes the message list `denoise_messages` builds and returns the model's text;
    it is injected rather than built here so this module imports no torch and the whole rule is
    testable without a checkpoint. The bench hands it the reader's own weights with the adapters
    off (`reader.ReaderModel.adapters_off`, through `bridge.TextBridge.from_reader`).

    ``keep_if`` is required and has no default. A rewrite this function cannot check is a rewrite
    that can say anything, and the point of the arm is to find out whether the model pays for its
    seconds -- so the caller states what it will accept, and `grounded_in` is the guard the bench
    states. Four things are refused before the guard ever runs, each because it can only lose:

    * a refusal is never rewritten (as in `snap`, and for the same reason);
    * an empty rewrite is no rewrite;
    * a rewrite that is itself a refusal never replaces an answer -- the pass was asked to fix a
      spelling, and turning an answer into "I don't know." is not a correction;
    * a rewrite identical to the draft is the draft, and is reported as such rather than as a
      change, so ``changed`` counts only what actually moved.
    """
    audit: dict = {"corrector": "denoise", "called": False, "kept": False, "changed": False,
                   "rewrite": None, "reason": None}
    text = "" if draft is None else str(draft)
    if not text.strip():
        audit["reason"] = "empty draft"
        return text, audit
    if is_abstention(text):
        audit["reason"] = "the draft is a refusal"
        return text, audit
    memories = [str(t).strip() for t in ([reconstructions] if isinstance(reconstructions, str) else
                                         list(reconstructions or ())) if str(t).strip()]
    if not memories:
        audit["reason"] = "nothing was recalled to correct against"
        return text, audit

    rewrite = str(generate_fn(denoise_messages(question, text, memories)) or "").strip()
    audit["called"] = True
    audit["rewrite"] = rewrite
    if not rewrite:
        audit["reason"] = "the model returned nothing"
        return text, audit
    if is_abstention(rewrite):
        audit["reason"] = "the rewrite is a refusal"
        return text, audit
    if rewrite == text.strip():
        audit["kept"] = True
        audit["reason"] = "the draft already agrees with the memory"
        return text, audit
    if not keep_if(rewrite):
        audit["reason"] = "the rewrite says something the memory does not"
        return text, audit
    audit["kept"] = audit["changed"] = True
    audit["reason"] = "rewritten"
    return rewrite, audit
