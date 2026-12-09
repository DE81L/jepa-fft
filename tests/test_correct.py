"""`jepa.mind.correct`: the two correctors of row A19, on the bench's own failures.

Every case in the first group is copied out of `docs/log/bench-strings-qwen.md` -- the told
string, what the 1.5B reader answered and what it reconstructed of the entry it had just read --
because the whole claim of this module is that the reconstruction holds the spelling the answer
lost (0.640 against 0.483 pooled), and a corrector tested on strings nobody measured would be a
corrector for a failure nobody has.

The second group is the one that decides whether this can ship. A corrector that repairs one
answer in three and breaks one in ten is worse than the single pass, so the rules that keep it
from touching anything are tested harder than the rules that make it act: a refusal, an ordinary
English word, an answer that is already right, a string too far away to be the same string, and
a memory that offers two spellings at the same distance.

Numpy and stdlib only: nothing here loads a checkpoint, and the model arm is exercised through an
injected ``generate_fn``, which is what makes the prompt and the guard testable on the VPS.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jepa.mind import correct as C  # noqa: E402


# --------------------------------------------------------------------------------------
# snap, on what the bench actually got wrong
# --------------------------------------------------------------------------------------

# (told, question, what the reader answered, what it reconstructed of the entry it read).
# `docs/log/bench-strings-qwen.md`, "What it said instead", plus the two number rows.
BENCH_MISSES = [
    ("WJ-8928", "What does the cellar door open with?", "JW-8928",
     "The cellar door opens with WJ-8928."),
    ("926976", "What number is the bike frame?", "92698",
     "The bike frame is numbered 926976."),
    ("Thokere", "What is my physiotherapist called?", "Thokrke",
     "My physiotherapist is called Thokere."),
    ("KJ-452-K", "What did I write the cellar door code down as?", "KJ-4516",
     "I wrote down the cellar door code as KJ-452-K."),
    ("424454", "What is my parking permit number?", "424456",
     "My parking permit number is 424454."),
    ("337095", "What number is the parking permit?", "337019",
     "The parking permit is numbered 337095."),
]


@pytest.mark.parametrize("told,question,answered,reconstructed", BENCH_MISSES)
def test_snap_repairs_the_bench_misses_whose_entry_still_held_the_string(told, question, answered,
                                                                        reconstructed):
    """The whole of A19's hypothesis, one row at a time: the answering pass lost the spelling and
    the reconstruction of the same entry still has it, so a small edit distance recovers it."""
    fixed, audit = C.snap(answered, [reconstructed])
    assert told in fixed, (answered, reconstructed, audit)
    assert audit["changed"] is True
    assert [(r["from"], r["to"]) for r in audit["replacements"]] == [(answered, told)]
    assert audit["replacements"][0]["distance"] <= 2


def test_snap_repairs_a_draft_that_is_a_whole_sentence_and_leaves_the_rest_of_it_alone():
    """The shipped readout phrases its span as a sentence (`bridge.phrase_many`), so what reaches
    a corrector is not always a bare span. Only the run moves; the spacing and the wording stay."""
    fixed, audit = C.snap("The cellar door opens with JW-8928.",
                          ["The cellar door opens with WJ-8928.", "My dentist is called Widdop."])
    assert fixed == "The cellar door opens with WJ-8928."
    assert [r["from"] for r in audit["replacements"]] == ["JW-8928"]


def test_snap_uses_every_recalled_entry_and_not_only_the_one_the_answer_came_from():
    """A real ask has the reconstructions of the k entries it recalled, and which of them carries
    the answer is exactly what is not known. The repair has to survive the distractors."""
    memories = ["My dentist is called Widdop.", "The bike frame is numbered 926976.",
                "Our kitten is a Tawnyplume.", "The gas inspection is on 14 March 2027."]
    fixed, audit = C.snap("92698", memories)
    assert fixed == "926976"
    assert audit["memory_runs"] == ["Widdop", "926976", "Tawnyplume", "2027"]


# --------------------------------------------------------------------------------------
# snap, on everything it must not touch
# --------------------------------------------------------------------------------------

def test_snap_never_rewrites_a_refusal():
    """Told `Driftmane`, the reader refused and reconstructed the fact correctly
    (`bench-strings-qwen.md`). A corrector that filled a refusal in with the memory's string would
    be trading row A3's honest abstention for row A19's verbatim, which is not a trade this
    project is allowed to make silently."""
    for refusal in ("I don't know", "I don't know.", "I do not know."):
        fixed, audit = C.snap(refusal, ["We were told the duck is a Driftmane."])
        assert fixed == refusal
        assert audit["changed"] is False and audit["replacements"] == []
        assert audit["reason"] == "the draft is a refusal"


def test_snap_leaves_an_answer_that_is_already_right():
    """The commonest case by far -- 0.483 of the bench -- and the one where a corrector can only
    lose. The run is still *looked at*, and the audit says so, which is how a run that was silently
    skipped is told from one that was checked against the memory and found to agree."""
    fixed, audit = C.snap("The cellar door opens with WJ-8928.",
                          ["The cellar door opens with WJ-8928."])
    assert fixed == "The cellar door opens with WJ-8928."
    assert audit["changed"] is False and audit["replacements"] == []
    assert [n["verdict"] for n in audit["considered"]] == ["already in the memory"]


def test_snap_leaves_a_string_further_away_than_max_edits():
    """Told `Nealingham`, the reader answered `Stilgakham` -- a different word, not a misspelling,
    and the bench does not score it as *near* either. Pulling it onto the memory's word would be
    the corrector answering the question, which is not what it is for."""
    fixed, audit = C.snap("Stilgakham",
                          ["I have been seeing a physiotherapist called Nealingham."])
    assert fixed == "Stilgakham"
    assert audit["changed"] is False
    assert audit["considered"][0]["run"] == "Stilgakham"
    assert audit["considered"][0]["distance"] > 2
    assert "over max_edits" in audit["considered"][0]["verdict"]


def test_snap_leaves_the_split_compounds_the_bench_could_not_recover():
    """`Tawny Pylum` for `Tawnyplume` is the failure a denoising readout cannot reach with a small
    distance, and the arm must say so rather than half-fix it into something new."""
    fixed, audit = C.snap("Tawny Pylum", ["We were told the parrot is called a Tawnyplume."])
    assert fixed == "Tawny Pylum"
    assert audit["replacements"] == []


def test_snap_does_not_touch_ordinary_english():
    """The word list's job (`COMMON_WORDS`): the ordinary words of the sentence are not candidates
    at all, so no amount of near-miss arithmetic can reach them. Months are the case that made the
    list non-optional -- "june" and "july" are one edit apart."""
    fixed, audit = C.snap("The boiler service is on 12 June 2029.",
                          ["The car service is on 12 July 2029.", "My locker number is 40712."])
    assert fixed == "The boiler service is on 12 June 2029."
    assert not any(n["run"].casefold() in {"june", "service", "boiler", "the", "is", "on"}
                   for n in audit["considered"]), audit["considered"]
    assert audit["changed"] is False


def test_snap_refuses_when_two_memory_runs_are_equally_near():
    """The memory offering two spellings at the same distance is the memory declining to say, and
    a corrector that picked one would be guessing with a right answer in its hands."""
    fixed, audit = C.snap("The code is KX-4471.",
                          ["The side gate opens with KX-4472.", "The bike lock code is KX-4470."])
    assert fixed == "The code is KX-4471."
    assert audit["changed"] is False
    note = audit["considered"][0]
    assert note["distance"] == 1 and "equally near" in note["verdict"]
    assert note["also"] == ["KX-4470"]


def test_snap_does_nothing_when_the_memory_lost_the_string_too():
    """Told `Ceablingham`, the reader answered `Ceblingham` **and reconstructed `Ceblingham`**
    (`bench-strings-qwen.md`): this row is inside the 0.640 the reconstruction itself misses, and
    it is the honest statement of the arm's ceiling. The repair is only available where the entry
    still holds the spelling -- give it back and the same draft is repaired."""
    lost, audit = C.snap("Ceblingham", ["We landlord we use is called Ceblingham."])
    assert lost == "Ceblingham" and audit["changed"] is False
    held, audit = C.snap("Ceblingham", ["The landlord we use is called Ceablingham."])
    assert held == "Ceablingham" and audit["replacements"][0]["distance"] == 1


def test_snap_reports_nothing_to_work_with_rather_than_failing():
    for draft, memories, reason in [("", ["The bike frame is numbered 926976."], "empty draft"),
                                    ("92698", [], "no rare string in the memory"),
                                    ("92698", ["The kitten is ours."], "no rare string in the memory"),
                                    ("It is ours.", ["The bike frame is numbered 926976."],
                                     "no rare string in the draft")]:
        fixed, audit = C.snap(draft, memories)
        assert fixed == draft and audit["reason"] == reason and audit["changed"] is False


def test_the_audit_says_what_moved_and_what_was_looked_at():
    """The dict is not decoration: the bench counts a **damage** (a right answer made wrong) from
    it, and damage is the number that stops this mechanism from shipping."""
    fixed, audit = C.snap("JW-8928 or 92698", ["The cellar door opens with WJ-8928.",
                                               "The bike frame is numbered 926976."])
    assert fixed == "WJ-8928 or 926976"
    assert audit["corrector"] == "snap" and audit["max_edits"] == 2 and audit["min_len"] == 4
    assert audit["changed"] is True
    assert [(r["from"], r["to"], r["distance"]) for r in audit["replacements"]] == [
        ("JW-8928", "WJ-8928", 2), ("92698", "926976", 2)]
    assert [n["verdict"] for n in audit["considered"]] == ["replaced", "replaced"]
    assert audit["memory_runs"] == ["WJ-8928", "926976"]


def test_max_edits_and_min_len_are_the_knobs_they_say_they_are():
    far = "The cellar door opens with JW-892."
    assert C.snap(far, ["The cellar door opens with WJ-8928."])[0] == far, "three edits is too far"
    assert C.snap(far, ["The cellar door opens with WJ-8928."], max_edits=3)[0] == \
        "The cellar door opens with WJ-8928."
    # min_len is on the compared form, which drops the punctuation: "KX-44" is four characters.
    assert C.snap("KX-44", ["The side gate opens with KX-45."])[0] == "KX-45"
    assert C.snap("KX-44", ["The side gate opens with KX-45."], min_len=5)[0] == "KX-44"


@pytest.mark.parametrize("run,rare", [
    ("WJ-8928", True), ("926976", True), ("Thokere", True), ("Tawnyplume", True), ("2027", True),
    ("Widdop", True), ("KJ-452-K", True), ("Sniepen", True),
    # Capitalised or numeric, or it is not a candidate. This is what keeps the ordinary nouns of
    # a told life out: "kitten" and "kitchen" are two edits apart and neither can ever be reached.
    ("kitten", False), ("kitchen", False), ("physiotherapist", False), ("cellar", False),
    ("June", False), ("March", False), ("The", False), ("Your", False),
    ("cat", False),                     # under min_len before anything else is consulted
    ("the", False), ("12", False), ("it.", False),
])
def test_what_counts_as_a_rare_looking_run(run, rare):
    assert C.is_rare_run(run) is rare


# --------------------------------------------------------------------------------------
# The model arm: the prompt, and the guard on what comes back
# --------------------------------------------------------------------------------------

MEMORIES = ["The cellar door opens with WJ-8928.", "My dentist is called Widdop."]
QUESTION = "What does the cellar door open with?"


def test_denoise_messages_is_the_prompt_it_says_it_is():
    """Pinned, like `bridge`'s three prompts: what is put in front of a model is a tested string,
    and a change to it is a change to the experiment and has to be seen in a diff."""
    messages = C.denoise_messages(QUESTION, "JW-8928", MEMORIES)
    assert [m["role"] for m in messages] == ["system", "user"]
    assert messages[0]["content"] == C.DENOISE_RULE
    assert messages[1]["content"] == (
        "Memories:\n"
        "1. The cellar door opens with WJ-8928.\n"
        "2. My dentist is called Widdop.\n"
        "Question: What does the cellar door open with?\n"
        "Draft answer: JW-8928")
    # The memories stand before the draft, and the draft is the last thing the model reads.
    body = messages[1]["content"]
    assert body.index("Memories:") < body.index("Question:") < body.index("Draft answer:")
    # Every instruction the arm depends on is in the rule and not in the caller.
    for phrase in ("Change nothing else", "return the draft unchanged", "not in the memories"):
        assert phrase in C.DENOISE_RULE


def test_denoise_keeps_a_rewrite_that_agrees_with_the_memory():
    said = []

    def generate(messages):
        said.append(messages)
        return "The cellar door opens with WJ-8928."

    fixed, audit = C.denoise(QUESTION, "The cellar door opens with JW-8928.", MEMORIES, generate,
                             keep_if=C.grounded_in(MEMORIES))
    assert fixed == "The cellar door opens with WJ-8928."
    assert audit["called"] and audit["kept"] and audit["changed"]
    assert audit["reason"] == "rewritten" and len(said) == 1


def test_denoise_rejects_a_third_spelling_the_model_invented():
    """The model arm's own failure mode: told `WJ-8928`, drafted `JW-8928`, rewritten `WJ-8298` --
    neither the draft nor the memory, and a repair to nobody. The guard is what makes the arm's
    numbers readable at all, so it is tested on the thing it exists to catch."""
    fixed, audit = C.denoise(QUESTION, "JW-8928", MEMORIES, lambda m: "WJ-8298",
                             keep_if=C.grounded_in(MEMORIES))
    assert fixed == "JW-8928", "the draft stands when the rewrite cannot be checked"
    assert audit["called"] is True and audit["kept"] is False and audit["changed"] is False
    assert audit["rewrite"] == "WJ-8298"
    assert audit["reason"] == "the rewrite says something the memory does not"


def test_the_guard_reads_rare_runs_and_not_ordinary_words():
    keep_if = C.grounded_in(MEMORIES)
    assert keep_if("The cellar door opens with WJ-8928.") is True
    assert keep_if("You open the cellar door with wj-8928") is True, "punctuation and case are free"
    assert keep_if("Your dentist, Widdop, has the code WJ-8928.") is True
    assert keep_if("The cellar door opens with WJ-8298.") is False
    assert keep_if("The cellar door opens with KX-4471.") is False


def test_denoise_never_rewrites_a_refusal_and_never_writes_one():
    called = []
    fixed, audit = C.denoise(QUESTION, "I don't know.", MEMORIES,
                             lambda m: called.append(m) or "WJ-8928", keep_if=lambda t: True)
    assert fixed == "I don't know." and called == [] and audit["called"] is False
    assert audit["reason"] == "the draft is a refusal"

    fixed, audit = C.denoise(QUESTION, "JW-8928", MEMORIES, lambda m: "I don't know.",
                             keep_if=lambda t: True)
    assert fixed == "JW-8928" and audit["kept"] is False
    assert audit["reason"] == "the rewrite is a refusal"


def test_denoise_reports_an_unchanged_rewrite_as_unchanged():
    """0.483 of the bench is already right, and on those the arm is supposed to do nothing. That
    has to read as ``changed`` False, or the arm's own audit would count its no-ops as work."""
    fixed, audit = C.denoise(QUESTION, "WJ-8928", MEMORIES, lambda m: "WJ-8928",
                             keep_if=C.grounded_in(MEMORIES))
    assert fixed == "WJ-8928"
    assert audit["called"] is True and audit["kept"] is True and audit["changed"] is False
    assert audit["reason"] == "the draft already agrees with the memory"


def test_denoise_falls_back_to_the_draft_when_there_is_nothing_to_work_with():
    for draft, memories, reason, called in [
            ("", MEMORIES, "empty draft", False),
            ("JW-8928", [], "nothing was recalled to correct against", False),
            ("JW-8928", MEMORIES, "the model returned nothing", True)]:
        generate = (lambda m: "") if called else (lambda m: pytest.fail("the model was asked"))
        fixed, audit = C.denoise(QUESTION, draft, memories, generate, keep_if=lambda t: True)
        assert fixed == draft and audit["reason"] == reason and audit["called"] is called


def test_keep_if_has_no_default():
    """A rewrite nobody can check is a rewrite that can say anything. The caller has to state what
    it will accept, which is why the bench's guard is visible in the bench and not hidden here."""
    with pytest.raises(TypeError):
        C.denoise(QUESTION, "JW-8928", MEMORIES, lambda m: "WJ-8928")  # noqa: missing keep_if
