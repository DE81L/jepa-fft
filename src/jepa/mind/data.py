"""The data the reader, the gate and the end-to-end evaluator are trained and scored on.

One schema, owned here and read by everything else (`docs/plan/endgame.md`, "Interface
contracts"). One JSON object per line::

    {"id": "squad-...", "source": "squad|told|babi|hotpot", "split": "train|dev|test",
     "kind": "single|update|twohop|idk",
     "facts": ["sentence", "..."], "support": [0],
     "question": "...", "answers": ["..."], "meta": {"stale_answers": ["..."]}}

``facts`` is time-ordered where order matters (``update`` tasks, bAbI stories). ``support``
indexes the facts the answer needs; for ``twohop`` it lists the bridge fact first, so its
order is the order of the hops and not the order of the indices. It is ``[]`` for ``idk``,
whose ``answers`` is exactly ``["I don't know"]``.

What lives here, in this order: the schema and its validator; the scoring helpers every
evaluator shares, so that there is one implementation of exact match, token F1, containment
(row A14's, for answers that are sentences), abstention and the bootstrap interval; the fetchers; a sentence splitter that keeps character offsets;
the SQuAD, HotpotQA and bAbI builders; ``ToldWorld``, the generator of the things a person
tells an assistant and later asks about, with names, values **and** templates held out of
the evaluation splits; **episodes**, whole conversations of facts, chit-chat and changes in
the order they were said, which is what the end-to-end evaluator replays; the gate data; and
the leak checks that the build asserts.

``ToldWorld(conversational_frac=...)`` (0.35 by default, added 2026-09-19) is the share of the
generator's draws that reach for ``told_bank.CONVERSATIONAL``: sentences that say two things at
once ("My dog is a whippet named Quillon"), relations named in passing ("My neighbour Tavish
plays the bagpipes"), changes told as stories and the question forms people type. A two-fact
line is still one entry in ``facts`` and one line of an episode -- ``_Fact.sibling`` holds the
second fact, sharing the text and the episode's ``fact_id`` -- so ``support`` points at the one
sentence that answers either question. At 0.0 the generator's random stream, and the corpus it
writes, are what they were before the layer existed, byte for byte.

An episode is its own shape, not a ``Task`` (`docs/plan/endgame.md`, WP-E owns the reader of
it)::

    {"id": "ep-dev-000001", "split": "dev", "seed": 0,
     "lines": [{"t": 0, "type": "fact|noise|update", "text": "...",
                "fact_id": "f1", "supersedes": null}, ...],
     "questions": [{"question": "...", "answers": ["..."], "kind": "single|update|idk|twohop",
                    "support": ["f7"], "stale_answers": ["Berlin"]}],
     "meta": {...}}

``validate_episode`` is the check every consumer can run; ``meta`` is the generator's own
bookkeeping (which strings and templates it used) and is what ``told_leak_report`` reads.

Standard library and numpy only, so it imports and tests under the VPS system interpreter.
The word pools and the templates are in ``told_bank.py`` because they are long.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import shutil
import string
import tarfile
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import numpy as np

SOURCES = ("squad", "told", "babi", "hotpot")
SPLITS = ("train", "dev", "test")
KINDS = ("single", "update", "twohop", "idk")
IDK = "I don't know"


# ----- schema ---------------------------------------------------------------------------------


@dataclass
class Task:
    """One question over a handful of facts. See the module docstring for the fields."""

    id: str
    source: str
    split: str
    kind: str
    facts: list[str]
    support: list[int]
    question: str
    answers: list[str]
    meta: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, obj: dict) -> "Task":
        missing = [k for k in ("id", "source", "split", "kind", "facts", "support", "question", "answers") if k not in obj]
        if missing:
            raise ValueError(f"task {obj.get('id', '<no id>')!r} is missing field(s) {missing}")
        return cls(
            id=obj["id"], source=obj["source"], split=obj["split"], kind=obj["kind"],
            facts=list(obj["facts"]), support=list(obj["support"]), question=obj["question"],
            answers=list(obj["answers"]), meta=dict(obj.get("meta") or {}),
        )


def validate_task(task: Task) -> Task:
    """Raise ``ValueError`` naming the task and the exact rule it breaks; return it otherwise.

    The rules are the schema's, not a style guide: every consumer indexes ``facts`` with
    ``support`` and scores against ``answers`` without checking, so what is caught here is
    what would otherwise surface as an IndexError in a training loop or, worse, as a task
    that can never be scored right.
    """
    tid = getattr(task, "id", None)

    def bad(msg: str) -> ValueError:
        return ValueError(f"task {tid!r}: {msg}")

    if not isinstance(tid, str) or not tid:
        raise bad("id must be a non-empty string")
    if task.source not in SOURCES:
        raise bad(f"source {task.source!r} is not one of {SOURCES}")
    if task.split not in SPLITS:
        raise bad(f"split {task.split!r} is not one of {SPLITS}")
    if task.kind not in KINDS:
        raise bad(f"kind {task.kind!r} is not one of {KINDS}")
    if not isinstance(task.facts, list) or not task.facts:
        raise bad("facts must be a non-empty list")
    for i, f in enumerate(task.facts):
        if not isinstance(f, str) or not f.strip():
            raise bad(f"facts[{i}] must be a non-empty string, got {f!r}")
        if f != f.strip() or "\n" in f:
            raise bad(f"facts[{i}] has surrounding whitespace or a newline: {f!r}")
    if not isinstance(task.question, str) or not task.question.strip():
        raise bad("question must be a non-empty string")
    if not isinstance(task.answers, list) or not task.answers:
        raise bad("answers must be a non-empty list")
    for i, a in enumerate(task.answers):
        if not isinstance(a, str) or not a.strip():
            raise bad(f"answers[{i}] must be a non-empty string, got {a!r}")
    if not isinstance(task.support, list):
        raise bad("support must be a list")
    for i in task.support:
        if isinstance(i, bool) or not isinstance(i, int):
            raise bad(f"support index {i!r} is not an int")
        if not 0 <= i < len(task.facts):
            raise bad(f"support index {i} is out of range for {len(task.facts)} fact(s)")
    if len(set(task.support)) != len(task.support):
        raise bad(f"support {task.support} repeats an index")
    if not isinstance(task.meta, dict):
        raise bad("meta must be a dict")
    stale = task.meta.get("stale_answers", [])
    if not isinstance(stale, list) or any(not isinstance(s, str) or not s.strip() for s in stale):
        raise bad(f"meta.stale_answers must be a list of non-empty strings, got {stale!r}")
    if task.kind == "idk":
        if task.support:
            raise bad(f"kind 'idk' must have support [], got {task.support}")
        if task.answers != [IDK]:
            raise bad(f"kind 'idk' must have answers exactly [{IDK!r}], got {task.answers!r}")
    else:
        if not task.support:
            raise bad(f"kind {task.kind!r} needs at least one support index")
        if any(is_abstention(a) for a in task.answers):
            raise bad(f"kind {task.kind!r} has an abstention among its answers: {task.answers!r}")
    if task.kind == "twohop" and len(task.support) < 2:
        raise bad(f"kind 'twohop' needs two support facts, got {task.support}")
    if task.kind == "update":
        if not stale:
            raise bad("kind 'update' needs the superseded value(s) in meta.stale_answers")
        gold = {normalize_answer(a) for a in task.answers}
        clash = [s for s in stale if normalize_answer(s) in gold]
        if clash:
            raise bad(f"stale answer(s) {clash} are also gold answers")
    return task


def write_jsonl(path: Path | str, rows: Iterable[Task | dict]) -> int:
    """Write tasks (or plain dicts: gate rows, episodes) one per line. Returns the count.

    Written to ``<name>.part`` and renamed, so a build that dies half way never leaves a
    file that looks complete.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    n = 0
    try:
        with part.open("w", encoding="utf-8") as f:
            for row in rows:
                obj = row.to_json() if isinstance(row, Task) else row
                f.write(json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n")
                n += 1
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)
    return n


def iter_jsonl(path: Path | str) -> Iterator[dict]:
    with Path(path).open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{n}: not valid JSON: {exc}") from None


def read_jsonl(path: Path | str, validate: bool = True) -> list[Task]:
    """Read a task file. Every task is validated unless ``validate=False``."""
    out = []
    for obj in iter_jsonl(path):
        task = Task.from_json(obj)
        out.append(validate_task(task) if validate else task)
    return out


# ----- scoring: one implementation, used by every evaluator ------------------------------------

_PUNCT = frozenset(string.punctuation) | frozenset("‘’“”–—…")
_ARTICLES_RE = re.compile(r"\b(a|an|the)\b")


def normalize_answer(text: str) -> str:
    """SQuAD's normalisation: lower-case, delete punctuation, drop articles, squeeze spaces.

    This is the official ``evaluate-v2.0.py`` function, so a number scored here compares
    with a published one. Punctuation is *deleted*, not replaced by a space ("U.S." becomes
    "us", "don't" becomes "dont"), which is what the official script does and what
    ``jepa.stream.normalise`` does not. The one addition is typographic quotes and dashes,
    which a language model emits and ``string.punctuation`` does not list.
    """
    text = "".join(ch for ch in text.lower() if ch not in _PUNCT)
    return " ".join(_ARTICLES_RE.sub(" ", text).split())


_LEADIN = r"(?:(?:sorry|hmm+|um+|uh+|well|oh|honestly|actually|unfortunately|im afraid|i am afraid|im sorry|i am sorry)\s+)*"
_ABSTAIN_RE = re.compile(
    "^" + _LEADIN + r"(?:but\s+)?(?:"
    r"i (?:really |honestly |just |still )?(?:dont|do not|didnt|did not) (?:really |actually )?know"
    r"|i (?:dont|do not) (?:have|recall|remember)\b"
    r"|i (?:cant|cannot|can not|couldnt|could not) (?:say|tell|answer|recall|remember|find)"
    r"|i (?:have|ve|got) no (?:idea|clue|record|information|info|way)"
    r"|ive no (?:idea|clue|record|information)"
    r"|(?:im|i am) not (?:sure|certain|aware)"
    # Bare forms count only as the whole prediction: "Unknown Mortal Orchestra" is a band
    # and "No Idea" could be a film, and both are answers.
    r"|(?:no idea|no clue|not sure|unknown|unsure|idk|dunno|i dunno|unanswerable|no answer|cannot answer|cant say|cant tell)"
    r"(?: sorry| really| at all| yet| to me)?$"
    r"|you (?:havent|have not|never|didnt|did not) (?:told|tell|mentioned|mention|said|say|shared|share)"
    r"|(?:that|this|it) (?:was|is|has|hasnt|wasnt) (?:not |never )?(?:been )?(?:mentioned|told|said|stated|something you)"
    r"|i (?:wasnt|was not|havent been|have not been|was never) told"
    r"|nobody (?:told|has told) me"
    r")"
)


def is_abstention(pred: str) -> bool:
    """Does ``pred`` say "I don't know"? Recognises the literal and its close variants.

    Anchored at the start (after fillers such as "sorry" or "hmm"), so "I don't know, maybe
    Lisbon" is an abstention and "Lisbon, I think" is an answer. **An empty string is not an
    abstention.** SQuAD 2.0 scores the empty prediction as "no answer", but acceptance row
    A3 is that the system *says* it does not know, and a reader that emits end-of-text at
    once has said nothing; counting that would let a broken reader pass A3.
    """
    if not isinstance(pred, str):
        return False
    return bool(_ABSTAIN_RE.match(normalize_answer(pred)))


def _gold_abstains(answers: Sequence[str]) -> bool:
    return any(is_abstention(a) for a in answers)


def exact_match(pred: str, answers: Sequence[str]) -> float:
    """1.0 if ``pred`` equals any gold answer after normalisation, else 0.0.

    Abstention is scored as a class, not as a string: when the gold answer is "I don't know"
    any recognised abstention is right ("I do not know." would otherwise score 0 against
    "I don't know"), and when it is not, an abstention is wrong.
    """
    if not answers:
        raise ValueError("exact_match needs at least one gold answer")
    if _gold_abstains(answers):
        return float(is_abstention(pred))
    if is_abstention(pred):
        return 0.0
    p = normalize_answer(pred)
    return float(any(p == normalize_answer(a) for a in answers))


def _f1(pred_tokens: list[str], gold_tokens: list[str]) -> float:
    if not pred_tokens or not gold_tokens:
        return float(pred_tokens == gold_tokens)
    same = sum((Counter(pred_tokens) & Counter(gold_tokens)).values())
    if same == 0:
        return 0.0
    precision, recall = same / len(pred_tokens), same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def token_f1(pred: str, answers: Sequence[str]) -> float:
    """SQuAD token F1, the maximum over the gold answers. Abstention as in ``exact_match``:
    without that rule "I don't know" earns partial credit against any gold answer that
    happens to contain "I" or "know", and an answer earns it against the abstention."""
    if not answers:
        raise ValueError("token_f1 needs at least one gold answer")
    if _gold_abstains(answers):
        return float(is_abstention(pred))
    if is_abstention(pred):
        return 0.0
    p = normalize_answer(pred).split()
    return max(_f1(p, normalize_answer(a).split()) for a in answers)


def contains(pred: str, answers: Sequence[str]) -> float:
    """1.0 if a gold answer occurs whole-token inside ``pred`` after normalisation, else 0.0.

    **Row A14's scorer**, and it exists because the row asks for sentences (S1 of
    `docs/plan/a14-rubric.md`) while ``token_f1`` and ``exact_match`` score spans: against the
    gold "Ashenreach", "You live in Ashenreach now." is 0.33 F1 and 0 exact match however right
    it is. Measured on 2026-09-19, the text bridge reading the **gold told lines** -- its own
    ceiling, with no retrieval and no reconstruction in the way -- read 0.521 F1 and 0.138
    latest-value accuracy (`docs/log/mind-eval-bridge.md`), which is a fact about the instrument
    and not about the answerer: under a span scorer no sentence answerer can reach A1's 0.75.
    Containment is the standard read for a long-form answer -- the gold string has to be in the
    sentence and nothing is charged for the words around it.

    Matched at a whole-token boundary at **both** ends, so "9" does not match inside "1968" and
    "Ann" does not match inside "Anna": a bare substring rule makes every short gold answer a
    near-certain hit and would flatter the arm it scores. There is no length exception here
    (``_contains_norm``, which looks for an annotator's span inside a *source sentence*, has
    one); the prediction here is the answer itself and a sub-word hit in it is a false positive.

    Abstention stays a class, as in ``exact_match``: a recognised refusal scores 1.0 against a
    gold "I don't know" and 0.0 against anything else, so a refusal is never credited for the
    words it shares with an answer.

    It is deliberately one-sided -- a prediction naming two values contains both -- so the
    **stale-answer rule is a pair of calls and not this function's business**: an ``update``
    answer is stale when it contains the value the fact used to have and does *not* contain the
    one it has now, which is what makes "You lived in Veldhorst and now live in Almen." a right
    answer rather than a stale one.

    On a span answerer the two scorers agree wherever it emits the span alone (a span contains
    itself) and containment never reads below exact match, which is what lets the latent reader's
    arm be reported under it beside the bridge's.
    """
    if not answers:
        raise ValueError("contains needs at least one gold answer")
    if _gold_abstains(answers):
        return float(is_abstention(pred))
    if is_abstention(pred):
        return 0.0
    padded = f" {normalize_answer(pred)} "
    return float(any(gold and f" {gold} " in padded for gold in (normalize_answer(a) for a in answers)))


def bootstrap_ci(values: Sequence[float], n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float, float]:
    """``(mean, lo, hi)``: the percentile bootstrap interval over questions, 95% by default.

    Resampled in blocks so 2000 draws over tens of thousands of questions stay a few
    megabytes. One value gives a zero-width interval rather than an error, because a report
    with one question in a cell should say so with its ``n``, not crash.
    """
    x = np.asarray(list(values), dtype=np.float64)
    if x.size == 0:
        raise ValueError("bootstrap_ci needs at least one value")
    mean = float(x.mean())
    if x.size == 1 or n_boot <= 0:
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    block = max(1, min(n_boot, 2_000_000 // x.size))
    for start in range(0, n_boot, block):
        stop = min(n_boot, start + block)
        idx = rng.integers(0, x.size, size=(stop - start, x.size))
        means[start:stop] = x[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return mean, float(lo), float(hi)


# ----- fetchers -------------------------------------------------------------------------------

RAW_DIR = Path("data/mind/raw")
DOWNLOAD_TIMEOUT_S = 60  # seconds of silence, not total time: a stalled mirror must fail


class RawMissing(FileNotFoundError):
    """A raw file is absent and the caller asked not to download it (``offline=True``)."""


class FetchError(OSError):
    """Every URL for a raw file failed, or what arrived is not the file that was recorded."""


class LeakError(AssertionError):
    """A split shares what it must hold out. Raised by the builders, never downgraded to a warning."""


@dataclass(frozen=True)
class RawFile:
    name: str
    urls: tuple[str, ...]          # tried in order; the first is the canonical one
    sha256: str | None             # pinned where a download was verified; None = trust on first use
    approx_mb: int
    note: str = ""


_CMU = "http://curtis.ml.cmu.edu/datasets/hotpot/"
RAW_FILES: dict[str, RawFile] = {
    # Hashes pinned from downloads made on 2026-09-18 whose sizes matched the servers'
    # Content-Length (42,123,633 / 4,370,528 / 46,320,117) and, for HotpotQA dev, whose
    # item count is the published 7,405.
    "squad_train": RawFile("squad-train-v2.0.json", ("https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v2.0.json",),
                           "68dcfbb971bd3e96d5b46c7177b16c1a4e7d4bdef19fb204502738552dede002", 42),
    "squad_dev": RawFile("squad-dev-v2.0.json", ("https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json",),
                         "80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8", 4),
    # 2026-09-18: curtis.ml.cmu.edu is HTTP-only and drops every packet from the VPS's network
    # while answering from others, so it is "unreachable from here", not dead. The Internet
    # Archive snapshot of the dev file is complete (46,320,117 bytes, the origin's own
    # Content-Length). Its snapshot of the *train* file is truncated at 5 MB of 566 MB and is
    # deliberately not listed: it would download cleanly and fail to parse.
    "hotpot_dev": RawFile(
        "hotpot_dev_distractor_v1.json",
        (_CMU + "hotpot_dev_distractor_v1.json",
         "https://web.archive.org/web/20250512032701id_/http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json"),
        "4e9ecb5c8d3b719f624d66b60f8d56bf227f03914f5f0753d6fa1b359d7104ea", 45),
    "hotpot_train": RawFile(
        "hotpot_train_v1.1.json", (_CMU + "hotpot_train_v1.1.json",), None, 570,
        "laptop only. No raw-JSON mirror exists: the official Hugging Face copy (hotpotqa/hotpot_qa) is parquet, "
        "which the standard library cannot read. If the CMU host is unreachable, place the file by hand."),
}


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sidecar(path: Path) -> Path:
    return path.with_name(path.name + ".meta.json")


def _record(path: Path, url: str | None, pinned: str | None) -> dict:
    digest, size = sha256_file(path), path.stat().st_size
    if pinned and digest != pinned:
        raise FetchError(f"{path}: sha256 {digest} is not the pinned {pinned} ({size} bytes). "
                         f"The file is truncated or is not the dataset; delete it and fetch again.")
    meta = {"file": path.name, "url": url, "sha256": digest, "bytes": size}
    _sidecar(path).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def _verify(path: Path, pinned: str | None) -> dict:
    """Check a cached file against its sidecar; write the sidecar if the file was placed by hand."""
    side = _sidecar(path)
    if not side.is_file():
        return _record(path, None, pinned)
    meta = json.loads(side.read_text(encoding="utf-8"))
    size = path.stat().st_size
    if size != meta.get("bytes"):
        raise FetchError(f"{path} is {size} bytes but {side.name} recorded {meta.get('bytes')}: "
                         f"the cached file changed. Delete both to fetch again.")
    digest = sha256_file(path)
    if digest != meta.get("sha256") or (pinned and digest != pinned):
        raise FetchError(f"{path}: sha256 {digest} does not match the recorded {meta.get('sha256')}"
                         f"{' or the pinned ' + pinned if pinned else ''}. Delete it and {side.name} to fetch again.")
    return meta


def fetch_raw(key: str, root: Path | str = RAW_DIR, offline: bool = False, url: str | None = None) -> Path:
    """The local path of one raw dataset file, downloading it on first use.

    Cached under ``root``. The first download writes ``<file>.meta.json`` with the URL, the
    sha256 and the byte size, and every later call verifies the file against it (and against
    the pinned hash where there is one), so a truncated or swapped cache fails here and not
    as a JSON error inside a builder. ``url`` overrides the list (``file://`` works, which is
    how the tests run without a network). With ``offline=True`` nothing is downloaded and a
    missing file raises ``RawMissing``, which the build script turns into "source skipped".
    """
    if key not in RAW_FILES:
        raise KeyError(f"unknown raw file {key!r}; known: {sorted(RAW_FILES)}")
    spec = RAW_FILES[key]
    path = Path(root) / spec.name
    if path.is_file():
        _verify(path, spec.sha256)
        return path
    if offline:
        raise RawMissing(f"{path} is absent and offline=True. Expected {spec.name} (~{spec.approx_mb} MB) from {spec.urls[0]}")
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    errors = []
    for candidate in ((url,) if url else spec.urls):
        try:
            with urllib.request.urlopen(candidate, timeout=DOWNLOAD_TIMEOUT_S) as src, part.open("wb") as dst:
                expected = src.headers.get("Content-Length") if hasattr(src, "headers") else None
                shutil.copyfileobj(src, dst, 1 << 20)
            got = part.stat().st_size
            if expected is not None and str(expected).isdigit() and int(expected) != got:
                raise FetchError(f"got {got} bytes of the {expected} the server announced")
            part.replace(path)
            _record(path, candidate, spec.sha256)
            return path
        except (urllib.error.URLError, OSError, ValueError) as exc:
            errors.append(f"  {candidate}: {type(exc).__name__}: {exc}")
            path.unlink(missing_ok=True)
        finally:
            part.unlink(missing_ok=True)
    note = f"\n{spec.note}" if spec.note else ""
    raise FetchError(f"could not fetch {spec.name} (~{spec.approx_mb} MB). Tried:\n" + "\n".join(errors)
                     + f"\nIf this machine is offline, copy the file to {path} by hand; it is verified and recorded on next use.{note}")


def iter_json_array(path: Path | str, chunk_bytes: int = 1 << 22) -> Iterator[dict]:
    """Yield the elements of a top-level JSON array without holding the file in memory.

    HotpotQA's training file is 566 MB of one array; ``json.load`` turns that into several
    gigabytes of Python objects, which this project's VPS does not have and its laptop
    should not spend. Elements are decoded one at a time from a sliding text buffer. A
    truncated file raises instead of ending quietly.
    """
    decoder = json.JSONDecoder()
    with Path(path).open(encoding="utf-8") as f:
        buf, pos, started, eof = "", 0, False, False
        while True:
            while True:  # skip whitespace and the separators between elements
                while pos < len(buf) and buf[pos] in " \t\r\n,":
                    pos += 1
                if pos < len(buf) or eof:
                    break
                more = f.read(chunk_bytes)
                eof = not more
                buf, pos = buf[pos:] + more, 0
            if pos >= len(buf):
                if started:
                    raise ValueError(f"{path}: the JSON array is not closed (truncated file?)")
                return
            if not started:
                if buf[pos] != "[":
                    raise ValueError(f"{path}: expected a top-level JSON array, found {buf[pos]!r}")
                started, pos = True, pos + 1
                continue
            if buf[pos] == "]":
                return
            while True:
                try:
                    obj, end = decoder.raw_decode(buf, pos)
                    break
                except json.JSONDecodeError:
                    if eof:
                        raise ValueError(f"{path}: truncated or malformed JSON near character {pos} of the current buffer") from None
                    more = f.read(chunk_bytes)
                    eof = not more
                    buf, pos = buf[pos:] + more, 0
            yield obj
            pos = end


BABI_TASKS = {"qa1": "qa1_single-supporting-fact", "qa2": "qa2_two-supporting-facts"}


def babi_tarball(root: Path | str | None = None, offline: bool = False) -> Path:
    """The verified bAbI tarball, through ``jepa.benchmarks.babi.fetch``.

    That fetcher extracts only the qa1 files but keeps the tarball, and qa2 is read straight
    out of it here. An existing ``data/babi/babi.tar.gz`` is reused; otherwise the existing
    fetcher downloads it (and checks its pinned sha256) into ``root``.
    """
    from ..benchmarks import babi

    roots = [Path(root)] if root is not None else [babi.DATA_DIR, RAW_DIR / "babi"]
    for r in roots:
        tar = r / "babi.tar.gz"
        if tar.is_file():
            digest = sha256_file(tar)
            if digest != babi.BABI_SHA256:
                raise FetchError(f"{tar}: sha256 {digest} is not bAbI's pinned {babi.BABI_SHA256}; delete it to fetch again")
            return tar
    if offline:
        raise RawMissing(f"no babi.tar.gz under {[str(r) for r in roots]} and offline=True ({babi.BABI_URL})")
    target = roots[-1]
    if all((target / name).is_file() for name in babi.QA1_FILES):
        # babi.fetch returns early when the four qa1 files exist, tarball or not.
        raise FetchError(f"{target} holds the extracted qa1 files but no babi.tar.gz, so the existing fetcher will not "
                         f"download again; remove {target / 'tasks_1-20_v1-2'} or restore the tarball")
    try:
        babi.fetch(root=target)
    except (urllib.error.URLError, OSError) as exc:
        raise FetchError(f"could not fetch bAbI from {babi.BABI_URL}: {type(exc).__name__}: {exc}") from exc
    return target / "babi.tar.gz"


def load_babi_stories(task: str, split: str, size: str = "10k", tarball: Path | str | None = None, offline: bool = False) -> list:
    """Parsed stories (``jepa.benchmarks.babi.parse``) of one bAbI task file, read from the tarball."""
    from ..benchmarks import babi

    if task not in BABI_TASKS:
        raise ValueError(f"task must be one of {sorted(BABI_TASKS)}, got {task!r}")
    if split not in ("train", "test"):
        raise ValueError(f"bAbI has 'train' and 'test' files, got {split!r}")
    folder = {"1k": "en", "10k": "en-10k"}.get(size)
    if folder is None:
        raise ValueError(f"size must be '1k' or '10k', got {size!r}")
    member = f"tasks_1-20_v1-2/{folder}/{BABI_TASKS[task]}_{split}.txt"
    tar_path = Path(tarball) if tarball is not None else babi_tarball(offline=offline)
    with tarfile.open(tar_path, "r:gz") as tar:
        for m in tar:
            name = m.name[2:] if m.name.startswith("./") else m.name
            if name == member and m.isfile():
                src = tar.extractfile(m)
                return babi.parse(src.read().decode("utf-8").splitlines())
    raise FetchError(f"{tar_path} has no member {member}")


# ----- sentence splitting, with character offsets ----------------------------------------------
#
# Rules were chosen from a survey of SQuAD's 19,035 training paragraphs (2026-09-18), not from
# a list of imaginable cases. What is actually there: "U.S." 442 times and "St." 363 times
# before a capital; single-capital initials by the hundred; a closing quote after the stop
# 1,174 times; "[note 1]" / "[citation needed]" 1,038 times; Wikipedia page references such
# as ".:31" 240 times; a newline in 61 paragraphs. Boundaries with no space after the stop
# occur 22 times, which is fewer than the false splits a rule for them would cause
# ("Ph.D", "example.com"), so there is no such rule.

_BOUNDARY = re.compile(
    r"(?P<term>[.!?…]+)"
    r"(?P<close>[\"'”’)\]]*)"
    r"(?P<note>(?:\[[^\[\]\n]{1,24}\]|:\d+(?:[–-]\d+)?)*)"
    r"(?P<ws>\s+)"
    r"(?=(?P<open>[\"'“‘(\[]*)(?P<next>\S))"
)
# Never the end of a sentence.
_ABBR_NEVER = frozenset(
    "mr mrs ms dr prof st ste mt ft gen col lt sgt capt cmdr adm gov sen rep rev hon pres fr "
    "vs v cf viz al approx dept univ assn bros messrs mme mlle ave blvd hwy e.g i.e".split())
# An abbreviation only when a number follows ("No. 5", "p. 31", "c. 1850", "Jan. 5").
_ABBR_BEFORE_DIGIT = frozenset(
    "no nos p pp c ca fig figs vol vols op ch sec art jan feb mar apr jun jul aug sep sept oct nov dec".split())
# May end a sentence: split only when the next word is a usual way to start one.
_ABBR_MAYBE = frozenset("jr sr inc ltd co corp etc esq plc".split())
_INITIALISM = re.compile(r"^(?:[A-Za-z]\.)+[A-Za-z]$")  # U.S  a.m  B.C  (final stop already removed)
_STARTERS = frozenset(
    "The A An In It He She They We I This That These Those There Here His Her Its Their Our My "
    "After Before During However But And Or So Yet As At By For From On Of To With Without Under Over "
    "One Two Three Four Five Some Many Most Much Several Few All Both Each Every Another Other Others "
    "When While Where Why How What Who Which Whether If Although Though Because Since Until Unless Once "
    "Following Later Earlier Today Now Then Thus Therefore Meanwhile Moreover Furthermore Instead Also "
    "According Despite Among Between Within Throughout Upon Such No Not Only Even Still Between Due "
    "Its Later Early By Following Subsequently Eventually Initially Originally Historically Traditionally".split())
_MAX_PAREN_HOLD = 300  # an unclosed "(" stops holding a split after this many characters


def _split_here(text: str, start: int, m: re.Match) -> bool:
    """``text`` is one line: ``sentence_spans`` has already split on newlines."""
    nxt = m.group("next")
    if not (nxt.isupper() or nxt.isdigit()):
        return False
    term = m.group("term")
    if "!" in term or "?" in term:
        return True
    # An unclosed parenthesis holds the sentence together: "(b. 1950 in Paris. d. 2000)".
    body = text[start:m.end("close")]
    open_at = body.rfind("(")
    if open_at >= 0 and body.count("(") > body.count(")") and len(body) - open_at < _MAX_PAREN_HOLD:
        return False
    if len(term) > 1 or term == "…":
        return True  # an ellipsis before a capital
    head = text[start:m.start("term")]
    words = head.split()
    if not words:
        return True
    token = words[-1].lstrip("\"'“‘([")
    low = token.lower()
    after = text[m.end("ws"):]
    next_word = re.match(r"[\"'“‘(\[]*([A-Za-z]+)", after)
    starts_sentence = bool(next_word and next_word.group(1) in _STARTERS)
    if low in _ABBR_NEVER:
        return False
    if low in _ABBR_BEFORE_DIGIT and nxt.isdigit() and (token[:1].isupper() or len(token) <= 2):
        return False
    if m.group("close") or m.group("note"):
        return True  # ." or .) or .[note 1] before a capital
    if low in _ABBR_MAYBE:
        return starts_sentence
    if _INITIALISM.match(token):
        return starts_sentence
    if len(token) == 1 and token.isupper():
        # An initial ("John F. Kennedy", "J. R. R. Tolkien") unless the word before it is
        # ordinary prose and a sentence plainly starts after it ("vitamin C. The body").
        before = words[-2] if len(words) > 1 else ""
        return bool(before) and before[:1].islower() and starts_sentence
    return True


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """Character spans ``(start, end)`` of the sentences of ``text``, in order.

    ``text[start:end]`` is the sentence with no surrounding whitespace and without any
    trailing footnote marker, so spans do not tile the string; they never overlap. Offsets
    are what let a SQuAD answer span be mapped to its sentence exactly.
    """
    spans: list[tuple[int, int]] = []
    for line in re.finditer(r"[^\n]+", text):  # a newline is a boundary whether or not a stop precedes it
        chunk, base, start = line.group(0), line.start(), 0
        for m in _BOUNDARY.finditer(chunk):
            if m.start() < start:
                continue
            if _split_here(chunk, start, m):
                spans.append((base + start, base + m.end("close")))
                start = m.end("ws")
        spans.append((base + start, base + len(chunk)))
    out: list[tuple[int, int]] = []
    for s, e in spans:
        chunk = text[s:e]
        s += len(chunk) - len(chunk.lstrip())
        e -= len(chunk) - len(chunk.rstrip())
        tail = re.search(r"(?:\[[^\[\]\n]{1,24}\]|:\d+(?:[–-]\d+)?)+$", text[s:e])
        if tail and tail.start() > 0 and text[s:e][tail.start() - 1] in ".!?\"'”’)":
            e = s + tail.start()
        if e <= s:
            continue
        if out and not any(ch.isalnum() for ch in text[s:e]):
            out[-1] = (out[-1][0], e)  # stray punctuation belongs to the sentence before it
            continue
        out.append((s, e))
    return out


def split_sentences(text: str) -> list[str]:
    return [text[s:e] for s, e in sentence_spans(text)]


def span_sentence(spans: Sequence[tuple[int, int]], start: int, end: int) -> int | None:
    """Index of the sentence that wholly contains ``[start, end)``; ``None`` when the span
    crosses a boundary or falls between sentences, which is the builder's cue to drop it."""
    for i, (s, e) in enumerate(spans):
        if s <= start and end <= e:
            return i
        if start < e:
            return None
    return None


# ----- shared builder helpers -------------------------------------------------------------------

_STOPWORDS = frozenset(
    "a an the of in on at to for from by with and or but is are was were be been being do does did "
    "has have had it its this that these those as which who whom whose what when where why how "
    "not no than then there their they he she his her him i you we our your my me us also into".split())


def _rng(*parts) -> random.Random:
    """A generator seeded by a string. ``random.seed(str)`` hashes with sha512, so the stream
    is the same in every process and on every machine, whatever PYTHONHASHSEED says."""
    return random.Random("|".join(str(p) for p in parts))


def content_tokens(text: str) -> list[str]:
    return [t for t in normalize_answer(text).split() if t not in _STOPWORDS]


def _overlap(question_tokens: set[str], sentence: str) -> int:
    return len(question_tokens & set(content_tokens(sentence)))


def _padded(sentence: str) -> str:
    return f" {normalize_answer(sentence)} "


def _contains_norm(padded: str, norm_answers: Iterable[str]) -> bool:
    """Whole-token match, or a plain substring for answers long enough not to fire by accident.
    Annotators select sub-word spans ("France" inside "France's"), which a whole-token rule
    alone would miss; a substring rule alone would let "10" exclude every "2010"."""
    return any(a and (f" {a} " in padded or (len(a) >= 5 and a in padded)) for a in norm_answers)


def _contains_answer(sentence: str, answers: Iterable[str]) -> bool:
    return _contains_norm(_padded(sentence), [normalize_answer(x) for x in answers])


def clean_title(title: str) -> str:
    return " ".join(urllib.parse.unquote(title).replace("_", " ").split())


def with_title(title: str, sentence: str, enabled: bool = True) -> str:
    """Wikipedia sentences lean on their article ("He was born in..."), and a memory entry has
    no article around it, so by default a fact carries its title."""
    return f"{title}: {sentence}" if enabled and title else sentence


def _usable(sentence: str, min_tokens: int, max_chars: int) -> bool:
    return len(sentence) <= max_chars and len(sentence.split()) >= min_tokens


def _limit(tasks: list[Task], limit: int | None, seed: int, tag: str) -> list[Task]:
    """At most ``limit`` tasks per split, chosen by a seeded shuffle so a small build is a
    sample of the full one and not its first articles."""
    if limit is None:
        return tasks
    out: list[Task] = []
    for split in SPLITS:
        part = [t for t in tasks if t.split == split]
        if len(part) > limit:
            _rng(seed, tag, "limit", split).shuffle(part)
            part = sorted(part[:limit], key=lambda t: t.id)
        out.extend(part)
    return out


# ----- SQuAD 2.0 ----------------------------------------------------------------------------------


def _squad_articles(doc: dict | None) -> list[dict]:
    return list((doc or {}).get("data") or [])


def build_squad(
    train_doc: dict | None,
    dev_doc: dict | None,
    seed: int = 0,
    n_distract: int = 3,
    title_prefix: bool = True,
    limit: int | None = None,
    min_fact_tokens: int = 4,
    max_fact_chars: int = 600,
) -> tuple[list[Task], dict]:
    """SQuAD 2.0 as sentence-memory tasks. Returns ``(tasks, stats)``.

    Each paragraph is split into sentences and an answer is located by its character offset.
    A question whose answer span crosses a sentence boundary is dropped (0.11% of the real
    training set, nearly all of them answers that really are two sentences). ``facts`` is
    the support sentence plus ``n_distract`` distractors: other sentences of the same
    paragraph first, which are the hard negatives, then sentences of other articles of the
    same split. Same-paragraph distractors are the ones most like the question half the
    time and random the other half (``meta.distractors``), because a retriever returns the
    former and a reader should not learn that everything beside the support is unrelated.
    A sentence that contains a gold answer is never a distractor, so ``support`` stays the
    only fact that answers.

    ``is_impossible`` questions become ``kind: "idk"`` over the paragraph's most
    question-similar sentences, with SQuAD's ``plausible_answers`` kept in ``meta`` as the
    tempting wrong answers. SQuAD has no public test set: official train is ``train``, and
    the official dev set is cut into ``dev`` and ``test`` **by article**.
    """
    stats: Counter = Counter()
    dev_articles = _squad_articles(dev_doc)
    order = list(range(len(dev_articles)))
    _rng(seed, "squad", "dev-articles").shuffle(order)
    dev_half = set(order[: (len(order) + 1) // 2])
    groups = {"train": _squad_articles(train_doc), "dev": [], "test": []}
    for i, art in enumerate(dev_articles):
        groups["dev" if i in dev_half else "test"].append(art)
    titles = {split: {clean_title(a.get("title", "")) for a in arts} for split, arts in groups.items()}

    tasks: list[Task] = []
    for split, articles in groups.items():
        # Every usable sentence of the split, for topping up short paragraphs from elsewhere.
        parsed, pool = [], []
        for ai, art in enumerate(articles):
            title = clean_title(art.get("title", ""))
            paras = []
            for para in art.get("paragraphs", []):
                ctx = para["context"]
                spans = sentence_spans(ctx)
                sents = [ctx[s:e] for s, e in spans]
                # Normalised once per sentence, not once per question: that was 80 s against 20.
                padded = [_padded(s) for s in sents]
                tokens = [set(p.split()) - _STOPWORDS for p in padded]
                paras.append((para, spans, sents, padded, tokens))
                pool.extend((ai, title, s) for s in sents if _usable(s, min_fact_tokens, max_fact_chars))
            parsed.append((title, paras))
        stats[f"sentences_{split}"] = len(pool)

        def top_up(rng: random.Random, ai: int, need: int, norm_golds: list[str], taken: set[str]) -> list[str]:
            out, tries = [], 0
            while len(out) < need and pool and tries < 50 * (need + 1):
                tries += 1
                aj, other_title, sent = pool[rng.randrange(len(pool))]
                fact = with_title(other_title, sent, title_prefix)
                # Checked on the fact as written: another article's title can hold the answer too
                # ("John, King of England: ..." for the gold answer "England").
                if aj == ai or fact in taken or (norm_golds and _contains_norm(_padded(fact), norm_golds)):
                    continue
                taken.add(fact)
                out.append(fact)
            return out

        for ai, (title, paras) in enumerate(parsed):
            title_padded = _padded(title)
            for para, spans, sents, padded, tokens in paras:
                usable = [i for i, s in enumerate(sents) if _usable(s, min_fact_tokens, max_fact_chars)]
                for qa in para.get("qas", []):
                    qid, question = str(qa["id"]), " ".join(qa["question"].split())
                    if not question:
                        stats["dropped_empty_question"] += 1
                        continue
                    rng = _rng(seed, "squad", qid)
                    q_tokens = set(content_tokens(question))
                    ranked = sorted(usable, key=lambda i: (-len(q_tokens & tokens[i]), i))
                    if qa.get("is_impossible"):
                        picked = ranked[: n_distract + 1]
                        facts = [with_title(title, sents[i], title_prefix) for i in picked]
                        facts += top_up(rng, ai, n_distract + 1 - len(facts), [], set(facts))
                        if not facts:
                            stats["dropped_no_facts"] += 1
                            continue
                        rng.shuffle(facts)
                        plausible = list(dict.fromkeys(a["text"].strip() for a in qa.get("plausible_answers", []) if a["text"].strip()))
                        tasks.append(Task(f"squad-{qid}", "squad", split, "idk", facts, [], question, [IDK],
                                          {"title": title, "qid": qid, "plausible_answers": plausible}))
                        continue
                    golds, votes, abstaining = [], [], 0
                    for ans in qa.get("answers", []):
                        text, start = ans["text"], ans["answer_start"]
                        if not text.strip():
                            continue
                        if is_abstention(text):
                            # "What is its origin?" -> "unknown". A right answer that reads as an
                            # abstention would blur what A3 measures, so it is not kept as gold.
                            abstaining += 1
                            continue
                        if para["context"][start:start + len(text)] != text:
                            stats["answer_offset_mismatch"] += 1
                            continue
                        golds.append(text.strip())
                        si = span_sentence(spans, start, start + len(text))
                        if si is not None:
                            votes.append(si)
                    golds = list(dict.fromkeys(golds))
                    if not golds:
                        stats["dropped_gold_is_abstention" if abstaining else "dropped_no_answer"] += 1
                        continue
                    if not votes:
                        stats["dropped_span_crosses_sentence"] += 1
                        continue
                    support = max(dict.fromkeys(votes), key=votes.count)  # majority; first wins a tie
                    if not _usable(sents[support], min_fact_tokens, max_fact_chars):
                        stats["dropped_unusable_support"] += 1
                        continue
                    norm_golds = [normalize_answer(g) for g in golds]
                    same = [i for i in usable if i != support and not _contains_norm(padded[i], norm_golds)]
                    mode = "similar" if rng.random() < 0.5 else "random"
                    if mode == "similar":
                        allowed = set(same)
                        chosen = [i for i in ranked if i in allowed][:n_distract]
                    else:
                        chosen = rng.sample(same, min(n_distract, len(same)))
                    support_fact = with_title(title, sents[support], title_prefix)
                    facts = [support_fact] + [with_title(title, sents[i], title_prefix) for i in chosen]
                    facts += top_up(rng, ai, n_distract + 1 - len(facts), norm_golds, set(facts))
                    rng.shuffle(facts)
                    meta = {"title": title, "qid": qid, "distractors": mode, "n_same_paragraph": len(chosen),
                            "answers_in_support": votes.count(support)}
                    if title_prefix and _contains_norm(title_padded, norm_golds):
                        # The answer is the article's own subject, so the prefix puts it in every
                        # fact. Flagged, not dropped: evaluators can slice on it.
                        meta["answer_in_title"] = True
                    tasks.append(Task(f"squad-{qid}", "squad", split, "single", facts, [facts.index(support_fact)], question, golds, meta))
    tasks = _limit(tasks, limit, seed, "squad")
    overlap = {f"{a}_{b}": sorted(titles[a] & titles[b]) for a, b in (("train", "dev"), ("train", "test"), ("dev", "test"))}
    report = {
        "articles": {s: len(groups[s]) for s in SPLITS},
        "title_overlap": {k: len(v) for k, v in overlap.items()},
        "titles_disjoint": not any(overlap.values()),
        "stats": dict(sorted(stats.items())),
    }
    if any(overlap.values()):
        raise LeakError(f"SQuAD article titles are shared between splits: { {k: v[:5] for k, v in overlap.items() if v} }")
    return tasks, report


# ----- HotpotQA (distractor setting) --------------------------------------------------------------


def _hotpot_eval_split(item_id: str) -> str:
    """dev or test by the parity of the id's sha256: stable under any seed, order or limit."""
    return "dev" if int(hashlib.sha256(item_id.encode("utf-8")).hexdigest(), 16) % 2 == 0 else "test"


def _hotpot_order(first: tuple[str, str], second: tuple[str, str], norm_answer: str, yes_no: bool) -> tuple[bool | None, str]:
    """Is ``first`` the bridge (the hop that does not hold the answer)? ``(None, ...)`` when the
    data does not say. On the real dev set the answer sits in exactly one of the two support
    sentences for 3,024 of 3,654 bridge items, and one sentence names the other's title for
    406 more; the remaining 224 keep the dataset's order and say so."""
    (title_a, sent_a), (title_b, sent_b) = first, second
    if not yes_no:
        in_a, in_b = (_contains_norm(_padded(s), [norm_answer]) for s in (sent_a, sent_b))
        if in_a != in_b:
            return in_b, "answer"
    a_names_b = normalize_answer(title_b.split(" (")[0]) in normalize_answer(sent_a)
    b_names_a = normalize_answer(title_a.split(" (")[0]) in normalize_answer(sent_b)
    if a_names_b != b_names_a:
        return a_names_b, "title"
    return None, "dataset"


def build_hotpot(
    train_items: Iterable[dict] | None,
    dev_items: Iterable[dict] | None,
    seed: int = 0,
    n_distract: int = 3,
    title_prefix: bool = True,
    limit: int | None = None,
    max_answer_tokens: int = 5,
    min_fact_tokens: int = 4,
    max_fact_chars: int = 600,
) -> tuple[list[Task], dict]:
    """HotpotQA as two-hop tasks. Returns ``(tasks, report)``.

    Kept: items with exactly two supporting sentences, from two different titles, whose
    answer is at most ``max_answer_tokens`` tokens (4,763 of the 7,405 dev items). ``facts``
    is the two supports plus one sentence from each of ``n_distract`` of the other provided
    paragraphs, which HotpotQA chose by similarity to the question and so are hard negatives
    already. ``support`` lists the bridge hop first when the data determines it
    (``meta.bridge_first``, ``meta.order_by``); comparison questions have no hop order.
    Both arguments are iterables so the 566 MB training file can be streamed
    (``iter_json_array``). Official train is ``train``; official dev is cut into ``dev`` and
    ``test`` by id hash.
    """
    stats: Counter = Counter()
    tasks: list[Task] = []
    seen_ids: dict[str, str] = {}
    questions: dict[str, set[str]] = {s: set() for s in SPLITS}
    for origin, items in (("train", train_items), ("dev", dev_items)):
        for item in items or ():
            stats[f"items_{origin}"] += 1
            item_id = str(item["_id"])
            split = "train" if origin == "train" else _hotpot_eval_split(item_id)
            if item_id in seen_ids:
                raise LeakError(f"HotpotQA id {item_id!r} appears in both {seen_ids[item_id]} and {split}")
            seen_ids[item_id] = split
            answer, question = " ".join(str(item["answer"]).split()), " ".join(item["question"].split())
            supports = item.get("supporting_facts") or []
            if len(supports) != 2:
                stats["dropped_not_two_supports"] += 1
                continue
            if supports[0][0] == supports[1][0]:
                stats["dropped_same_title"] += 1
                continue
            if not answer or not question or len(answer.split()) > max_answer_tokens:
                stats["dropped_long_or_empty_answer"] += 1
                continue
            if is_abstention(answer):
                stats["dropped_gold_is_abstention"] += 1
                continue
            context = {title: [" ".join(s.split()) for s in sents] for title, sents in item["context"]}
            try:
                pair = [(title, context[title][int(idx)]) for title, idx in supports]
            except (KeyError, IndexError):
                stats["dropped_support_not_in_context"] += 1
                continue
            if not all(_usable(s, min_fact_tokens, max_fact_chars) for _, s in pair):
                stats["dropped_unusable_support"] += 1  # the dataset's own splitter leaves fragments
                continue
            yes_no = normalize_answer(answer) in ("yes", "no")
            norm_answer = normalize_answer(answer)
            bridge_first, order_by = (None, "comparison") if item.get("type") == "comparison" else \
                _hotpot_order(pair[0], pair[1], norm_answer, yes_no)
            if bridge_first is False:
                pair.reverse()
            rng = _rng(seed, "hotpot", item_id)
            gold_titles = {t for t, _ in pair}
            others = [t for t in context if t not in gold_titles]
            rng.shuffle(others)
            support_facts = [with_title(t, s, title_prefix) for t, s in pair]
            facts = list(support_facts)
            for title in others:
                if len(facts) >= 2 + n_distract:
                    break
                sents = [s for s in context[title] if _usable(s, min_fact_tokens, max_fact_chars)]
                if not sents:
                    continue
                sent = sents[0] if rng.random() < 0.5 else rng.choice(sents)
                fact = with_title(title, sent, title_prefix)
                if fact in facts or (not yes_no and _contains_norm(_padded(fact), [norm_answer])):
                    continue
                facts.append(fact)
            rng.shuffle(facts)
            meta = {"type": item.get("type"), "level": item.get("level"), "qid": item_id,
                    "bridge_first": None if bridge_first is None else True, "order_by": order_by,
                    "titles": [t for t, _ in pair]}
            tasks.append(Task(f"hotpot-{item_id}", "hotpot", split, "twohop", facts,
                              [facts.index(f) for f in support_facts], question, [answer], meta))
            questions[split].add(normalize_answer(question))
    tasks = _limit(tasks, limit, seed, "hotpot")
    shared = {f"{a}_{b}": len(questions[a] & questions[b]) for a, b in (("train", "dev"), ("train", "test"), ("dev", "test"))}
    report = {"ids_disjoint": True, "n_ids": len(seen_ids), "question_text_shared": shared,
              "stats": dict(sorted(stats.items()))}
    return tasks, report


# ----- bAbI qa1 and qa2 -----------------------------------------------------------------------------

# The whole verb inventory of qa1 and qa2 (surveyed on the 10k training files, 2026-09-18).
# Movement always has "to the"; "left the milk" is a release, not a movement.
_BABI_MOVE = re.compile(r"^(\w+) (?:moved|went|went back|journeyed|travelled) to the (\w+)\.$")
_BABI_TAKE = re.compile(r"^(\w+) (?:got|took|picked up|grabbed) the (\w+)(?: there)?\.$")
_BABI_DROP = re.compile(r"^(\w+) (?:dropped|left|discarded|put down) the (\w+)(?: there)?\.$")
_BABI_QUESTION = re.compile(r"^Where is (?:the )?(\w+)\?$")


def babi_locations(statements: Sequence[str], entity: str) -> list[str]:
    """The distinct known locations ``entity`` (a person or an object) passes through, in order,
    ending with where it is now. An object is where its holder is, or where it was put down;
    a location nobody has stated yet is unknown and is not listed. Raises on a sentence that
    is none of the three verb families, so a parse that drifts from the data fails loudly."""
    person_at: dict[str, str] = {}
    holder: dict[str, str | None] = {}
    left_at: dict[str, str | None] = {}
    trail: list[str] = []

    def where(name: str) -> str | None:
        if name in holder or name in left_at:
            h = holder.get(name)
            return person_at.get(h) if h else left_at.get(name)
        return person_at.get(name)

    for text in statements:
        if m := _BABI_MOVE.match(text):
            person_at[m.group(1)] = m.group(2)
        elif m := _BABI_TAKE.match(text):
            holder[m.group(2)] = m.group(1)
        elif m := _BABI_DROP.match(text):
            left_at[m.group(2)] = person_at.get(m.group(1))
            holder[m.group(2)] = None
        else:
            raise ValueError(f"not a qa1/qa2 statement: {text!r}")
        now = where(entity)
        if now is not None and (not trail or trail[-1] != now):
            trail.append(now)
    return trail


def build_babi(
    stories: dict[tuple[str, str], list],
    seed: int = 0,
    max_facts: int = 12,
    limit: int | None = None,
) -> tuple[list[Task], dict]:
    """bAbI qa1 and qa2 as tasks. ``stories`` maps ``(task, "train"|"test")`` to the parsed
    stories of ``jepa.benchmarks.babi.parse`` (see ``load_babi_stories``).

    ``facts`` is the story so far, in time order, cut to its last ``max_facts`` statements
    with the supporting lines always kept (qa2's supports reach back as far as 36 lines).
    The kind is ``update`` when the asked entity's location changed *within the facts shown*
    and the superseded locations are ``meta.stale_answers``; it is judged on the facts and
    not on the whole story because a stale value the task never states cannot be what a
    wrong answer came from. Official train is ``train``; official test stories alternate
    between ``dev`` and ``test``, so the two never share a story. bAbI's four people, six
    rooms and three objects are the same everywhere: there is no entity hold-out to make,
    and the report says so rather than leaving a leak check that looks passed.
    """
    stats: Counter = Counter()
    tasks: list[Task] = []
    for (task, origin), story_list in sorted(stories.items()):
        for si, story in enumerate(story_list):
            split = "train" if origin == "train" else ("dev", "test")[si % 2]
            seen: list = []  # statement lines so far
            for line in story:
                if not line.is_question:
                    seen.append(line)
                    continue
                stats[f"questions_{task}"] += 1
                asked = _BABI_QUESTION.match(line.text.strip())
                if not asked:
                    raise ValueError(f"bAbI {task} story {si} line {line.index}: not a 'Where is' question: {line.text!r}")
                by_index = {ln.index: ln for ln in seen}
                missing = [i for i in line.support if i not in by_index]
                if missing:
                    raise ValueError(f"bAbI {task} story {si} line {line.index}: supporting line(s) {missing} are not earlier statements")
                full = babi_locations([ln.text for ln in seen], asked.group(1))
                if not full or full[-1] != line.answer:
                    raise ValueError(f"bAbI {task} story {si} line {line.index}: the story says {full[-1:] or None} "
                                     f"but the answer column says {line.answer!r}")
                needed = set(line.support)
                window = [ln for ln in seen[-max_facts:]]
                extra = [ln for ln in seen[:-max_facts] if ln.index in needed] if len(seen) > max_facts else []
                while extra and len(window) + len(extra) > max_facts:
                    drop = next((ln for ln in window if ln.index not in needed), None)
                    if drop is None:
                        break
                    window.remove(drop)
                shown = sorted(extra + window, key=lambda ln: ln.index)
                facts = [ln.text for ln in shown]
                trail = babi_locations(facts, asked.group(1))
                if not trail or trail[-1] != line.answer:
                    stats["dropped_window_changes_answer"] += 1
                    continue
                stale = list(dict.fromkeys(v for v in trail[:-1] if v != line.answer))
                meta = {"task": task, "story": si, "n_support": len(line.support), "story_lines": len(seen)}
                if stale:
                    meta["stale_answers"] = stale
                position = {ln.index: i for i, ln in enumerate(shown)}
                tasks.append(Task(f"babi-{task}-{origin}-{si}-{line.index}", "babi", split, "update" if stale else "single",
                                  facts, sorted(position[i] for i in line.support), line.text.strip(), [line.answer], meta))
    tasks = _limit(tasks, limit, seed, "babi")
    report = {"entities_held_out": False,
              "note": "bAbI's people, rooms and objects are the same in every file; splits differ by story only",
              "stats": dict(sorted(stats.items()))}
    return tasks, report


# ----- told facts: rendering --------------------------------------------------------------------------

_AN_EXCEPTIONS_A = ("uni", "use", "usa", "euro", "one", "ukulele", "uk ", "uz", "ug")  # vowel letter, consonant sound
_AN_EXCEPTIONS_AN = ("hour", "honest", "heir", "honor", "honour")                       # consonant letter, vowel sound
_AN_LETTERS = frozenset("AEFHILMNORSX")                                                 # "an MRI", "an HR manager"


def indefinite_article(phrase: str) -> str:
    """"a" or "an" for the phrase that follows, by sound where spelling misleads:
    "a university", "an hour", "an MRI technician", "a OnePlus 9", "an iPhone"."""
    word = phrase.strip().split()[0] if phrase.strip() else ""
    if not word:
        return "a"
    low = word.lower()
    if len(word) >= 2 and word.isupper() and word.isalpha():
        return "an" if word[0] in _AN_LETTERS else "a"
    if low.startswith(_AN_EXCEPTIONS_AN):
        return "an"
    if low.startswith(_AN_EXCEPTIONS_A):
        return "a"
    return "an" if low[0] in "aeiou" else "a"


def fold(text: str) -> str:
    """Lower-case, diacritics removed: the form in which two strings count as the same value."""
    decomposed = unicodedata.normalize("NFKD", text)
    return " ".join("".join(ch for ch in decomposed if not unicodedata.combining(ch)).lower().split())


def word_tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+(?:'[a-z]+)?", fold(text)))


@dataclass(frozen=True)
class Subject:
    """Who a fact is about, and the forms the templates need.

    ``kind`` is "speaker", "relation" (my sister, optionally named), "named" (Anna) or "pet".
    ``by_name`` renders a named relation by the name alone, which is how the second hop of a
    two-hop task is told ("Anna lives in Lisbon") after the bridge has said who Anna is.
    """

    kind: str
    relation: str | None = None
    name: str | None = None
    gender: str | None = None
    by_name: bool = False

    @property
    def key(self) -> str:
        """The identity of the subject whatever it is called: "my sister" and "my sister Anna"
        are one person."""
        if self.kind == "speaker":
            return "speaker"
        if self.kind == "named":
            return f"named:{self.name}"
        return f"{self.kind}:{self.relation}"

    @property
    def first_person(self) -> bool:
        return self.kind == "speaker"

    def forms(self) -> dict[str, str]:
        if self.kind == "speaker":
            return {"S": "I", "s": "I", "P": "My", "p": "my", "o": "me", "my": "my", "My": "My", "oo": "me",
                    "sp": "I", "Sp": "I"}
        if self.kind == "named" or self.by_name:
            if not self.name:
                raise ValueError(f"subject {self!r} needs a name to be referred to by it")
            upper = lower = self.name
        else:
            lower = f"my {self.relation}" + (f" {self.name}" if self.name else "")
            upper = "M" + lower[1:]
        back = "its" if self.kind == "pet" else {"f": "her", "m": "his"}.get(self.gender, "their")
        obj = "it" if self.kind == "pet" else {"f": "her", "m": "him"}.get(self.gender, "them")
        subj = "it" if self.kind == "pet" else {"f": "she", "m": "he"}.get(self.gender, "they")
        out = {"S": upper, "s": lower, "P": upper + "'s", "p": lower + "'s", "o": lower,
               "my": back, "My": back.capitalize(), "oo": obj, "sp": subj, "Sp": subj.capitalize()}
        if self.relation:
            out["r"], out["ar"] = self.relation, indefinite_article(self.relation)
        return out


_ALT_RE = re.compile(r"\[([^\[\]|]*)\|([^\[\]|]*)\]")
_SLOT_RE = re.compile(r"\{(\w+)\}")
_MID_SLOTS = {"S": "s", "P": "p", "My": "my", "V": "v", "A": "a", "Sp": "sp", "V2": "v2", "A2": "a2"}


def _cap(text: str) -> str:
    return text[:1].upper() + text[1:]


def render(template: str, subject: Subject, value: str = "", aux: str = "", mid: bool = False,
           extra: dict[str, str] | None = None) -> str:
    """Fill one template (syntax in ``told_bank``'s docstring).

    ``mid=True`` renders for the middle of a sentence, after a lead-in such as "By the way, ":
    sentence-initial slots take their mid-sentence forms and an initial literal word is
    lower-cased, except "I" and its contractions, which are never lower-case.

    ``extra`` carries the slots only the conversational layer uses -- ``v2`` (the second
    attribute's value, whose ``V2``/``a2``/``A2`` forms are derived here) and ``time``.
    """
    branch = 0 if subject.first_person else 1
    text = _ALT_RE.sub(lambda m: m.group(branch + 1), template)
    slots = subject.forms()
    slots.update({"v": value, "V": _cap(value), "x": aux})
    if value:
        slots["a"] = indefinite_article(value)
        slots["A"] = slots["a"].capitalize()
    if aux:
        slots["ax"] = indefinite_article(aux)
    if extra:
        slots.update(extra)
        second = extra.get("v2", "")
        if second:
            slots["V2"] = _cap(second)
            slots["a2"] = indefinite_article(second)
            slots["A2"] = slots["a2"].capitalize()

    def fill(m: re.Match) -> str:
        name = m.group(1)
        if mid and m.start() == 0:
            name = _MID_SLOTS.get(name, name)
        if name not in slots:
            raise KeyError(f"template {template!r} uses {{{name}}}, which {subject.kind!r} subjects do not have")
        return slots[name]

    starts_with_slot = text.startswith("{")
    out = _SLOT_RE.sub(fill, text)
    if mid and not starts_with_slot:
        first = out.split(" ", 1)[0]
        if first != "I" and not first.startswith("I'"):
            out = out[:1].lower() + out[1:]
    if "{" in out or "[" in out or "  " in out:
        raise ValueError(f"template {template!r} rendered badly: {out!r}")
    return out


_ONES = ("", "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth",
         "eleventh", "twelfth", "thirteenth", "fourteenth", "fifteenth", "sixteenth", "seventeenth",
         "eighteenth", "nineteenth")
_TENS = {20: ("twenty", "twentieth"), 30: ("thirty", "thirtieth"), 40: ("forty", "fortieth"),
         50: ("fifty", "fiftieth"), 60: ("sixty", "sixtieth")}


def ordinal(n: int) -> str:
    """3 -> "3rd", 11 -> "11th", 22 -> "22nd"."""
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def ordinal_word(n: int) -> str | None:
    """3 -> "third", 22 -> "twenty-second"; ``None`` above 69."""
    if 0 < n < 20:
        return _ONES[n]
    tens, ones = n - n % 10, n % 10
    if tens in _TENS:
        return _TENS[tens][1] if ones == 0 else f"{_TENS[tens][0]}-{_ONES[ones]}"
    return None


def answer_forms(attr: str, value: str, patterns: Sequence[str]) -> list[str]:
    """The acceptable ways to say ``value``, canonical first: "Lisbon", "in Lisbon"; "3rd",
    "third", "the 3rd floor"; "March 5th", "5 March". The scorer takes the best match, so a
    right answer in a different but correct form is not marked down."""
    article = indefinite_article(value)
    forms = [p.format(v=value, a=article) for p in patterns]
    if attr == "floor":
        n = int(re.match(r"\d+", value).group(0))
        word = ordinal_word(n)
        forms += [str(n), f"floor {n}"] + ([word, f"the {word} floor", f"{word} floor"] if word else [])
    elif attr == "birthday":
        month, day = value.split()
        n = int(re.match(r"\d+", day).group(0))
        forms += [f"{month} {n}", f"{n} {month}", f"{n}th of {month}".replace(f"{n}th", ordinal(n)),
                  f"the {ordinal(n)} of {month}", f"{ordinal(n)} {month}"]
    elif attr == "gym_day":
        singular = re.sub(r"days\b", "day", value)
        forms += [singular, f"every {singular}", f"on {singular}"]
    return list(dict.fromkeys(forms))


# ----- told facts: the world ----------------------------------------------------------------------------

TOLD_FRACTIONS = (0.70, 0.15, 0.15)           # train, dev, test share of every pool
TOLD_KIND_MIX = {"single": 0.40, "update": 0.25, "idk": 0.20, "twohop": 0.15}
# The share of the generator's draws that reach for the conversational layer: compound
# sentences, appositive names, narrative changes and chat question forms
# (`told_bank.CONVERSATIONAL`). 0.0 reproduces the pre-2026-09-19 corpus byte for byte.
TOLD_CONVERSATIONAL_FRAC = 0.35
# The template kinds of the conversational layer, beside "statements"/"questions"/"updates".
CONV_KINDS = ("conv_statements", "conv_questions", "conv_updates")
_TEMPLATE_TAGS = {"statements": "s", "questions": "q", "updates": "u",
                  "conv_statements": "cs", "conv_questions": "cq", "conv_updates": "cu"}
# Row A14 R4 (pre-registered 2026-09-29): the lexical change cues of
# `docs/research/22-memory-reader-interface.md` §2 -- 440 of dev's 495 new-version lines carry one
# and no old version does, so a reader trained on them never needed order. A *plain* change
# (``ToldWorld(plain_change_frac=...)``) is asserted to carry none of these. The doc names five
# ("wait, that's not right", "these days", "now", "switched", "moved") as examples; the list is
# widened to what the generator's change phrasings actually say (wrappers, "New favourite for",
# "Since then", "upgraded to", "relocated"), so that on the pinned dev episodes the ordinary
# changes carry one (`tests/test_r4.py` measures the share). "New" followed by a capital is a
# name ("New Zealand"), not a cue.
CHANGE_CUES = ("wait, that's not right", "these days", "now", "switched", "moved")
_CHANGE_CUE_RE = re.compile(
    r"(?<![\w-])(?:[Nn]ew(?! [A-Z])|(?i:wait|these days|now|switch\w*|mov(?:e|ed|es|ing)|actually|instead|used to"
    r"|no longer|any ?more|still|currently|lately|recently|since then|another|again|this time|chang\w*|upgrad\w*"
    r"|relocat\w*|went over to|better offer|turned|correct\w*|wrong|mistake|misspoke|scratch|fix that|ignore"
    r"|update\w*))(?![\w-])")


def change_cues(text: str) -> list[str]:
    """The change cues ``text`` carries (lower-cased), in order; [] for a plain sentence."""
    return [m.group(0).lower() for m in _CHANGE_CUE_RE.finditer(text)]


def is_plain_change(templates: Sequence[str]) -> bool:
    """Whether a change's template ids are a plain restatement's: one ``<attr>.s<i>`` statement
    template, no wrapper. No other change path writes that shape (updates are ``u``/``cu``, a
    corrected statement carries its ``corrections<i>`` wrapper too)."""
    return len(templates) == 1 and re.fullmatch(r"[a-z_]+\.s\d+", str(templates[0])) is not None
_INVENTABLE = frozenset({"names", "pet_names", "companies", "passwords"})
_GENERATED = frozenset({"passwords", "door_codes", "parking_spots"})
_MIN_PER_SPLIT = 5  # a three-version update plus a distinct distractor needs four values of one pool
# Asking the second when only the first was told is not cleanly "I don't know": a hometown
# invites a guess at the nationality. Such pairs are kept out of idk tasks.
_INFERABLE = frozenset({("hometown", "nationality"), ("city", "nationality"), ("nationality", "hometown"),
                        ("fav_food", "cuisine"), ("cuisine", "fav_food")})
# The speaker's pet is a subject of its own ("my dog is a Labrador") *and* an attribute of the
# speaker ("I have a Labrador"), so some pairs of pet facts say each other and may not stand
# beside a question about the other. Written out rather than inferred: a rule of the shape "any
# pet fact blocks any other attribute of that person" also blocked "where does my brother live"
# because he had been given a dog, and emptied a tenth of the episodes of their idk question.
_PET_FACTS = frozenset({"pet_name", "pet_species"})
_PET_REVEALS = frozenset({
    ("pet_name", "name"), ("name", "pet_name"),            # "I have a dog named Rex" / "my dog is called Rex"
    ("pet_name", "pet_species"), ("pet_species", "pet_name"),
    ("pet_species", "breed"), ("breed", "pet_species"),    # the species pool is breed-shaped
})
# How often each subject kind is drawn, written as repeats because ``new_subject`` picks
# uniformly: the speaker is who a user talks about most, third persons least.
_SUBJECT_MIX = ("speaker",) * 6 + ("relation",) * 3 + ("relation_named",) * 3 + ("named",) * 3 + ("pet", "pet_named")
_BRIDGE_MIX = ("relation_named",) * 4 + ("pet_named",)


@dataclass(eq=False)
class _Fact:
    """One told sentence with everything the task and episode writers need about it.

    ``eq=False`` on purpose: two facts are the same fact when they are the same object, and
    the builders look facts up by identity (``facts.index(support)``) while a value-equality
    dataclass would also follow ``parent`` into the chain behind it.
    """

    text: str
    subject: Subject
    attr: str
    value: str
    aux: str = ""
    templates: list[str] = field(default_factory=list)
    change: bool = False
    fid: str = ""
    supersedes: str | None = None
    parent: "_Fact | None" = None   # the fact this one changes, before ids are handed out
    # A conversational line states two attributes at once ("My dog is a whippet named Quillon").
    # It is *one* line and so one entry in ``facts``: the primary fact carries the text and
    # ``sibling`` holds the second, which shares its text and, in an episode, its ``fid``.
    sibling: "_Fact | None" = None
    family: str = ""                # the CONVERSATIONAL family that wrote the line, if any
    named: Subject | None = None    # the subject as the line names it ("my sister Ottoline")
    plain: bool = False             # a change told as a bare statement, no cue (row A14 R4)


class _Scene:
    """What one task or episode has already used, so that nothing in it is ambiguous: one person
    per relation, one person per name, and no value said twice (a wrong answer taken from the
    wrong fact must be a *different string* from the right one, or it cannot be told apart)."""

    def __init__(self) -> None:
        self.subjects: dict[str, Subject] = {}
        self.names: set[str] = set()
        self.values: set[str] = set()
        self.told: set[tuple[str, str]] = set()   # (subject key, attribute) stated so far
        self.pairs: list[tuple[Subject, str]] = []  # the same, in order, with the subject itself
        self.templates: list[str] = []
        self.aux: dict[tuple[str, str], str] = {}   # the species word of a pet_name, kept stable
        self.used_names: list[str] = []
        self.used_values: list[str] = []
        self.invented_strings: list[str] = []
        self.invented = False
        # The conversational layer's own bookkeeping: which families wrote a line here, and
        # every string a two-fact line carries. ``pair_values`` is a second, independent channel
        # into ``told_leak_report``: a compound line whose partner value came from another
        # split is caught there even though the line is one string.
        self.families: list[str] = []
        self.pair_values: list[str] = []
        # How many people the scene may introduce before it starts reusing them. A task has at
        # most six facts and wants them about few people; a hundred-fact episode that stopped at
        # five would say everything there is to say about each and leave nothing to not know.
        self.max_subjects = 5

    def add_subject(self, subject: Subject, invented: bool = False) -> None:
        self.subjects[subject.key] = subject
        if subject.name:
            self.names.add(fold(subject.name))
            self.values.add(fold(subject.name))   # a name is never also a value in the same scene
            self.used_names.append(subject.name)
            self.note_invented(subject.name, invented)

    def note_invented(self, text: str, invented: bool) -> None:
        if invented:
            self.invented = True
            self.invented_strings.append(text)

    def use_value(self, value: str, invented: bool = False, is_name: bool = False) -> None:
        if is_name:
            self.names.add(fold(value))
        self.values.add(fold(value))
        (self.used_names if is_name else self.used_values).append(value)
        self.note_invented(value, invented)

    def tell(self, subject: Subject, attr: str) -> None:
        if (subject.key, attr) not in self.told:
            self.pairs.append((subject, attr))
        self.told.add((subject.key, attr))


class ToldWorld:
    """The things a person tells an assistant, and what they later ask about them.

    **Hold-out.** Every string that can be a name or a value is assigned to one split by a
    hash of the seed and the string's folded form, so the same string lands in the same split
    in every pool it appears in ("Georgian" the nationality and "Georgian" the cuisine;
    "2014" the wedding year and "2014" the door code). Composed values are held out by their
    head ("Northwind" in "Northwind Logistics"), generated ones (passwords, door codes,
    invented words) by accepting only candidates whose hash falls in the wanted split, which
    makes evaluation strings disjoint from training strings by construction rather than by
    bookkeeping. Templates are partitioned per attribute: at least two statement and two
    question templates are reserved for test and one of each for dev. Closed classes are
    shared and the manifest says so: relation words, species words, fillers.

    ``leaky=True`` is the matched twin: same sizes, same generator, no hold-out. The project
    reports anything trained on a benchmark's own data as a disjoint/leaked pair
    (`CLAUDE.md`), so the twin is a switch and not a second code path.

    Names that are also a word of some value, template or noise line are dropped from the
    name pools at build time, which is what lets ``leak_report`` assert that no evaluation
    name occurs anywhere in the training text.
    """

    def __init__(self, seed: int = 0, leaky: bool = False, invented_frac: float = 0.15,
                 kind_mix: dict[str, float] | None = None,
                 conversational_frac: float = TOLD_CONVERSATIONAL_FRAC, plain_change_frac: float = 0.0,
                 line_labels: bool = False, bank_update_frac: float = 0.0) -> None:
        from . import told_bank as bank

        self.seed, self.leaky, self.invented_frac, self.bank = seed, leaky, invented_frac, bank
        # Row A14 R5: record who and what each told line and each question is about
        # (``meta.line_labels`` / ``meta.question_labels``, `ToldWorld.episode`). Bookkeeping
        # only -- no random number is drawn for it -- so lines and questions are the same with
        # it on, and with it off (the default) every episode is serialised as it was.
        self.line_labels = bool(line_labels)
        if not 0.0 <= plain_change_frac <= 1.0:
            raise ValueError(f"plain_change_frac must be in [0, 1], got {plain_change_frac}")
        # Row A14 R4: the share of changes told by `statement` as a bare statement of the new
        # value -- no wrapper, no update template, no doc-22 cue -- so that only order can say
        # which version is newer. Train split only (refused elsewhere, in `statement`), and read
        # before any random number is drawn, so at 0.0 every build is the one it was.
        self.plain_frac = float(plain_change_frac)
        if not 0.0 <= bank_update_frac <= 1.0:
            raise ValueError(f"bank_update_frac must be in [0, 1], got {bank_update_frac}")
        # Row A14 R7a: the share of one-sentence cued changes rewritten in `r7_bank`'s train-only
        # wording (`_bank_change`). Train split only (refused elsewhere, in `statement`); decided
        # by a generator of its own seeded by the line, *after* the ordinary change is drawn, so
        # every other line of every episode is the one it was, and at 0.0 nothing is drawn.
        self.bank_frac = float(bank_update_frac)
        self.kind_mix = dict(kind_mix or TOLD_KIND_MIX)
        unknown = set(self.kind_mix) - set(KINDS)
        if unknown or not any(w > 0 for w in self.kind_mix.values()):
            raise ValueError(f"kind_mix must weight some of {KINDS}; got {self.kind_mix}")
        if not 0.0 <= conversational_frac <= 1.0:
            raise ValueError(f"conversational_frac must be in [0, 1], got {conversational_frac}")
        # Every read of the conversational layer is guarded by this being non-zero *before* any
        # random number is drawn, so at 0.0 the generator's stream is the one it had before the
        # layer existed and the corpus is identical.
        self.conv_frac = float(conversational_frac)
        self.families: list[dict] = list(bank.CONVERSATIONAL) if self.conv_frac else []
        self.attributes: dict[str, dict] = bank.ATTRIBUTES
        self.gender = {n: "f" for n in bank.FEMALE_NAMES} | {n: "m" for n in bank.MALE_NAMES}
        self._forced: dict[str, str] = {}
        self._split_cache: dict[str, str] = {}
        self._build_pools()
        self._build_templates()
        self._build_noise()
        self.check_pools()

    # ----- the partition ---------------------------------------------------------------------------

    def _u(self, text: str) -> float:
        digest = hashlib.sha256(f"{self.seed}|{fold(text)}".encode("utf-8")).digest()
        return int.from_bytes(digest[:8], "big") / 2**64

    def split_of(self, text: str) -> str:
        """The split a string belongs to. In a leaky world every string belongs everywhere and
        this still answers, so callers that *generate* values ignore it when ``leaky``."""
        key = fold(text)
        if key in self._forced:
            return self._forced[key]
        hit = self._split_cache.get(key)
        if hit is None:
            u = self._u(key)
            hit = "train" if u < TOLD_FRACTIONS[0] else "dev" if u < TOLD_FRACTIONS[0] + TOLD_FRACTIONS[1] else "test"
            self._split_cache[key] = hit
        return hit

    def _head(self, pool: str, value: str) -> str:
        """What a value is held out by: its head for composed names, the whole string otherwise."""
        return self._heads[pool][value] if pool in self._heads else value

    def _build_pools(self) -> None:
        b = self.bank
        listed: dict[str, list[str]] = {
            "cities": b.CITIES, "countries": b.COUNTRIES, "nationalities": b.NATIONALITIES, "jobs": b.JOBS,
            "majors": b.MAJORS, "languages": b.LANGUAGES, "foods": b.FOODS, "colours": b.COLOURS, "bands": b.BANDS,
            "films": b.FILMS, "books": b.BOOKS, "sports": b.SPORTS, "teams": b.TEAMS, "drinks": b.DRINKS,
            "cuisines": b.CUISINES, "hobbies": b.HOBBIES, "instruments": b.INSTRUMENTS, "pet_species": b.PET_SPECIES,
            "breeds": b.BREEDS, "cars": b.CARS, "allergies": b.ALLERGIES, "phones": b.PHONES,
            "pet_toys": b.PET_TOYS, "pet_treats": b.PET_TREATS,
        }
        self._heads: dict[str, dict[str, str]] = {"companies": {}, "schools": {}}
        for head in b.COMPANY_HEADS:
            for tail in b.COMPANY_TAILS:
                self._heads["companies"][f"{head} {tail}"] = head
        for head in b.SCHOOL_HEADS:
            for form in b.SCHOOL_FORMS:
                self._heads["schools"][form.format(h=head)] = head
        listed["companies"], listed["schools"] = list(self._heads["companies"]), list(self._heads["schools"])
        coffees = []
        for mod in dict.fromkeys(b.COFFEE_MODIFIERS):
            for milk in dict.fromkeys(b.COFFEE_MILKS):
                for base in b.COFFEE_BASES:
                    for extra in dict.fromkeys(b.COFFEE_EXTRAS):
                        coffees.append(" ".join(p for p in (mod, milk, base, extra) if p))
        listed["coffees"] = coffees
        listed["birthdays"] = [f"{m} {ordinal(d)}" for m, days in zip(b.MONTHS, b.MONTH_DAYS) for d in range(1, days + 1)]
        listed["ages"] = [str(n) for n in range(18, 96)]
        listed["pet_ages"] = [str(n) for n in range(1, 20)]
        listed["shoe_sizes"] = [f"{n}{h}" for n in range(35, 49) for h in ("", ".5")] + [f"{n}{h}" for n in range(4, 14) for h in ("", ".5")]
        listed["floors"] = [ordinal(n) for n in range(1, 70)]  # ordinal_word covers up to 69
        listed["years"] = [str(y) for y in range(1960, 2026)]
        days = b.WEEKDAYS
        listed["gym_days"] = (list(days)
                              + [f"{a} and {c}" for i, a in enumerate(days) for c in days[i + 1:]]
                              + [f"{a}, {c} and {e}" for i, a in enumerate(days) for j, c in enumerate(days[i + 1:], i + 1) for e in days[j + 1:]])

        # Names: drop any that is also a word somewhere else, so a held-out name can be
        # asserted absent from every training sentence, not merely from the training names.
        other_words: set[str] = set()
        for values in listed.values():
            for v in values:
                other_words |= word_tokens(v)
        for spec in self.attributes.values():
            for k in ("statements", "questions", "updates"):
                for t in spec.get(k, []):
                    other_words |= word_tokens(_SLOT_RE.sub(" ", t))
        if self.conv_frac:
            # Only when the layer is on, so the name screen -- and with it the whole world --
            # is unchanged at frac 0.
            for spec in self.attributes.values():
                for k in CONV_KINDS:
                    for t in spec.get(k, []):
                        other_words |= word_tokens(_SLOT_RE.sub(" ", t))
            for family in self.families:
                for t in self._family_templates_of(family):
                    other_words |= word_tokens(_SLOT_RE.sub(" ", t))
            for t in b.TIME_PHRASES:
                other_words |= word_tokens(t)
        for line in self._all_noise_text():
            other_words |= word_tokens(line)
        for rel, _ in b.RELATIONS:
            other_words |= word_tokens(rel)
        for extra in (b.PET_RELATIONS, b.PET_KINDS, b.CORRECTIONS, b.STATEMENT_LEADINS, b.QUESTION_LEADINS, b.PASSWORD_WORDS):
            for t in extra:
                other_words |= word_tokens(t)
        self.known_words = other_words

        def screened(names: Iterable[str]) -> list[str]:
            return [n for n in dict.fromkeys(names) if not (word_tokens(n) & other_words)]

        people = screened(list(b.FEMALE_NAMES) + list(b.MALE_NAMES))
        pets = screened(b.PET_NAMES)
        self.names_dropped = {"names": len(set(b.FEMALE_NAMES) | set(b.MALE_NAMES)) - len(people),
                              "pet_names": len(set(b.PET_NAMES)) - len(pets)}
        listed["names"], listed["pet_names"] = people, pets
        self.known_words |= {w for n in people + pets for w in word_tokens(n)}

        self.pool_values = {pool: list(dict.fromkeys(values)) for pool, values in listed.items()}
        self.pools: dict[str, dict[str, list[str]]] = {}
        in_pools = Counter(head for _, head in {(pool, fold(self._head(pool, v)))
                                                for pool, values in self.pool_values.items() for v in values})
        for pool in sorted(self.pool_values):
            values = self.pool_values[pool]
            if self.leaky:
                self.pools[pool] = {s: values for s in SPLITS}
                continue
            # A thin split is topped up from train by the strings nearest the boundary that no
            # other pool shares, so a promotion can never move a string in a second pool.
            heads = list(dict.fromkeys(self._head(pool, v) for v in values))
            for split in ("test", "dev"):
                have = [h for h in heads if self.split_of(h) == split]
                if len(have) < _MIN_PER_SPLIT:
                    spare = sorted((h for h in heads if self.split_of(h) == "train" and in_pools[fold(h)] == 1),
                                   key=self._u, reverse=True)
                    for h in spare[: _MIN_PER_SPLIT - len(have)]:
                        self._forced[fold(h)] = split
            self.pools[pool] = {s: [v for v in values if self.split_of(self._head(pool, v)) == s] for s in SPLITS}
        # Folded once here rather than per draw: ``draw_value`` runs a few times per task and
        # ``fold`` normalises unicode, which at 60k tasks was most of the build.
        self._folded = {pool: {s: [fold(v) for v in parts[s]] for s in SPLITS} for pool, parts in self.pools.items()}
        # The same partition, cut by gender, so "my aunt" is not called Jamal.
        self._by_gender = {g: {s: [v for v in self.pools["names"][s] if self.gender.get(v) == g] for s in SPLITS}
                           for g in ("f", "m")}
        self._by_gender_folded = {g: {s: [fold(v) for v in parts[s]] for s in SPLITS}
                                  for g, parts in self._by_gender.items()}
        self.relations = list(b.RELATIONS)
        self.pet_relations = list(b.PET_RELATIONS)

    @staticmethod
    def _family_templates_of(family: dict) -> list[str]:
        """Every template string of one conversational family, statements and questions alike."""
        out = list(family.get("statements", [])) + list(family.get("updates", []))
        for templates in family.get("questions", {}).values():
            out += list(templates)
        return out

    def _all_noise_text(self) -> list[str]:
        b = self.bank
        return [line for lines in b.NOISE_FIXED.values() for line in lines] + list(b.NOISE_TASKS) + \
               [c.replace("{t}", " ").replace("{T}", " ") for c in b.NOISE_CARRIERS] + list(b.NOISE_PREFIXES) + list(b.NOISE_SUFFIXES)

    def _partition(self, items: Sequence[str], tag: str, n_test: int, n_dev: int) -> dict[str, list[int]]:
        """Indices of ``items`` per split, by a seeded shuffle: exact counts, unlike the hash."""
        order = list(range(len(items)))
        if self.leaky:
            return {s: order for s in SPLITS}
        _rng(self.seed, "templates", tag).shuffle(order)
        return {"test": sorted(order[:n_test]), "dev": sorted(order[n_test:n_test + n_dev]), "train": sorted(order[n_test + n_dev:])}

    def _split_templates(self, items: Sequence[str], tag: str) -> dict[str, list[int]]:
        """The standard hold-out of a template list: two for test, one for dev, the rest train."""
        return self._partition(items, tag, max(2, round(0.2 * len(items))), max(1, round(0.1 * len(items))))

    def _build_templates(self) -> None:
        self.templates: dict[str, dict[str, dict[str, list[int]]]] = {}
        for attr, spec in self.attributes.items():
            self.templates[attr] = {}
            for kind in ("statements", "questions", "updates"):
                items = spec.get(kind, [])
                if not items:
                    continue
                if kind == "updates":
                    n_test, n_dev = (2 if len(items) >= 6 else 1), 1
                else:
                    n_test, n_dev = max(2, round(0.2 * len(items))), max(1, round(0.1 * len(items)))
                self.templates[attr][kind] = self._partition(items, f"{attr}.{kind}", n_test, n_dev)
            if self.conv_frac:
                for kind in CONV_KINDS:
                    items = spec.get(kind, [])
                    if items:
                        self.templates[attr][kind] = self._split_templates(items, f"{attr}.{kind}")
        # The families: statements, their narrative changes and their cross questions are each
        # held out on their own, so a test line and a test question share neither frame with a
        # training one.
        self.family_templates: dict[str, dict] = {}
        self.family_items: dict[str, dict] = {}
        self._family_by_name = {f["name"]: f for f in self.families}
        for family in self.families:
            name = family["name"]
            items: dict = {"statements": list(family["statements"])}
            if family.get("updates"):
                items["updates"] = list(family["updates"])
            for position, templates in family.get("questions", {}).items():
                items[f"questions{position}"] = list(templates)
            self.family_items[name] = items
            self.family_templates[name] = {kind: self._split_templates(rows, f"family.{name}.{kind}")
                                           for kind, rows in items.items()}
        b = self.bank
        self.wrappers = {
            "corrections": self._partition(b.CORRECTIONS, "corrections", 2, 1),
            "statement_leadins": self._partition(b.STATEMENT_LEADINS, "statement_leadins", 4, 2),
            "question_leadins": self._partition(b.QUESTION_LEADINS, "question_leadins", 3, 2),
        }

    def _build_noise(self) -> None:
        b = self.bank
        fixed = [(cat, line) for cat, lines in b.NOISE_FIXED.items() for line in lines]
        if self.leaky:
            self.noise = {s: {"fixed": fixed, "carriers": list(b.NOISE_CARRIERS), "tasks": list(b.NOISE_TASKS)} for s in SPLITS}
            return
        carriers = self._partition(b.NOISE_CARRIERS, "noise.carriers", 5, 3)
        tasks = self._partition(b.NOISE_TASKS, "noise.tasks", 14, 10)
        self.noise = {}
        for s in SPLITS:
            self.noise[s] = {"fixed": [(c, line) for c, line in fixed if self.split_of("noise:" + line) == s],
                             "carriers": [b.NOISE_CARRIERS[i] for i in carriers[s]],
                             "tasks": [b.NOISE_TASKS[i] for i in tasks[s]]}

    def check_pools(self) -> dict:
        """Assert the pool-level hold-out and return the counts it was computed from."""
        report: dict = {"leaky": self.leaky, "pools": {}, "names_dropped_by_screen": self.names_dropped,
                        "forced_into_thin_splits": len(self._forced),
                        "shared_closed_classes": ["relations", "pet relations", "species words", "noise prefixes and suffixes"]}
        everything: dict[str, set[str]] = {s: set() for s in SPLITS}
        for pool, parts in self.pools.items():
            sets = {s: {fold(self._head(pool, v)) for v in parts[s]} for s in SPLITS}
            report["pools"][pool] = {s: len(parts[s]) for s in SPLITS}
            for s in SPLITS:
                everything[s] |= sets[s]
                if not parts[s]:
                    raise LeakError(f"pool {pool!r} has no {s} values (seed {self.seed}); it is too small to hold out")
        if not self.leaky:
            for a, c in (("train", "dev"), ("train", "test"), ("dev", "test")):
                shared = everything[a] & everything[c]
                if shared:
                    raise LeakError(f"{len(shared)} string(s) are in both the {a} and the {c} pools, e.g. {sorted(shared)[:5]}")
            banks = [(f"{attr}.{kind}", kind, parts) for attr, kinds in self.templates.items()
                     for kind, parts in kinds.items()]
            banks += [(f"family.{name}.{kind}", kind, parts) for name, family in self.family_templates.items()
                      for kind, parts in family.items()]
            for label, kind, parts in banks:
                if set(parts["train"]) & set(parts["test"]) or set(parts["train"]) & set(parts["dev"]) or set(parts["dev"]) & set(parts["test"]):
                    raise LeakError(f"templates of {label} are shared between splits: {parts}")
                need = 1 if kind.endswith("updates") else 2
                if len(parts["test"]) < need or len(parts["dev"]) < 1 or len(parts["train"]) < 1:
                    raise LeakError(f"{label} reserves too few templates: {parts}")
        report["strings_per_split"] = {s: len(everything[s]) for s in SPLITS}
        report["pools_disjoint"] = not self.leaky
        report["templates_disjoint"] = not self.leaky
        report["conversational"] = {
            "frac": self.conv_frac,
            "families": {name: {kind: {s: len(idx[s]) for s in SPLITS} for kind, idx in parts.items()}
                         for name, parts in self.family_templates.items()},
            "attribute_templates": {f"{attr}.{kind}": {s: len(parts[s]) for s in SPLITS}
                                    for attr, kinds in self.templates.items()
                                    for kind, parts in kinds.items() if kind in CONV_KINDS},
        }
        return report

    # ----- values ------------------------------------------------------------------------------------

    def _accept(self, value: str, split: str) -> bool:
        """Does a generated string belong to ``split``? This is the whole mechanism by which
        evaluation strings are disjoint from training strings by construction."""
        return self.leaky or self.split_of(value) == split

    def invent_word(self, rng: random.Random, split: str, syllables: Sequence[int] = (2, 2, 3)) -> str:
        """A pronounceable word no model has seen ("Zorvik"), belonging to ``split``."""
        b = self.bank
        for _ in range(20_000):
            word = ""
            for _ in range(rng.choice(syllables) - 1):
                word += rng.choice(b.INVENT_ONSETS) + rng.choice(b.INVENT_NUCLEI)
                if rng.random() < 0.3:
                    word += rng.choice(b.INVENT_CODAS)
            word += rng.choice(b.INVENT_ONSETS) + rng.choice(b.INVENT_ENDINGS)
            if not 5 <= len(word) <= 10 or fold(word) in self.known_words or re.search(r"(.)\1\1", word):
                continue
            word = word.capitalize()
            if self._accept(word, split):
                return word
        raise RuntimeError("could not invent a word for split " + split)  # pragma: no cover

    def _generate(self, rng: random.Random, pool: str, split: str) -> tuple[str, bool]:
        """One value of a generated pool and whether it is built on an invented word."""
        b = self.bank
        for _ in range(20_000):
            invented = False
            if pool == "door_codes":
                value = "".join(rng.choice("0123456789") for _ in range(rng.choice((4, 4, 5, 6))))
            elif pool == "parking_spots":
                letter, n = rng.choice("ABCDEFGH"), rng.randrange(1, 400)
                value = rng.choice((f"{letter}{n}", f"{letter}-{n}", f"P{rng.randrange(1, 5)}-{n:03d}"))
            elif pool == "passwords" and self.conv_frac and rng.random() < 0.35:
                # "Kestrel-7731": a capitalised word, a separator and four digits. The A9
                # transcript's reader wrote "Kstrel-7731" for exactly this shape, which the old
                # styles (word+symbol+word+digits, or three words) never produced.
                invented = rng.random() < self.invented_frac
                w1 = self.invent_word(rng, split) if invented else rng.choice(b.PASSWORD_WORDS)
                value = f"{w1.capitalize()}{rng.choice(('-', '-', '-', '_', ''))}{rng.randrange(1000, 10_000)}"
            elif pool == "passwords":
                invented = rng.random() < self.invented_frac
                w1 = self.invent_word(rng, split) if invented else rng.choice(b.PASSWORD_WORDS)
                w2, digits = rng.choice(b.PASSWORD_WORDS), str(rng.randrange(10, 10_000))
                style = rng.randrange(5)
                if style == 0:
                    value = f"{w1.lower()}{w2}{digits}"
                elif style == 1:
                    value = f"{w1.capitalize()}{rng.choice(b.PASSWORD_SYMBOLS)}{w2}{digits}"
                elif style == 2:
                    value = f"{w1.lower()}-{w2}-{rng.choice(b.PASSWORD_WORDS)}"
                elif style == 3:
                    value = f"{w1.capitalize()}{w2.capitalize()}{rng.choice(b.PASSWORD_SYMBOLS)}{digits}"
                else:  # no word at all, unless this one is the invented share
                    body = "".join(rng.choice("abcdefghjkmnpqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ23456789") for _ in range(rng.choice((8, 9, 10))))
                    value = f"{w1}{body[:4]}" if invented else body
            else:
                raise KeyError(f"{pool!r} is not a generated pool")
            if self._accept(value, split):
                return value, invented
        raise RuntimeError(f"could not generate a {pool} value for split {split}")  # pragma: no cover

    def draw_value(self, rng: random.Random, pool: str, split: str, avoid: set[str]) -> tuple[str, bool] | None:
        """A value of ``pool`` for ``split`` whose folded form is not in ``avoid``, and whether it
        is invented; ``None`` when the split's share of the pool is used up."""
        if pool in _GENERATED:
            for _ in range(200):
                value, invented = self._generate(rng, pool, split)
                if fold(value) not in avoid:
                    return value, invented
            return None
        if pool in _INVENTABLE and rng.random() < self.invented_frac:
            for _ in range(200):
                word = self.invent_word(rng, split, (2, 2) if pool == "pet_names" else (2, 2, 3))
                value = f"{word} {rng.choice(self.bank.COMPANY_TAILS)}" if pool == "companies" else word
                if fold(value) not in avoid:
                    return value, True
        options, folded = self.pools[pool][split], self._folded[pool][split]
        if not options:
            return None
        for _ in range(24):  # ``avoid`` holds a handful of strings, so a retry almost always lands
            i = rng.randrange(len(options))
            if folded[i] not in avoid:
                return options[i], False
        free = [i for i, f in enumerate(folded) if f not in avoid]
        return (options[rng.choice(free)], False) if free else None

    def draw_name(self, rng: random.Random, split: str, avoid: set[str], gender: str | None = None,
                  pet: bool = False) -> tuple[str, bool] | None:
        """A person's or a pet's name, and whether it is invented.

        A relation whose gender the language already fixes ("my aunt", "my father") draws from
        that gender's share of the pool: the generator only needs a string, but "my aunt Jamal"
        reads as a mistake and the reader would be learning to make it. The invented share is
        drawn first and is genderless, which is what a name nobody has heard is.
        """
        if not pet and gender in ("f", "m"):
            if rng.random() < self.invented_frac:
                for _ in range(200):
                    word = self.invent_word(rng, split)
                    if fold(word) not in avoid:
                        return word, True
            options, folded = self._by_gender[gender][split], self._by_gender_folded[gender][split]
            if options:
                for _ in range(24):
                    i = rng.randrange(len(options))
                    if folded[i] not in avoid:
                        return options[i], False
                free = [i for i, f in enumerate(folded) if f not in avoid]
                if free:
                    return options[rng.choice(free)], False
        return self.draw_value(rng, "pet_names" if pet else "names", split, avoid)

    # ----- subjects ------------------------------------------------------------------------------------

    _NO_ATTR = frozenset((r, "wedding_year") for r in ("wife", "husband", "partner", "girlfriend", "boyfriend"))

    def pool_for(self, attr: str, subject: Subject) -> str:
        pool = self.attributes[attr]["pool"]
        if subject.kind == "pet":
            return {"ages": "pet_ages", "names": "pet_names"}.get(pool, pool)
        return pool

    def attrs_for(self, subject: Subject) -> list[str]:
        """The attributes that make sense for ``subject``, in the bank's order."""
        out = []
        for attr, spec in self.attributes.items():
            who = spec["who"]
            if who == "relation":
                ok = subject.kind in ("relation", "pet") and not subject.name
            elif subject.kind == "pet":
                ok = who in ("pet", "any") and ("only" not in spec or subject.relation in spec["only"])
            else:
                ok = who in ("person", "any")
            if ok and (subject.relation, attr) not in self._NO_ATTR:
                out.append(attr)
        return out

    def new_subject(self, rng: random.Random, split: str, scene: "_Scene", kinds: Sequence[str]) -> Subject | None:
        """A subject the scene does not have yet. ``kinds`` draws from "speaker", "relation",
        "relation_named", "named", "pet", "pet_named"; ``None`` if nothing fresh can be made."""
        for _ in range(50):
            kind = rng.choice(list(kinds))
            invented = False
            if kind == "speaker":
                if "speaker" in scene.subjects:
                    continue
                subject = Subject("speaker")
            elif kind == "named":
                drawn = self.draw_value(rng, "names", split, scene.names)
                if drawn is None:
                    continue
                subject = Subject("named", None, drawn[0], self.gender.get(drawn[0]))
                invented = drawn[1]
            else:
                pet = kind.startswith("pet")
                free = [r for r in (self.pet_relations if pet else [r for r, _ in self.relations])
                        if f"{'pet' if pet else 'relation'}:{r}" not in scene.subjects]
                if not free:
                    continue
                relation = rng.choice(free)
                gender = None if pet else dict(self.relations)[relation]
                name = None
                if kind.endswith("_named"):
                    drawn = self.draw_name(rng, split, scene.values, gender, pet)
                    if drawn is None:
                        continue
                    name, invented = drawn
                    gender = gender or (None if pet else self.gender.get(name))
                subject = Subject("pet" if pet else "relation", relation, name, gender)
            scene.add_subject(subject, invented)
            return subject
        return None

    # ----- sentences -----------------------------------------------------------------------------------

    def _pick(self, rng: random.Random, attr: str, kind: str, split: str) -> tuple[str, str]:
        index = rng.choice(self.templates[attr][kind][split])
        return self.attributes[attr][kind][index], f"{attr}.{_TEMPLATE_TAGS[kind]}{index}"

    def _conv_kind(self, rng: random.Random, attr: str, kind: str, split: str) -> str:
        """``kind`` or its conversational twin, when the layer is on, has one, and the draw says
        so. The guard reads ``conv_frac`` before touching ``rng``, so at 0 no number is drawn."""
        twin = f"conv_{kind}"
        if self.conv_frac and self.templates.get(attr, {}).get(twin, {}).get(split) \
                and rng.random() < self.conv_frac:
            return twin
        return kind

    def _wrapper(self, rng: random.Random, name: str, split: str) -> tuple[str, str]:
        index = rng.choice(self.wrappers[name][split])
        return getattr(self.bank, name.upper())[index], f"{name}{index}"

    def statement(self, rng: random.Random, split: str, subject: Subject, attr: str, value: str, aux: str = "",
                  change: bool = False, leadin_p: float = 0.25) -> tuple[str, list[str]]:
        """One told sentence and the ids of the templates it used. ``change=True`` phrases it as
        a change or a correction of something said before.

        With ``plain_change_frac`` above 0 (train split only; any other split is refused), that
        share of changes is a plain statement instead (`_plain_statement`); the draw that decides
        it is taken only then, so at 0 the stream is the one it always was.

        With ``bank_update_frac`` above 0 (train only, likewise), `_bank_change` may reword the
        change afterwards."""
        if change:
            if self.bank_frac and split != "train":
                raise ValueError(f"bank_update_frac={self.bank_frac} is a training-data knob and this is the "
                                 f"{split!r} split: evaluation wording never sees the R7a bank")
            text, tids = self._change_statement(rng, split, subject, attr, value, aux)
            if self.bank_frac:
                return self._bank_change(split, subject, attr, value, aux, text, tids)
            return text, tids
        template, tid = self._pick(rng, attr, self._conv_kind(rng, attr, "statements", split), split)
        if rng.random() < leadin_p:
            leadin, lid = self._wrapper(rng, "statement_leadins", split)
            return leadin + render(template, subject, value, aux, mid=True), [lid, tid]
        return render(template, subject, value, aux), [tid]

    def _change_statement(self, rng: random.Random, split: str, subject: Subject, attr: str, value: str,
                          aux: str) -> tuple[str, list[str]]:
        """A change or a correction of something said before (`statement` with ``change=True``)."""
        if self.plain_frac:
            if split != "train":
                raise ValueError(f"plain_change_frac={self.plain_frac} is a training-data knob and this is the "
                                 f"{split!r} split: evaluation wording keeps its cues")
            if rng.random() < self.plain_frac:
                plain = self._plain_statement(rng, split, subject, attr, value, aux)
                if plain is not None:
                    return plain
        kind = self._conv_kind(rng, attr, "updates", split)
        if kind != "updates":       # a narrative change: "Actually, I switched jobs last month."
            template, tid = self._pick(rng, attr, kind, split)
            return render(template, subject, value, aux), [tid]
        if "updates" in self.templates[attr] and rng.random() < 0.7:
            template, tid = self._pick(rng, attr, "updates", split)
            return render(template, subject, value, aux), [tid]
        wrapper, wid = self._wrapper(rng, "corrections", split)
        template, tid = self._pick(rng, attr, "statements", split)
        mid = "{stmt}" in wrapper
        return wrapper.replace("{stmt}", "{0}").replace("{Stmt}", "{0}").format(render(template, subject, value, aux, mid=mid)), [wid, tid]

    def _bank_change(self, split: str, subject: Subject, attr: str, value: str, aux: str, text: str,
                     tids: list[str]) -> tuple[str, list[str]]:
        """Row A14 R7a: ``bank_update_frac`` of the one-sentence **cued** changes -- not a plain
        change (R4's, which must stay cue-free) and not a line the splitter cuts in two (R4's split
        updates, whose stale gain R7a must keep) -- rewritten in the train-only bank's wording
        (`r7_bank.BANK`), same subject, value and auxiliary. The draw and the template come from a
        generator seeded by the world seed and the line itself (`_rng`), never from ``rng``, so the
        episode's stream -- every other line and every question -- is the bank-free build's."""
        from . import r7_bank  # noqa: PLC0415

        options = r7_bank.BANK.get(attr)
        if not options or is_plain_change(tids) or len(split_sentences(text)) != 1 or not change_cues(text):
            return text, tids
        side = _rng("r7a-bank", self.seed, split, subject.key, attr, value, text)
        if side.random() >= self.bank_frac:
            return text, tids
        index = side.randrange(len(options))
        return render(options[index], subject, value, aux), [r7_bank.tid(attr, index)]

    def _plain_statement(self, rng: random.Random, split: str, subject: Subject, attr: str, value: str,
                         aux: str) -> tuple[str, list[str]] | None:
        """A change told as a bare statement of the new value (row A14 R4): one of the split's
        ordinary statement templates that carries no change cue (`change_cues`), no lead-in and no
        wrapper. None -- and the caller writes an ordinary change -- when the attribute has no such
        template or the rendered sentence still carries a cue (from the value)."""
        spec = self.attributes[attr]["statements"]
        pool = [i for i in self.templates[attr]["statements"][split] if not change_cues(spec[i])]
        if not pool:
            return None
        index = rng.choice(pool)
        text = render(spec[index], subject, value, aux)
        if change_cues(text):
            return None
        return text, [f"{attr}.{_TEMPLATE_TAGS['statements']}{index}"]

    def question(self, rng: random.Random, split: str, subject: Subject, attr: str, aux: str = "",
                 leadin_p: float = 0.2) -> tuple[str, list[str]]:
        template, tid = self._pick(rng, attr, self._conv_kind(rng, attr, "questions", split), split)
        if rng.random() < leadin_p:
            leadin, lid = self._wrapper(rng, "question_leadins", split)
            return leadin + render(template, subject, "", aux, mid=True), [lid, tid]
        return render(template, subject, "", aux), [tid]

    def answers(self, attr: str, value: str) -> list[str]:
        return answer_forms(attr, value, self.attributes[attr]["answers"])

    # ----- one told fact ---------------------------------------------------------------------------

    def _aux_for(self, rng: random.Random, scene: _Scene, subject: Subject, attr: str) -> str:
        """The auxiliary word an attribute needs, chosen once per (subject, attribute) so that the
        statement and the question agree: "I have a dog named Rex" / "What is my dog called?"."""
        pool = self.attributes[attr].get("aux")
        if not pool:
            return ""
        key = (subject.key, attr)
        if key not in scene.aux:
            scene.aux[key] = rng.choice(getattr(self.bank, pool.upper()))
        return scene.aux[key]

    def draw_for(self, rng: random.Random, split: str, scene: _Scene, subject: Subject, attr: str) -> tuple[str, bool] | None:
        pool = self.pool_for(attr, subject)
        if pool in ("names", "pet_names"):
            return self.draw_name(rng, split, scene.values, subject.gender, pool == "pet_names")
        return self.draw_value(rng, pool, split, scene.values)

    def _tell(self, rng: random.Random, split: str, scene: _Scene, subject: Subject, attr: str,
              value: str | None = None, invented: bool = False, change: bool = False) -> _Fact | None:
        """Say one thing about ``subject``. ``None`` when the split's share of the pool is used up,
        which the caller answers by trying something else rather than by reusing a value."""
        aux = self._aux_for(rng, scene, subject, attr)
        if value is None:
            drawn = self.draw_for(rng, split, scene, subject, attr)
            if drawn is None:
                return None
            value, invented = drawn
        text, tids = self.statement(rng, split, subject, attr, value, aux, change=change)
        scene.use_value(value, invented, is_name=attr in ("name", "pet_name"))
        scene.tell(subject, attr)
        scene.templates.extend(tids)
        fact = _Fact(text, subject, attr, value, aux, list(tids), change)
        fact.plain = change and bool(self.plain_frac) and is_plain_change(tids)
        return fact

    def _ask(self, rng: random.Random, split: str, scene: _Scene, subject: Subject, attr: str) -> str:
        question, tids = self.question(rng, split, subject, attr, self._aux_for(rng, scene, subject, attr))
        scene.templates.extend(tids)
        return question

    def _next_value(self, rng: random.Random, split: str, scene: _Scene, fact: _Fact) -> tuple[str, bool] | None:
        """A replacement value for a fact that is about to change. A monotonic attribute (age)
        only ever goes up, because "my sister is 41" then "my sister is 29" is not a correction."""
        for _ in range(12):
            drawn = self.draw_for(rng, split, scene, fact.subject, fact.attr)
            if drawn is None:
                return None
            if not self.attributes[fact.attr].get("monotonic"):
                return drawn
            old, new = re.match(r"\d+", fact.value), re.match(r"\d+", drawn[0])
            if old and new and int(new.group(0)) > int(old.group(0)):
                return drawn
        return None

    # ----- the conversational layer: one sentence, two facts -----------------------------------------
    # People do not say one thing per sentence. They say "My dog is a whippet named Quillon", they
    # name a relation in passing ("My neighbour Tavish plays the bagpipes"), and they tell a change
    # as a small story. A line that carries two facts is still **one** line: ``_Fact.sibling`` holds
    # the second, and ``support`` points at the line, so a question about either is answered from
    # the same sentence. Every entry point here is guarded by ``self.conv_frac`` before any random
    # number is drawn.

    def _family(self, name: str) -> dict | None:
        return self._family_by_name.get(name)

    def _pick_family(self, rng: random.Random, name: str, kind: str, split: str) -> tuple[str, str]:
        index = rng.choice(self.family_templates[name][kind][split])
        return self.family_items[name][kind][index], f"family.{name}.{kind}{index}"

    def _time_for(self, rng: random.Random, scene: _Scene, subject: Subject, family: str) -> str:
        """The adverbial a family's line and its question share ("every week"), fixed once per
        subject so "plays the bagpipes most evenings" is asked back as "most evenings"."""
        key = (subject.key, f"time:{family}")
        if key not in scene.aux:
            scene.aux[key] = rng.choice(self.bank.TIME_PHRASES)
        return scene.aux[key]

    def _draw_avoiding(self, rng: random.Random, split: str, subject: Subject, attr: str,
                       avoid: set[str]) -> tuple[str, bool] | None:
        """``draw_for`` against an explicit avoid-set, so both halves of a pair can be drawn
        before either is committed to the scene."""
        pool = self.pool_for(attr, subject)
        if pool in ("names", "pet_names"):
            return self.draw_name(rng, split, avoid, subject.gender, pool == "pet_names")
        return self.draw_value(rng, pool, split, avoid)

    def _changeable(self, fact: _Fact) -> bool:
        """May this line be superseded? A two-fact line may only be changed by a line that
        restates *both* of its facts, or the second would be lost with the first."""
        if fact.sibling is None:
            return True
        family = self._family(fact.family)
        return bool(family and family.get("updates"))

    def _tell_pair(self, rng: random.Random, split: str, scene: _Scene, subject: Subject, family: dict,
                   change: bool = False, parent: _Fact | None = None) -> _Fact | None:
        """One sentence stating both of ``family``'s attributes about ``subject``.

        Returns the primary fact (the first attribute of the pair); its ``sibling`` is the second
        and shares its text. ``None`` when the split's share of either pool is used up.
        """
        first, second = family["attrs"]
        for attr, word in family.get("aux", {}).items():
            scene.aux.setdefault((subject.key, attr), word)
        avoid, drawn = set(scene.values), []
        for attr in (first, second):
            got = self._draw_avoiding(rng, split, subject, attr, avoid)
            if got is None:
                return None
            drawn.append(got)
            avoid.add(fold(got[0]))
        template, tid = self._pick_family(rng, family["name"], "updates" if change else "statements", split)
        extra = {"v2": drawn[1][0]}
        if family.get("time"):
            extra["time"] = self._time_for(rng, scene, subject, family["name"])
        tids = [tid]
        if not change and rng.random() < 0.25:
            leadin, lid = self._wrapper(rng, "statement_leadins", split)
            text = leadin + render(template, subject, drawn[0][0], extra=extra, mid=True)
            tids = [lid, tid]
        else:
            text = render(template, subject, drawn[0][0], extra=extra)
        facts = []
        for attr, (value, invented) in zip((first, second), drawn):
            scene.use_value(value, invented, is_name=attr in ("name", "pet_name"))
            scene.tell(subject, attr)
            facts.append(_Fact(text=text, subject=subject, attr=attr, value=value,
                               aux=scene.aux.get((subject.key, attr), ""), templates=list(tids),
                               change=change, family=family["name"]))
        primary, other = facts
        primary.sibling, other.sibling = other, primary
        if parent is not None:
            primary.parent, other.parent = parent, parent.sibling
        if first == "name":
            named = Subject(subject.kind, subject.relation, drawn[0][0], subject.gender, by_name=True)
            primary.named = other.named = named
        scene.templates.extend(tids)
        scene.families.append(family["name"])
        scene.pair_values.extend(value for value, _ in drawn)
        return primary

    def _tell_appositive(self, rng: random.Random, split: str, scene: _Scene, subject: Subject,
                         attr: str) -> _Fact | None:
        """An ordinary statement about a relation whose subject phrase also names it: "My
        neighbour Tavish plays the bagpipes." No new template -- the name rides in ``{S}`` -- but
        the line now carries the name as a fact of its own, which is what the A9 transcript could
        not answer back."""
        avoid = set(scene.values)
        pool = self.pool_for("name", subject)
        drawn_name = self.draw_name(rng, split, avoid, subject.gender, pool == "pet_names")
        if drawn_name is None:
            return None
        avoid.add(fold(drawn_name[0]))
        drawn = self._draw_avoiding(rng, split, subject, attr, avoid)
        if drawn is None:
            return None
        named = Subject(subject.kind, subject.relation, drawn_name[0], subject.gender)
        aux = self._aux_for(rng, scene, subject, attr)
        text, tids = self.statement(rng, split, named, attr, drawn[0], aux)
        if fold(drawn_name[0]) not in word_tokens(text):
            return None      # a frame that never names the subject cannot carry the name
        main = _Fact(text=text, subject=subject, attr=attr, value=drawn[0], aux=aux,
                     templates=list(tids), family="appositive")
        name_fact = _Fact(text=text, subject=subject, attr="name", value=drawn_name[0],
                          templates=list(tids), family="appositive")
        main.sibling, name_fact.sibling = name_fact, main
        main.named = name_fact.named = Subject(subject.kind, subject.relation, drawn_name[0],
                                               subject.gender, by_name=True)
        for value, invented, is_name in ((drawn_name[0], drawn_name[1], True), (drawn[0], drawn[1], attr in ("name", "pet_name"))):
            scene.use_value(value, invented, is_name=is_name)
        scene.tell(subject, attr)
        scene.tell(subject, "name")
        scene.templates.extend(tids)
        scene.families.append("appositive")
        scene.pair_values.extend((drawn_name[0], drawn[0]))
        return main

    def _conversational_line(self, rng: random.Random, split: str, scene: _Scene, subject: Subject, attr: str,
                             asked_subject: Subject | None = None, asked_attr: str | None = None,
                             idk: bool = False, any_attr: bool = False) -> _Fact | None:
        """A two-fact line about ``subject``, or ``None`` if none fits.

        The partner attribute is vetted exactly as a distractor would be: it must be one the
        subject can have, untold, and unable to answer or invite the question being asked.

        ``any_attr`` frees the line from the caller's ``attr``, which is what a task whose
        question has not been fixed yet wants: anchoring the family to an attribute drawn
        uniformly from forty makes "My neighbour Tavish plays the bagpipes" a hundred times
        rarer than "I'm a nurse at Northwind Labs", for no reason but the size of the bank.
        """
        available = self.attrs_for(subject)
        if not any_attr and attr not in available:
            return None

        def free(other: str) -> bool:
            return (other in available and (subject.key, other) not in scene.told
                    and not self._conflicts(asked_subject, asked_attr, subject, other, idk))

        options = [f for f in self.families
                   if (any_attr or attr in f["attrs"])
                   and all(free(a) or (not any_attr and a == attr) for a in f["attrs"])
                   and self.family_templates[f["name"]]["statements"][split]]
        if any_attr:
            spare = [a for a in available if a != "name" and free(a)]
            attr = rng.choice(spare) if spare else attr
        appositive = (attr in available and attr != "name" and subject.kind in ("relation", "pet")
                      and not subject.name and free("name"))
        if options and (not appositive or rng.random() < 0.7):
            # Weighted, because reach and usefulness pull apart: "My dog is a whippet named
            # Quillon" fits one subject in sixty and is the sentence A9 got wrong, while
            # "I'm a nurse at Northwind Labs" fits most of them.
            weights = [f.get("weight", 1) for f in options]
            return self._tell_pair(rng, split, scene, subject, rng.choices(options, weights)[0])
        if appositive:
            return self._tell_appositive(rng, split, scene, subject, attr)
        return None

    def _tell_line(self, rng: random.Random, split: str, scene: _Scene, subject: Subject, attr: str,
                   asked_subject: Subject | None = None, asked_attr: str | None = None,
                   idk: bool = False, any_attr: bool = False) -> _Fact | None:
        """One told line, which the conversational layer may make carry two facts."""
        if self.conv_frac and rng.random() < self.conv_frac:
            line = self._conversational_line(rng, split, scene, subject, attr, asked_subject, asked_attr,
                                             idk, any_attr)
            if line is not None:
                return line
        return self._tell(rng, split, scene, subject, attr)

    def _ask_line(self, rng: random.Random, split: str, scene: _Scene, line: _Fact,
                  target: _Fact) -> tuple[str, list[str]]:
        """The question for ``target``, which ``line`` states. A family with cross questions may
        ask for one of its pair by naming the other ("Who plays the bagpipes?"), and a line that
        names its subject may be asked about by that name ("Where does Ottoline live?")."""
        answers = self.answers(target.attr, target.value)
        family = self._family(line.family) if line.sibling is not None else None
        if family is not None:
            position = family["attrs"].index(target.attr)
            key = f"questions{position}"
            parts = self.family_templates[family["name"]]
            if key in parts and parts[key][split] and rng.random() < 0.5:
                template, tid = self._pick_family(rng, family["name"], key, split)
                scene.templates.append(tid)
                extra = {"v2": line.sibling.value if target is line else line.value}
                if family.get("time"):
                    extra["time"] = self._time_for(rng, scene, target.subject, family["name"])
                return render(template, target.subject, "", extra=extra), answers
        subject = target.subject
        if line.named is not None and target.attr != "name" and rng.random() < 0.3:
            subject = line.named
        return self._ask(rng, split, scene, subject, target.attr), answers

    # ----- who else is in the room -----------------------------------------------------------------

    def _conflicts(self, asked_subject: Subject | None, asked_attr: str | None,
                   subject: Subject, attr: str, idk: bool = False) -> bool:
        """Would stating (``subject``, ``attr``) answer or contradict a question about
        (``asked_subject``, ``asked_attr``)? Pet facts give each other away across subjects
        ("my dog is a Labrador" says what pet I have), so they are checked apart from the rest.
        ``idk`` also rules out what merely *invites* a guess, since there the gold answer is
        that nothing was said."""
        if asked_subject is None or asked_attr is None:
            return False
        same = subject.key == asked_subject.key
        if same and attr == asked_attr:
            return True
        # A pet subject ("my dog") is always the speaker's, so the household is the same person,
        # or the speaker and one of the speaker's pets.
        household = same or (subject.kind == "pet" and asked_subject.first_person) \
            or (asked_subject.kind == "pet" and subject.first_person)
        if household:
            if (attr, asked_attr) in _PET_REVEALS:
                return True
            if asked_attr in _PET_FACTS and subject.kind == "pet":
                return True     # anything said about "my dog" says that I have a dog
        if idk and same and (attr, asked_attr) in _INFERABLE:
            return True
        return False

    def _other_subject(self, rng: random.Random, split: str, scene: _Scene, asked_subject: Subject | None) -> Subject | None:
        """Someone in the scene other than the one being asked about, or a new someone."""
        others = [s for k, s in scene.subjects.items() if asked_subject is None or k != asked_subject.key]
        if others and (len(scene.subjects) >= scene.max_subjects or rng.random() < 0.45):
            return rng.choice(others)
        made = self.new_subject(rng, split, scene, _SUBJECT_MIX)
        if made is not None:
            return made
        return rng.choice(others) if others else None

    def _pick_pair(self, rng: random.Random, split: str, scene: _Scene, mode: str,
                   asked_subject: Subject | None, asked_attr: str | None, idk: bool = False) -> tuple[Subject, str] | None:
        """A (subject, attribute) to say something about. ``mode`` is "same_subject" (another
        attribute of the person asked about), "same_attr" (the same attribute of somebody else)
        or "any"; the first two are the hard distractors."""
        if mode == "same_subject":
            if asked_subject is None:
                return None
            subject = asked_subject
        else:
            subject = self._other_subject(rng, split, scene, asked_subject)
            if subject is None:
                return None
        wanted = [asked_attr] if mode == "same_attr" and asked_attr else self.attrs_for(subject)
        free = [a for a in wanted
                if a in self.attributes and (subject.key, a) not in scene.told
                and a in self.attrs_for(subject)
                and not self._conflicts(asked_subject, asked_attr, subject, a, idk)]
        return (subject, rng.choice(free)) if free else None

    def _distract(self, rng: random.Random, split: str, scene: _Scene, facts: list[_Fact], target: int,
                  asked_subject: Subject | None, asked_attr: str | None,
                  modes: Sequence[str] = ("same_subject", "same_attr"), idk: bool = False) -> None:
        """Fill ``facts`` up to ``target`` entries, hard distractors first."""
        for mode in list(modes) + ["any"] * (target + 6):
            if len(facts) >= target:
                return
            pair = self._pick_pair(rng, split, scene, mode, asked_subject, asked_attr, idk)
            if pair is None:
                continue
            fact = self._tell_line(rng, split, scene, *pair, asked_subject=asked_subject,
                                   asked_attr=asked_attr, idk=idk)
            if fact is not None:
                facts.append(fact)

    # ----- the four kinds of task ------------------------------------------------------------------

    def _single(self, rng: random.Random, split: str, scene: _Scene, n_distract: int,
                wide: tuple[int, int] | None = None):
        subject = self.new_subject(rng, split, scene, _SUBJECT_MIX)
        if subject is None:
            return None
        attrs = self.attrs_for(subject)
        if not attrs:
            return None
        attr = rng.choice(attrs)
        fact = self._tell_line(rng, split, scene, subject, attr, any_attr=True)
        if fact is None:
            return None
        # A two-fact line is answerable from either half; which one is asked is a coin toss, so
        # the name in "My neighbour Tavish plays the bagpipes" is asked as often as the instrument.
        target = fact.sibling if fact.sibling is not None and rng.random() < 0.5 else fact
        question, answers = self._ask_line(rng, split, scene, fact, target)
        facts = [fact]
        if wide is None:
            self._distract(rng, split, scene, facts, _n_facts(rng, 1, n_distract), target.subject, target.attr)
        else:
            self._distract(rng, split, scene, facts, 1 + _company_count(rng, 1, wide), target.subject, target.attr,
                           modes=COMPANY_MODES)
        rng.shuffle(facts)
        meta = {"subject": target.subject.key, "attribute": target.attr}
        if fact.sibling is not None:
            other = fact.sibling if target is fact else fact
            meta.update({"family": fact.family, "also_states": other.attr,
                         "also_answer": self.answers(other.attr, other.value)[0]})
        return facts, [facts.index(fact)], question, answers, meta

    def _changeable_families(self, split: str, scene: _Scene, subject: Subject) -> list[dict]:
        """The families that can state, and then restate, both their attributes about ``subject``."""
        told = self.attrs_for(subject)
        return [f for f in self.families if f.get("updates")
                and all(a in told and (subject.key, a) not in scene.told
                        and not self.attributes[a].get("monotonic") for a in f["attrs"])
                and self.family_templates[f["name"]]["statements"][split]
                and self.family_templates[f["name"]]["updates"][split]]

    def _compound_update(self, rng: random.Random, split: str, scene: _Scene, subject: Subject,
                         n_distract: int, options: list[dict], wide: tuple[int, int] | None = None):
        """A change told as a story that restates both halves of a two-fact line: "Actually, I
        switched jobs last month. I'm a harbour pilot at Marrowgate Port now." A question about
        either half resolves to the new value, with the old one stale.

        The caller has already committed to this path, so a failure here is a failed *task*: the
        scene has said things by then, and falling back to the one-attribute path would leave the
        generator's bookkeeping claiming strings no sentence carries.
        """
        family = rng.choice(options)
        first = self._tell_pair(rng, split, scene, subject, family)
        if first is None:
            return None
        second = self._tell_pair(rng, split, scene, subject, family, change=True, parent=first)
        if second is None:
            return None
        position = rng.randrange(2)
        new = second if position == 0 else second.sibling
        old = first if position == 0 else first.sibling
        answers = self.answers(new.attr, new.value)
        gold = {normalize_answer(a) for a in answers}
        stale = [form for form in self.answers(old.attr, old.value) if normalize_answer(form) not in gold]
        if not stale:
            return None
        question, answers = self._ask_line(rng, split, scene, second, new)
        versions = [first, second]
        facts = list(versions)
        extra: list[_Fact] = []
        if wide is None:
            self._distract(rng, split, scene, extra, _n_facts(rng, 2, n_distract) - 2, new.subject, new.attr)
        else:
            self._distract(rng, split, scene, extra, _company_count(rng, 2, wide), new.subject, new.attr,
                           modes=COMPANY_MODES)
        for fact in extra:                      # anywhere, but the versions stay in time order
            facts.insert(rng.randrange(len(facts) + 1), fact)
        other = second.sibling if new is second else second
        meta = {"subject": new.subject.key, "attribute": new.attr, "stale_answers": list(dict.fromkeys(stale)),
                "versions": [facts.index(v) for v in versions], "n_versions": 2,
                "family": family["name"], "also_states": other.attr,
                "also_answer": self.answers(other.attr, other.value)[0]}
        return facts, [facts.index(second)], question, answers, meta

    def _update(self, rng: random.Random, split: str, scene: _Scene, n_distract: int,
                wide: tuple[int, int] | None = None):
        subject = self.new_subject(rng, split, scene, _SUBJECT_MIX)
        if subject is None:
            return None
        attrs = self.attrs_for(subject)
        if not attrs:
            return None
        if self.conv_frac and rng.random() < self.conv_frac:
            options = self._changeable_families(split, scene, subject)
            if options:
                return self._compound_update(rng, split, scene, subject, n_distract, options, wide=wide)
        # An attribute with change phrasings of its own ("I moved to Lisbon") is preferred; the
        # rest are corrected through the shared wrappers ("Correction: I live in Lisbon").
        changeable = [a for a in attrs if self.attributes[a].get("updates")]
        attr = rng.choice(changeable if changeable and rng.random() < 0.85 else attrs or changeable)
        versions = [self._tell(rng, split, scene, subject, attr)]
        if versions[0] is None:
            return None
        for _ in range(2 if rng.random() < 0.25 else 1):   # sometimes three versions
            drawn = self._next_value(rng, split, scene, versions[-1])
            if drawn is None:
                break
            nxt = self._tell(rng, split, scene, subject, attr, drawn[0], drawn[1], change=True)
            if nxt is None:
                break
            versions.append(nxt)
        if len(versions) < 2:
            return None
        facts = list(versions)
        extra: list[_Fact] = []
        if wide is None:
            self._distract(rng, split, scene, extra, _n_facts(rng, len(versions), n_distract) - len(versions),
                           subject, attr)
        else:
            self._distract(rng, split, scene, extra, _company_count(rng, len(versions), wide), subject, attr,
                           modes=COMPANY_MODES)
        for fact in extra:                      # anywhere, but the versions stay in time order
            facts.insert(rng.randrange(len(facts) + 1), fact)
        question = self._ask(rng, split, scene, subject, attr)
        answers = self.answers(attr, versions[-1].value)
        gold = {normalize_answer(a) for a in answers}
        stale = [form for old in versions[:-1] for form in self.answers(attr, old.value)
                 if normalize_answer(form) not in gold]
        meta = {"subject": subject.key, "attribute": attr, "stale_answers": list(dict.fromkeys(stale)),
                "versions": [facts.index(v) for v in versions], "n_versions": len(versions)}
        return facts, [facts.index(versions[-1])], question, answers, meta

    def _idk(self, rng: random.Random, split: str, scene: _Scene, n_distract: int,
             wide: tuple[int, int] | None = None):
        subject = self.new_subject(rng, split, scene, _SUBJECT_MIX)
        if subject is None:
            return None
        attrs = self.attrs_for(subject)
        if not attrs:
            return None
        attr = rng.choice(attrs)
        scene.told.add((subject.key, attr))   # reserved, never said: that is the whole task
        facts: list[_Fact] = []
        if wide is None:
            self._distract(rng, split, scene, facts, _n_facts(rng, 1, n_distract), subject, attr, idk=True)
        else:
            # Everything here is a decoy: the support is empty, so the count is the decoys'.
            self._distract(rng, split, scene, facts, _company_count(rng, 0, wide), subject, attr, idk=True,
                           modes=COMPANY_MODES)
        if not facts:
            return None
        question = self._ask(rng, split, scene, subject, attr)
        rng.shuffle(facts)
        return facts, [], question, [IDK], {"subject": subject.key, "attribute": attr}

    def _chain(self, rng: random.Random, split: str, scene: _Scene,
               attr: str | None = None) -> tuple[_Fact, _Fact, Subject, str] | None:
        """A two-hop chain: "My sister is called Anna." then "Anna lives in Lisbon.", and the
        question asks about *my sister*, so neither sentence answers it alone. ``attr`` forces
        the second fact's attribute (a wide-company decoy chain about the asked attribute of
        another person); None draws it, exactly as before it existed."""
        named = self.new_subject(rng, split, scene, _BRIDGE_MIX)
        if named is None or not named.name:
            return None
        anon = Subject(named.kind, named.relation, None, named.gender)
        bridge = self._tell(rng, split, scene, anon, "name", named.name)
        if bridge is None:
            return None
        by_name = Subject(named.kind, named.relation, named.name, named.gender, by_name=True)
        attrs = [a for a in self.attrs_for(by_name) if a != "name"]
        if attr is None:
            if not attrs:
                return None
            attr = rng.choice(attrs)
        elif attr not in attrs:
            return None
        second = self._tell(rng, split, scene, by_name, attr)
        if second is None:
            return None
        return bridge, second, anon, attr

    def _twohop(self, rng: random.Random, split: str, scene: _Scene, n_distract: int,
                wide: tuple[int, int] | None = None):
        chain = self._chain(rng, split, scene)
        if chain is None:
            return None
        bridge, second, anon, attr = chain
        modes: Sequence[str] = ("same_attr",)
        if wide is None:
            target = _n_facts(rng, 2, n_distract)
            chains = [[bridge, second]]
            if target >= 4 and rng.random() < 0.6:
                # A decoy chain of the same shape: without the bridge, "Ben lives in Porto" is just
                # as good an answer to "where does my sister live" as the right sentence is.
                decoy = self._chain(rng, split, scene)
                if decoy is not None:
                    chains.append([decoy[0], decoy[1]])
        else:
            # Wide company: the decoy chain always, and about the *asked* attribute, so both
            # persons carry a value for it and only the bridge says whose is whose; then another
            # thing about the asked person (``same_subject`` first in `COMPANY_MODES`).
            target = 2 + _company_count(rng, 2, wide)
            decoy = self._chain(rng, split, scene, attr=attr)
            if decoy is None:
                return None
            chains = [[bridge, second], [decoy[0], decoy[1]]]
            modes = COMPANY_MODES
        facts = _interleave(rng, chains)
        extra: list[_Fact] = []
        self._distract(rng, split, scene, extra, target - len(facts), anon, attr, modes=modes)
        for fact in extra:
            facts.insert(rng.randrange(len(facts) + 1), fact)
        question = self._ask(rng, split, scene, anon, attr)
        meta = {"subject": anon.key, "attribute": attr, "bridge_first": True,
                "decoy_chain": len(chains) > 1}
        return facts, [facts.index(bridge), facts.index(second)], question, self.answers(attr, second.value), meta

    # ----- tasks -----------------------------------------------------------------------------------

    def make_task(self, kind: str, split: str, index: int, n_distract: int = 3,
                  wide: tuple[int, int] | None = None, draw: int = 0) -> Task | None:
        """One told task, or ``None`` when this draw ran out of fresh values for the split.

        ``wide`` is row A14 R1's *wide company* (`docs/plan/endgame.md`, pre-registered
        2026-09-28): ``(lo, hi)`` decoys instead of ``n_distract``'s 0-5, hard ones first, and
        the task is refused (None) unless at least one decoy is about the asked person and one
        is the asked attribute of somebody else; a two-hop task also always carries a decoy chain
        about the asked attribute (`_company_stats`). Its ids and random streams are its own
        (``told-company<draw>-...``), so ``draw`` gives another set from the same world and
        hold-out, and a wide build never reproduces a default task. None is every build before it.
        """
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        if wide is not None and not 1 <= int(wide[0]) <= int(wide[1]):
            raise ValueError(f"wide is (lo, hi) decoys with 1 <= lo <= hi, got {wide}")
        tid = f"told-{split}-{kind}-{index:06d}" if wide is None else f"told-company{draw}-{split}-{kind}-{index:06d}"
        scene = _Scene()
        builder = {"single": self._single, "update": self._update, "idk": self._idk, "twohop": self._twohop}[kind]
        rng = _rng(self.seed, "told", tid)
        built = builder(rng, split, scene, n_distract) if wide is None else builder(rng, split, scene, n_distract, wide=wide)
        if built is None:
            return None
        facts, support, question, answers, meta = built
        if wide is not None:
            stats = _company_stats(kind, facts, support, meta, wide)
            if not stats.pop("ok"):
                return None
            meta["company"] = stats
        meta.update({"templates": list(dict.fromkeys(scene.templates)),
                     "values": list(dict.fromkeys(scene.used_values)),
                     "names": list(dict.fromkeys(scene.used_names)),
                     "invented": list(dict.fromkeys(scene.invented_strings))})
        meta.update(_conversational_meta(scene))
        return validate_task(Task(tid, "told", split, kind, [f.text for f in facts], support, question, answers, meta))

    def tasks(self, n: int, split: str, n_distract: int = 3, kind_mix: dict[str, float] | None = None,
              start: int = 0, progress=None, wide: tuple[int, int] | None = None, draw: int = 0) -> list[Task]:
        """``n`` told tasks of one split, kinds drawn from the mix.

        The kind of index *i* is fixed by the seed and the index, so growing ``n`` extends a
        build rather than changing it, and a task that cannot be drawn is skipped by index.
        ``wide`` and ``draw`` are `make_task`'s wide company, with a kind stream of its own.
        """
        mix = dict(kind_mix or self.kind_mix)
        kinds = [k for k in KINDS if mix.get(k, 0) > 0]
        weights = [mix[k] for k in kinds]
        out: list[Task] = []
        index, misses = start, 0
        while len(out) < n:
            stream = _rng(self.seed, "told-kind", split, index) if wide is None else \
                _rng(self.seed, "told-company-kind", draw, split, index)
            kind = stream.choices(kinds, weights)[0]
            task = (self.make_task(kind, split, index, n_distract) if wide is None
                    else self.make_task(kind, split, index, n_distract, wide=wide, draw=draw))
            index += 1
            if task is None:
                misses += 1
                if misses > 200 + 4 * n:
                    raise RuntimeError(f"told {split}: {misses} draws in a row found no fresh values; "
                                       f"the split's pools are too small for {n} tasks")
                continue
            out.append(task)
            if progress and len(out) % 10_000 == 0:
                progress(f"  told {split}: {len(out)}/{n}")
        return out

    # ----- noise: lines with nothing worth storing --------------------------------------------------

    def noise_line(self, rng: random.Random, split: str) -> tuple[str, str]:
        """One chit-chat line and its category. Commands are held out twice over (the frame and
        the task are partitioned separately), so an evaluation command shares neither with a
        training one."""
        pool = self.noise[split]
        if pool["carriers"] and pool["tasks"] and rng.random() < 0.22:
            task = rng.choice(pool["tasks"])
            text = rng.choice(pool["carriers"]).format(t=task, T=_cap(task))
            category = "command"
            if rng.random() < 0.3 and "please" not in text:
                suffix = rng.choice(_POLITE_SUFFIXES)
                text = text[:-1] + suffix + text[-1] if suffix and text[-1] in ".?!" else text + suffix
        else:
            category, line = rng.choice(pool["fixed"])
            text = rng.choice(self.bank.NOISE_PREFIXES) + line
            if category in ("acknowledgement", "reaction", "chitchat", "filler") and not _asks(text):
                text += rng.choice(_CASUAL_SUFFIXES)
            text = _punctuate(rng, text)
        return (_cap(text) if rng.random() < 0.75 else text), category

    def noise_lines(self, n: int, split: str, seed: int = 0, distinct: bool = True) -> list[tuple[str, str]]:
        """``n`` noise lines. Distinct where the split's bank can manage it: the decorations
        multiply a few hundred lines into thousands of surface forms, but not without limit."""
        rng = _rng(self.seed, "noise", split, seed)
        out: list[tuple[str, str]] = []
        seen: set[str] = set()
        for _ in range(12 * n + 50):
            if len(out) >= n:
                break
            text, category = self.noise_line(rng, split)
            if distinct and text in seen:
                continue
            seen.add(text)
            out.append((text, category))
        while len(out) < n:                      # the bank is exhausted; repeats beat coming up short
            out.append(self.noise_line(rng, split))
        return out

    # ----- episodes ----------------------------------------------------------------------------------

    def _episode_questions(self, rng: random.Random, split: str, scene: _Scene, n: int,
                           chains: dict[str, list[_Fact]], chain: tuple[_Fact, _Fact, Subject, str] | None) -> list[dict]:
        """The questions of one episode: every kind the episode has material for, then the mix."""
        singles = [c[0] for c in chains.values() if len(c) == 1 and (chain is None or c[0] not in chain[:2])]
        updated = [c for c in chains.values() if len(c) > 1]
        available = {"single": bool(singles), "update": bool(updated), "idk": True, "twohop": chain is not None}
        kinds = [k for k in KINDS if available[k]]
        plan = list(kinds[:n])
        weights = [max(self.kind_mix.get(k, 0.0), 0.01) for k in kinds]
        while len(plan) < n:
            plan.append(rng.choices(kinds, weights)[0])
        rng.shuffle(plan)

        # A kind that has run out (every single fact already asked about, no untold attribute
        # left for an idk) gives its slot to another kind rather than losing it: an episode of
        # ten questions should have ten, whatever mix it took to get there.
        out: list[dict] = []
        asked: set = set()
        queue, stuck = list(plan), 0
        while queue and len(out) < n and stuck <= 4 * n + 20:
            kind = queue.pop(0)
            question = self._one_question(rng, split, scene, kind, singles, updated, chain, asked)
            if question is None:
                stuck += 1
                spare = [k for k in kinds if k != kind]
                if spare:
                    queue.append(rng.choices(spare, [max(self.kind_mix.get(k, 0.0), 0.01) for k in spare])[0])
                continue
            out.append(question)
        return out

    def _one_question(self, rng: random.Random, split: str, scene: _Scene, kind: str,
                      singles: list[_Fact], updated: list[list[_Fact]],
                      chain: tuple[_Fact, _Fact, Subject, str] | None, asked: set) -> dict | None:
        """One episode question of ``kind``, or ``None`` when the episode has nothing left to ask."""
        if kind == "twohop":
            if chain is None:
                return None
            bridge, second, anon, attr = chain
            if (anon.key, attr, "twohop") in asked:
                return None
            asked.add((anon.key, attr, "twohop"))
            return {"question": self._ask(rng, split, scene, anon, attr),
                    "answers": self.answers(attr, second.value), "kind": "twohop",
                    "support": [bridge.fid, second.fid], "stale_answers": [],
                    "_label": [second.subject.key, attr]}
        if kind == "idk":
            pair = self._idk_pair(rng, split, scene, asked)
            if pair is None:
                return None
            subject, attr = pair
            asked.add((subject.key, attr, "idk"))
            return {"question": self._ask(rng, split, scene, subject, attr),
                    "answers": [IDK], "kind": "idk", "support": [], "stale_answers": [],
                    "_label": [subject.key, attr]}
        chains = updated if kind == "update" else [[f] for f in singles]
        free = [c for c in chains if (c[-1].subject.key, c[-1].attr, kind) not in asked]
        if not free:
            return None
        versions = rng.choice(free)
        head, attr = versions[-1], versions[-1].attr
        asked.add((head.subject.key, attr, kind))
        answers = self.answers(attr, head.value)
        gold = {normalize_answer(a) for a in answers}
        stale = [f for old in versions[:-1] for f in self.answers(attr, old.value)
                 if normalize_answer(f) not in gold]
        return {"question": self._ask(rng, split, scene, head.subject, attr), "answers": answers,
                "kind": kind, "support": [head.fid], "stale_answers": list(dict.fromkeys(stale)),
                "_label": [head.subject.key, attr]}

    def _idk_pair(self, rng: random.Random, split: str, scene: _Scene, asked: set) -> tuple[Subject, str] | None:
        """Something about someone in the episode that the episode never says."""
        subjects = list(scene.subjects.values())
        for _ in range(60):
            if not subjects:
                return None
            subject = rng.choice(subjects)
            attrs = [a for a in self.attrs_for(subject)
                     if (subject.key, a) not in scene.told and (subject.key, a, "idk") not in asked]
            rng.shuffle(attrs)
            for attr in attrs[:6]:
                if all(not self._conflicts(subject, attr, s, a, idk=True) for s, a in scene.pairs):
                    return subject, attr
        return None

    def episode(self, n_facts: int = 10, n_noise: int = 8, n_updates: int = 2, n_questions: int = 6,
                *, seed: int = 0, split: str = "dev", index: int = 0) -> dict:
        """One conversation: facts, chit-chat and changes in the order they were said, then the
        questions asked afterwards. The shape is the end-to-end evaluator's contract
        (`docs/plan/endgame.md`, WP-E); ``supersedes`` names the fact line a change replaces.
        """
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        if n_facts < 1:
            raise ValueError("an episode needs at least one fact")
        rng = _rng(self.seed, "episode", split, seed, index)
        scene = _Scene()
        scene.max_subjects = max(5, n_facts // 6)
        chain = self._chain(rng, split, scene) if n_facts >= 4 else None
        facts: list[_Fact] = list(chain[:2]) if chain else []
        for _ in range(20 * n_facts + 40):
            if len(facts) >= n_facts:
                break
            pair = self._pick_pair(rng, split, scene, "any", None, None)
            if pair is None:
                continue
            fact = self._tell_line(rng, split, scene, *pair, any_attr=True)
            if fact is not None:
                facts.append(fact)
        if not facts:
            raise RuntimeError(f"episode {index} of {split}: no facts could be drawn")

        # Changes. The head of a chain can change again, which is how a fact gets three versions.
        # A chain is keyed by (subject, attribute), so the two halves of a conversational line
        # have a chain each and can be asked about, changed and scored apart while sharing a line.
        chains: dict[tuple[str, str], list[_Fact]] = {}
        for fact in facts:
            for part in _line_facts(fact):
                chains[(part.subject.key, part.attr)] = [part]
        heads = [f for f in facts if (chain is None or f not in chain[:2]) and self._changeable(f)]
        timeline: list[_Fact] = list(facts)
        for _ in range(max(0, n_updates)):
            if not heads:
                break
            i = rng.randrange(len(heads))
            base = heads[i]
            if base.sibling is not None:
                fact = self._tell_pair(rng, split, scene, base.subject, self._family(base.family),
                                       change=True, parent=base)
            else:
                drawn = self._next_value(rng, split, scene, base)
                if drawn is None:
                    heads.pop(i)
                    continue
                fact = self._tell(rng, split, scene, base.subject, base.attr, drawn[0], drawn[1], change=True)
                if fact is not None:
                    fact.parent = base
            if fact is None:
                heads.pop(i)
                continue
            for part in _line_facts(fact):
                chains[(part.subject.key, part.attr)].append(part)
            heads[i] = fact
            timeline.insert(rng.randrange(timeline.index(base) + 1, len(timeline) + 1), fact)

        for i, fact in enumerate(timeline, 1):   # ids follow the order the lines were said
            fact.fid = f"f{i}"
        for fact in timeline:
            fact.supersedes = fact.parent.fid if fact.parent is not None else None
            if fact.sibling is not None:         # one line, one id: the sibling rides along
                fact.sibling.fid, fact.sibling.supersedes = fact.fid, fact.supersedes

        lines = [{"type": "update" if f.parent is not None else "fact", "text": f.text,
                  "fact_id": f.fid, "supersedes": f.supersedes} for f in timeline]
        noise = self.noise_lines(max(0, n_noise), split, seed=seed * 1000 + index)
        inside = round(len(noise) * 0.6)
        for text, _category in noise[:inside]:
            lines.insert(rng.randrange(len(lines) + 1), {"type": "noise", "text": text, "fact_id": None, "supersedes": None})
        lines += [{"type": "noise", "text": text, "fact_id": None, "supersedes": None} for text, _ in noise[inside:]]
        for t, line in enumerate(lines):
            line["t"] = t
        lines = [{"t": ln["t"], "type": ln["type"], "text": ln["text"], "fact_id": ln["fact_id"],
                  "supersedes": ln["supersedes"]} for ln in lines]

        questions = self._episode_questions(rng, split, scene, max(0, n_questions), chains, chain)
        # Every question's (subject key, attribute), taken off always so the question dicts are
        # the ones they were; kept in ``meta`` only with ``line_labels`` (row A14 R5).
        question_labels = [q.pop("_label") for q in questions]
        meta = {"n_facts": sum(1 for ln in lines if ln["type"] == "fact"),
                "n_updates": sum(1 for ln in lines if ln["type"] == "update"),
                "n_noise": sum(1 for ln in lines if ln["type"] == "noise"),
                "templates": list(dict.fromkeys(scene.templates)),
                "values": list(dict.fromkeys(scene.used_values)),
                "names": list(dict.fromkeys(scene.used_names)),
                "invented": list(dict.fromkeys(scene.invented_strings))}
        meta.update(_conversational_meta(scene))
        if self.plain_frac:
            # Row A14 R4: which update lines are plain (no cue); absent at 0, so every default
            # episode is serialised as it was.
            meta["plain_updates"] = [f.fid for f in timeline if f.plain]
        if self.line_labels:
            # Row A14 R5: who and what each told line is about -- ``{fact id: [[subject key,
            # attribute], ...]}``, two pairs for a two-fact line -- and each question's pair, in
            # question order. The subject key is `Subject.key` ("my sister" and "my sister Anna"
            # are one person), so "another person's entry" is a key comparison.
            meta["line_labels"] = {f.fid: [[p.subject.key, p.attr] for p in _line_facts(f)] for f in timeline}
            meta["question_labels"] = question_labels
        episode = {"id": f"ep-{split}-{index:06d}", "split": split, "seed": seed,
                   "lines": lines, "questions": questions, "meta": meta}
        return validate_episode(episode)


# ----- told facts: the pieces the class hands to the builders -------------------------------------


def _line_facts(fact: _Fact) -> tuple[_Fact, ...]:
    """The facts one told line carries: itself, and its sibling when the line says two things."""
    return (fact,) if fact.sibling is None else (fact, fact.sibling)


def _conversational_meta(scene: _Scene) -> dict:
    """The conversational layer's bookkeeping, and nothing at all when it wrote nothing.

    Absent rather than empty on purpose: a build at ``conversational_frac=0`` must be the old
    corpus byte for byte, and ``meta`` is serialised into every task.

    ``pair_values`` is a second channel into ``told_leak_report``: the values a two-fact line
    carries are recorded apart from the rest so that a line smuggling a training name or value
    into an evaluation split is caught even though the line is a single string.
    """
    if not scene.families:
        return {}
    return {"families": list(dict.fromkeys(scene.families)),
            "pair_values": list(dict.fromkeys(scene.pair_values))}


# Two slices of ``told_bank.NOISE_SUFFIXES``, because "hi please" is not a thing anyone writes.
_POLITE_SUFFIXES = ("", "", " please", " thanks", " if that's okay")
_CASUAL_SUFFIXES = ("", "", "", "", " lol", " haha")
# Which noise lines end in a question mark. Written as two patterns because "what a day" and
# "how annoying" start like questions and are not; a bare heuristic on the first word put a
# question mark on both.
_ASKS_RE = re.compile(
    r"(?:ok|hey|um|so|right|alright|oh|well)?,?\s*"
    r"(?:how|what|why|when|where|which|who|whose|can|could|do|does|did|is|are|am|was|were|will|would|should|have|has"
    r"|any tips|any chance|you doing|you ever|having a|still awake|everything alright|busy day)\b", re.IGNORECASE)
_TELLS_RE = re.compile(r"(?:ok|hey|um|so|right|alright|oh|well)?,?\s*"
                       r"(?:what a |how annoying|how nice|do me a favour|have a good"
                       r"|can'?t complain|could be worse)", re.IGNORECASE)


def _asks(text: str) -> bool:
    return bool(_ASKS_RE.match(text)) and not _TELLS_RE.match(text)


def _punctuate(rng: random.Random, text: str) -> str:
    """End a chit-chat line the way a person would. Some lines keep no full stop at all, because
    half of what people type into a chat box has none and the gate must not learn otherwise."""
    if text[-1:] in (".", "!", "?", "…"):
        return text
    if _TELLS_RE.match(text):
        return text + rng.choice(("!", ".", "", "!"))
    if _asks(text):
        return text + "?"
    return text + rng.choice((".", ".", ".", "!", "", ""))


def _n_facts(rng: random.Random, need: int, n_distract: int) -> int:
    """How many facts one task carries: ``need`` supports plus distractors, 1 to 6 in all.
    Weighted towards the middle so most tasks have something to be distracted by."""
    lo, hi = need, max(need, min(6, need + 2 * max(0, n_distract)))
    counts = list(range(lo, hi + 1))
    weights = [1.0 if c == lo else 2.5 for c in counts]
    return rng.choices(counts, weights)[0]


# Row A14 R1's wide company (`ToldWorld.make_task`, ``wide``): the hard distractors are tried twice
# each before any other, and a task never holds more facts than the reader reads (``max_entries``).
COMPANY_MODES = ("same_subject", "same_attr", "same_subject", "same_attr")
COMPANY_MAX_FACTS = 8
COMPANY_DECOYS = (3, 7)


def _company_count(rng: random.Random, need: int, wide: tuple[int, int]) -> int:
    """How many decoys a wide-company task asks for beside its ``need`` support/version facts:
    uniform in ``wide``, capped so the task holds at most `COMPANY_MAX_FACTS`."""
    lo, hi = int(wide[0]), int(wide[1])
    return rng.randint(lo, max(lo, min(hi, COMPANY_MAX_FACTS - need)))


def _company_stats(kind: str, facts: Sequence[_Fact], support: Sequence[int], meta: dict,
                   wide: tuple[int, int]) -> dict:
    """What a wide-company task's decoys are, and whether it keeps the promise.

    A decoy is any fact that is neither support nor an earlier version of the asked value. It is
    **same-subject** when it (or the other half of its two-fact line) is about the asked person
    with another attribute, and **same-attribute** when it gives the asked attribute of somebody
    else. ``ok`` needs ``lo <= decoys <= hi``, one of each, and on a two-hop task the decoy chain
    (so both persons carry the asked attribute and only the bridge tells them apart).
    ``fact_pairs`` is, per fact line, every ``[subject key, attribute]`` it states, so a reader
    of the file can re-derive all of this without the generator."""
    asked, attr = meta["subject"], meta["attribute"]
    skip = set(support) | set(meta.get("versions", []))
    pairs = [[[f.subject.key, f.attr]] + ([[f.sibling.subject.key, f.sibling.attr]] if f.sibling is not None else [])
             for f in facts]
    decoys = [i for i in range(len(facts)) if i not in skip]
    same_subject = sum(1 for i in decoys if any(k == asked and a != attr for k, a in pairs[i]))
    same_attr = sum(1 for i in decoys if any(k != asked and a == attr for k, a in pairs[i]))
    ok = int(wide[0]) <= len(decoys) <= int(wide[1]) and same_subject >= 1 and same_attr >= 1
    if kind == "twohop":
        ok = ok and bool(meta.get("decoy_chain"))
    return {"ok": ok, "n_decoys": len(decoys), "same_subject": same_subject, "same_attr": same_attr,
            "fact_pairs": pairs}


def _interleave(rng: random.Random, sequences: Sequence[Sequence]) -> list:
    """One order that keeps the order within every sequence; longer ones go first more often."""
    pools = [list(s) for s in sequences if s]
    out: list = []
    while pools:
        i = rng.choices(range(len(pools)), [len(p) for p in pools])[0]
        out.append(pools[i].pop(0))
        if not pools[i]:
            pools.pop(i)
    return out


def validate_episode(episode: dict) -> dict:
    """Raise ``ValueError`` naming the episode and the rule it breaks; return it otherwise.

    The rules are the evaluator's: it replays ``lines`` in order into a memory, so a change
    must name a line it has already seen, and it scores ``questions`` against fact ids, so
    every id must exist.
    """
    eid = episode.get("id")

    def bad(msg: str) -> ValueError:
        return ValueError(f"episode {eid!r}: {msg}")

    if not isinstance(eid, str) or not eid:
        raise bad("id must be a non-empty string")
    if episode.get("split") not in SPLITS:
        raise bad(f"split {episode.get('split')!r} is not one of {SPLITS}")
    lines = episode.get("lines")
    if not isinstance(lines, list) or not lines:
        raise bad("lines must be a non-empty list")
    seen: dict[str, int] = {}
    for t, line in enumerate(lines):
        for key in ("t", "type", "text", "fact_id", "supersedes"):
            if key not in line:
                raise bad(f"line {t} has no {key!r}")
        if line["t"] != t:
            raise bad(f"line {t} carries t={line['t']!r}; lines are numbered from 0 in order")
        if line["type"] not in ("fact", "noise", "update"):
            raise bad(f"line {t} has type {line['type']!r}, not fact/noise/update")
        if not isinstance(line["text"], str) or not line["text"].strip() or "\n" in line["text"]:
            raise bad(f"line {t} text must be one non-empty line, got {line['text']!r}")
        if line["type"] == "noise":
            if line["fact_id"] is not None or line["supersedes"] is not None:
                raise bad(f"line {t} is noise and must carry no fact_id or supersedes")
            continue
        fid = line["fact_id"]
        if not isinstance(fid, str) or not fid:
            raise bad(f"line {t} is a {line['type']} and needs a fact_id")
        if fid in seen:
            raise bad(f"fact_id {fid!r} is used by lines {seen[fid]} and {t}")
        seen[fid] = t
        older = line["supersedes"]
        if line["type"] == "update":
            if older not in seen:
                raise bad(f"line {t} supersedes {older!r}, which is not an earlier fact line")
        elif older is not None:
            raise bad(f"line {t} is a fact and must not supersede {older!r}")
    for i, q in enumerate(episode.get("questions") or []):
        for key in ("question", "answers", "kind", "support", "stale_answers"):
            if key not in q:
                raise bad(f"question {i} has no {key!r}")
        if q["kind"] not in KINDS:
            raise bad(f"question {i} has kind {q['kind']!r}, not one of {KINDS}")
        if not q["answers"] or any(not isinstance(a, str) or not a.strip() for a in q["answers"]):
            raise bad(f"question {i} needs non-empty answers, got {q['answers']!r}")
        missing = [s for s in q["support"] if s not in seen]
        if missing:
            raise bad(f"question {i} is supported by {missing}, which no line carries")
        if q["kind"] == "idk":
            if q["support"] or q["answers"] != [IDK]:
                raise bad(f"question {i} is an idk and must have support [] and answers [{IDK!r}]")
        elif not q["support"]:
            raise bad(f"question {i} of kind {q['kind']!r} names no supporting line")
        if q["kind"] == "twohop" and len(q["support"]) != 2:
            raise bad(f"question {i} is a twohop and needs two supporting lines, got {q['support']}")
    return episode


# ----- told facts: the builders ---------------------------------------------------------------------

# facts, noise, updates, questions. Several sizes because A1 is about a handful of told facts
# and A4 about thousands, and a memory that works at ten entries can fail at a hundred.
EPISODE_SIZES: tuple[tuple[int, int, int, int], ...] = ((10, 8, 2, 6), (30, 24, 6, 12), (100, 80, 20, 24))
EPISODE_SHARES = (0.5, 0.3, 0.2)


def build_told(n_train: int, n_dev: int, n_test: int, seed: int = 0, leaky: bool = False,
               invented_frac: float = 0.15, n_distract: int = 3, kind_mix: dict[str, float] | None = None,
               world: "ToldWorld | None" = None, progress=None,
               conversational_frac: float = TOLD_CONVERSATIONAL_FRAC) -> tuple[list[Task], dict]:
    """The told-facts corpus. Returns ``(tasks, report)``; the report carries the pool, template
    and noise hold-out counts and is what the manifest quotes."""
    world = world or ToldWorld(seed=seed, leaky=leaky, invented_frac=invented_frac, kind_mix=kind_mix,
                               conversational_frac=conversational_frac)
    tasks: list[Task] = []
    for split, n in (("train", n_train), ("dev", n_dev), ("test", n_test)):
        if n > 0:
            tasks.extend(world.tasks(n, split, n_distract=n_distract, progress=progress))
    report = world.check_pools()
    report["noise"] = {s: {k: len(v) for k, v in world.noise[s].items()} for s in SPLITS}
    report["kind_mix"] = dict(world.kind_mix)
    report["invented_frac"] = world.invented_frac
    report["attributes"] = len(world.attributes)
    report["templates_per_attribute"] = {
        "statements_min": min(len(s["statements"]) for s in world.attributes.values()),
        "questions_min": min(len(s["questions"]) for s in world.attributes.values()),
        "with_update_phrasings": sum(1 for s in world.attributes.values() if s.get("updates")),
    }
    report["conversational"]["tasks_with_a_two_fact_line"] = {
        s: sum(1 for t in tasks if t.split == s and t.meta.get("families")) for s in SPLITS}
    report["conversational"]["families_used"] = dict(sorted(
        Counter(f for t in tasks for f in t.meta.get("families", [])).items()))
    return tasks, report


def build_episodes(world: ToldWorld, split: str, n: int, seed: int = 0, sizes=EPISODE_SIZES,
                   shares=EPISODE_SHARES, progress=None) -> tuple[list[dict], dict]:
    """``n`` episodes of one split, spread over the sizes by ``shares``."""
    counts = [int(round(n * s)) for s in shares[: len(sizes)]]
    counts[0] += n - sum(counts)
    out, index = [], 0
    for (n_facts, n_noise, n_updates, n_questions), count in zip(sizes, counts):
        for _ in range(max(0, count)):
            out.append(world.episode(n_facts, n_noise, n_updates, n_questions,
                                     seed=seed, split=split, index=index))
            index += 1
            if progress and index % 50 == 0:
                progress(f"  episodes {split}: {index}/{n}")
    report = {"n": len(out), "sizes": [list(s) for s in sizes], "per_size": counts,
              "lines": sum(len(e["lines"]) for e in out),
              "questions": sum(len(e["questions"]) for e in out),
              "questions_by_kind": dict(sorted(Counter(q["kind"] for e in out for q in e["questions"]).items())),
              "lines_by_type": dict(sorted(Counter(ln["type"] for e in out for ln in e["lines"]).items())),
              "families_used": dict(sorted(Counter(f for e in out for f in e["meta"].get("families", [])).items()))}
    return out, report


def build_gate_data(tasks: Iterable[Task], world: ToldWorld | None = None, split: str = "train",
                    seed: int = 0, episodes: Iterable[dict] = (), question_share: float = 0.4,
                    limit: int | None = None) -> tuple[list[dict], dict]:
    """Rows ``{"text", "label", "source"}`` for the trained worth score (A5).

    Label 1 is a storable fact: a told statement or change, a SQuAD/HotpotQA/bAbI sentence.
    Label 0 is everything a memory should let past: chit-chat, and **questions**, because a
    question is not a fact and a gate that stores them fills the buffer with the things it was
    asked. The two labels are balanced, since the threshold is chosen against a cost ratio
    (`docs/plan/endgame.md`, decision 9) and not against the prior: ``question_share`` of the
    negatives are questions and chit-chat is the rest, repeating once the split's noise bank has
    no more distinct surface forms (``noise_distinct`` in the report says when).
    """
    facts: dict[str, str] = {}
    questions: dict[str, str] = {}
    noise: dict[str, str] = {}
    for task in tasks:
        if task.split != split:
            continue
        for text in task.facts:
            facts.setdefault(text, task.source)
        questions.setdefault(task.question, task.source)
    for episode in episodes:
        if episode.get("split") != split:
            continue
        for line in episode["lines"]:
            (noise if line["type"] == "noise" else facts).setdefault(line["text"], "told")
        for q in episode["questions"]:
            questions.setdefault(q["question"], "told")
    rng = _rng(seed, "gate", split)
    fact_rows = sorted(facts.items())
    rng.shuffle(fact_rows)
    if limit is not None and len(fact_rows) > limit // 2:
        # Capped per source before the total, or SQuAD's hundreds of thousands of sentences
        # would be the whole positive class and the gate would be scored on Wikipedia.
        by_source: dict[str, list] = {}
        for row in fact_rows:
            by_source.setdefault(row[1], []).append(row)
        share = max(1, (limit // 2) // max(1, len(by_source)))
        kept = [r for rows in by_source.values() for r in rows[:share]]
        spare = [r for rows in by_source.values() for r in rows[share:]]
        rng.shuffle(spare)
        fact_rows = kept + spare[: max(0, limit // 2 - len(kept))]
        rng.shuffle(fact_rows)
    n_fact = len(fact_rows)
    question_rows = sorted(questions.items())
    rng.shuffle(question_rows)
    question_rows = question_rows[: round(question_share * n_fact)]
    n_noise = max(0, n_fact - len(question_rows))
    noise_rows = sorted(noise.items())
    rng.shuffle(noise_rows)
    noise_rows = noise_rows[:n_noise]
    if world is not None and len(noise_rows) < n_noise:
        # The bank's distinct surface forms run out well before a split of this size is filled
        # (about 30k of them for train), so the tail repeats. A repeated line is a weight, not a
        # fact, and ``noise_distinct`` says how many there really are.
        noise_rows += [(t, "noise") for t, _ in world.noise_lines(n_noise - len(noise_rows), split, seed=seed + 7)]
    rows = [{"text": t, "label": 1, "source": s} for t, s in fact_rows]
    rows += [{"text": t, "label": 0, "source": s} for t, s in question_rows + noise_rows]
    rng.shuffle(rows)
    report = {"n": len(rows), "positives": n_fact, "negatives": len(rows) - n_fact,
              "by_source": {}, "questions": len(question_rows), "noise": len(noise_rows),
              "noise_distinct": len({t for t, _ in noise_rows})}
    for row in rows:
        cell = report["by_source"].setdefault(row["source"], {"0": 0, "1": 0})
        cell[str(row["label"])] += 1
    return rows, report


def told_leak_report(tasks: Iterable[Task], episodes: Iterable[dict] = (), assert_disjoint: bool = True) -> dict:
    """What the told splits share, as booleans with the counts they were computed from.

    Five claims, each checked from the strings the generator recorded: the splits share no
    **value**, no **name**, no **template**, no **invented string** and no **pair value** --
    the last being the two strings a conversational line carries at once ("My dog is a whippet
    named Quillon"), recorded on their own so that a two-fact line smuggling a training string
    into an evaluation split is caught even though the line is a single string. A sixth is
    checked against the text itself rather than against the bookkeeping -- no evaluation name
    occurs as a word anywhere in the training sentences -- so a generator that forgot to record
    a name is caught here and not believed. ``LeakError`` is raised, never warned.
    """
    fields = ("values", "names", "templates", "invented", "pair_values")
    used = {s: {f: set() for f in fields} for s in SPLITS}
    tokens = {s: set() for s in SPLITS}
    texts = {s: 0 for s in SPLITS}
    unsaid: list[str] = []

    def absorb(split: str, meta: dict, lines: Iterable[str]) -> None:
        bucket = used[split]
        bucket["values"] |= {fold(v) for v in meta.get("values", [])}
        bucket["names"] |= {fold(v) for v in meta.get("names", [])}
        bucket["templates"] |= set(meta.get("templates", []))
        bucket["invented"] |= {fold(v) for v in meta.get("invented", [])}
        bucket["pair_values"] |= {fold(v) for v in meta.get("pair_values", [])}
        lines = list(lines)
        for text in lines:
            tokens[split] |= word_tokens(text)
            texts[split] += 1
        # The two-fact lines are the one place a string is recorded for a *line* rather than for
        # a sentence of its own, so the recording is checked against the text here: a pair value
        # nobody said would be a hole in the bookkeeping the cross-split check reads.
        pair_values = meta.get("pair_values", [])
        if pair_values:
            said = fold(" | ".join(lines))
            unsaid.extend(v for v in pair_values if fold(v) not in said)

    for task in tasks:
        if task.source == "told" and task.split in used:
            absorb(task.split, task.meta, list(task.facts) + [task.question])
    for episode in episodes:
        if episode.get("split") in used:
            absorb(episode["split"], episode.get("meta", {}),
                   [ln["text"] for ln in episode["lines"]] + [q["question"] for q in episode["questions"]])

    pairs = (("train", "dev"), ("train", "test"), ("dev", "test"))
    report: dict = {"counts": {}, "overlaps": {}, "texts_scanned": texts}
    problems: list[str] = []
    for field_name in fields:
        mine = {s: used[s][field_name] for s in SPLITS}
        # A two-fact line carries a name *and* a value, so its strings are checked against the
        # whole of another split's bookkeeping rather than against its two-fact lines alone.
        against = ({s: used[s]["values"] | used[s]["names"] for s in SPLITS}
                   if field_name == "pair_values" else mine)
        report["counts"][field_name] = {s: len(mine[s]) for s in SPLITS}
        shared = {f"{a}_{b}": sorted((mine[a] & against[b]) | (mine[b] & against[a])) for a, b in pairs}
        report["overlaps"][field_name] = {k: len(v) for k, v in shared.items()}
        report[f"{field_name}_disjoint"] = not any(shared.values())
        for key, values in shared.items():
            if values:
                problems.append(f"{len(values)} {field_name} in both {key}: e.g. {values[:5]}")
    # An invented company is "Zorvik Logistics"; only its head is invented, and the tail is a
    # closed-class word every split shares, so the text check looks for the head alone.
    coined = {s: used[s]["names"] | {v.split()[0] for v in used[s]["invented"] if v} for s in SPLITS}
    in_text = {}
    for a, b in pairs:
        both = sorted(coined[a] & tokens[b]) + sorted(coined[b] & tokens[a])
        in_text[f"{a}_{b}"] = len(both)
        if both:
            problems.append(f"{len(both)} name(s) of one split occur in the text of the other ({a}/{b}): e.g. {sorted(set(both))[:5]}")
    report["overlaps"]["names_in_other_split_text"] = in_text
    report["names_absent_from_other_split_text"] = not any(in_text.values())
    report["pair_values_all_said"] = not unsaid
    if unsaid:
        problems.append(f"{len(unsaid)} value(s) of a two-fact line occur in no line of their own "
                        f"task or episode: e.g. {sorted(set(unsaid))[:5]}")
    report["checked"] = sorted(k for k in report if k.endswith("_disjoint") or k.endswith("_text")
                               or k.endswith("_said"))
    report["all_disjoint"] = not problems
    if problems and assert_disjoint:
        raise LeakError("the told splits are not held out: " + "; ".join(problems[:4]))
    return report
