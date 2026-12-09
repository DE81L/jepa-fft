"""The memory route of decision 63 (2026-10-25): every exchange kept word for word, a dense + BM25 hybrid search over
them, and the base model with thinking reading what the search found, told to say when the notes do not say.

It is A55-simple's arm R3 (`scripts/a55_simple.py`), which on A55's sealed set met bar E where the shipped ask route
never has: E1 0.782 [0.690, 0.862] and E2 0.80, against bars of 0.70 (`docs/log/a55-simple-sealed-judged.json`;
87 answerable and 10 never-told questions, so the intervals are wide). Judged R3 is weak on counting, dates and facts
split over sentences. `tests/test_mind_simple.py` checks that the prompt here is R3's prompt, byte for byte.

What it replaces is the ask route's reader and its checks, and nothing else: a turn the router sends to ask is answered
here (`Mind.ask_many`, ``Mind.simple``); every other route, the chat route included, is as it was. Numpy only: the
encoder's key function and the model's generate function are passed in.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

from .when import MONTHS, WEEKDAYS

K = 8                 # R3's search shows the 8 best exchanges ...
HISTORY = 3           # ... and the current session's last 3 (the shipped --history 6 is six turns)
RRF_C = 60
DECLINE_LINE = "Answer from these notes. If they do not say, say you don't know."
# a55_simple's R3U line, fixed there before any R3U reply: the later of two notes holds.
UPDATE_LINE = "Where a later note changes, adds to or calls off what an earlier one said, go by the later note."
WORD = re.compile(r"[a-z0-9]+")
SHOWN_THINKING = re.compile(r"\[thinking\].*?(?:\[/thinking\]|\Z)", re.S)
SIMPLE = "simple"
MEMORY_MODES = ("latent", SIMPLE)


def when(at: datetime) -> str:
    """"Sunday 1 March 2026, 21:10", as `docs.when_text` writes it (English names whatever the locale). Not imported
    from there: docs imports the bridge, which imports system, which imports this module."""
    return f"{WEEKDAYS[at.weekday()].title()} {at.day} {MONTHS[at.month - 1].title()} {at.year}, {at:%H:%M}"


def tokens(text: str) -> list[str]:
    return WORD.findall(str(text).lower())


def plain_reply(text) -> str:
    """A reply as R3 kept the arm's own answers for the turns after them (`a52_eval.answer_text`): think blocks removed
    by the product's rule (`bridge.split_thinking`, which is `bench_product.strip_thinking_all`'s), then the stream's
    shown thinking, markdown bold, code ticks and heading marks dropped."""
    from .bridge import split_thinking      # here, not at the top: bridge imports system, which imports this module

    s = SHOWN_THINKING.sub(" ", split_thinking(str(text or ""))[1]).replace("**", "").replace("`", "")
    return re.sub(r"(?m)^\s*#{1,6}\s*", "", s).strip()


def bm25_scores(docs: list[list[str]], query: list[str], k1: float = 1.2, b: float = 0.75) -> np.ndarray:
    """Okapi BM25 of ``query`` against each tokenised doc, its idf from these docs alone (one store is its corpus)."""
    n = len(docs)
    if n == 0:
        return np.zeros(0)
    df = Counter(t for d in docs for t in set(d))
    avg = sum(len(d) for d in docs) / n or 1.0
    out = np.zeros(n)
    for i, d in enumerate(docs):
        tf = Counter(d)
        for t in set(query):
            if t in tf:
                idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                out[i] += idf * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * len(d) / avg))
    return out


def rank(scores) -> list[int]:
    return sorted(range(len(scores)), key=lambda i: (-float(scores[i]), i))


def rrf(*rankings: list[int], c: int = RRF_C) -> list[int]:
    score = defaultdict(float)
    for r in rankings:
        for pos, i in enumerate(r):
            score[i] += 1.0 / (c + pos + 1)
    return sorted(score, key=lambda i: (-score[i], i))


def pick_hybrid(rows: list[dict], scores, session: int, question: str, *, k: int = K,
                history: int = HISTORY) -> list[int]:
    """The exchanges shown: the session's last ``history``, and the ``k`` best of the rest by reciprocal-rank fusion
    of the dense ranking and BM25 over each exchange's words, together in the conversation's order."""
    recent = [i for i, r in enumerate(rows) if r["session"] == session][-history:] if history > 0 else []
    held = set(recent)
    dense = [i for i in rank(scores) if i not in held]
    bm = [i for i in rank(bm25_scores([tokens(r["user"] + " " + (r["reply"] or "")) for r in rows], tokens(question)))
          if i not in held]
    return sorted(held | set(rrf(dense, bm)[:k]))


def words(row: dict, dates: bool = False) -> str:
    """What the person said, and with ``dates`` the days its date phrases fix written beside them, counted from the day
    it was said (`dates.annotate`, a55_simple's R3D). A row seeded from the told archive keeps its words bare: its date
    is the memory file's last save, not the day the words were said, and would resolve them wrong."""
    if not dates or row.get("before"):
        return row["user"]
    from .dates import annotate

    return annotate(row["user"], row["at"])


def item(row: dict, dates: bool = False) -> str:
    """One exchange as R3 shows it (A55's Co format). A row seeded from the told archive (`ExchangeStore.seed`) reads
    as told before its date, since that date is only a bound."""
    at = when(row["at"])
    if row.get("before"):
        return f"Before {at}, the person told you: {row['user']}"
    if row["reply"]:
        return f"On {at} the person said: {words(row, dates)}\nAnd you replied: {row['reply']}"
    return f"The person told you on {at}: {words(row, dates)}"


def note(row: dict, dates: bool = False) -> str:
    """One exchange as the chat route's memory list shows it (P5, `SimpleAnswerer.notes`): what the person said,
    dated as `item` dates it. The reply is left out: the chat route shows its own past replies through its self slot
    (row A33 v5), and the product's longest replies are the chat route's own."""
    at = when(row["at"])
    return f"{'Before' if row.get('before') else 'On'} {at}: {words(row, dates)}"


def prompt(rows: list[dict], picked: list[int], question: str, now: datetime, *, dates: bool = False,
           update: bool = False) -> str:
    """R3's prompt: the date, the shown exchanges, the decline line, the question. ``dates`` is a55_simple's R3D (the
    person's date phrases resolved, `words`); ``update`` its R3U (`UPDATE_LINE` before the decline line)."""
    body = "\n\n".join([f"[{when(now)}]", *(item(rows[i], dates) for i in picked)])
    return body + (f"\n\n{UPDATE_LINE}" if update else "") + f"\n\n{DECLINE_LINE}\n\nPerson: {question}"


class ExchangeStore:
    """Every exchange in the order it happened: the person's words, the reply after them (None until there is one),
    when, and in which session (one chat process is one session). A JSONL file beside the memory file, the person's
    words kept exactly; the keys are recomputed from the words when the store is opened."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path else None
        self.rows: list[dict] = []
        self._keys: list[tuple[np.ndarray, np.ndarray]] = []
        if self.path is not None and self.path.exists():
            # newlines alone: str.splitlines also splits at U+0085 and U+2028, which json.dumps(ensure_ascii=False)
            # leaves raw inside a string (the Exercism reader's crash of 2026-11-04)
            for line in self.path.read_text(encoding="utf-8").split("\n"):
                if line.strip():
                    r = json.loads(line)
                    self.rows.append({**r, "at": datetime.fromisoformat(r["at"])})
        self.session = max((r["session"] for r in self.rows), default=-1) + 1

    def add(self, user: str, reply: str | None, at: datetime | None = None) -> None:
        """``at`` is the Mind's clock (chat.py passes it); without one, the local time, as `system.local_now` reads
        it. Never UTC: the route dates its question in the Mind's zone, and an exchange dated in another one reads
        as another day (the demo of 2026-10-26: notes at "Sunday 25 October, 16:51" under "Monday 26 October")."""
        self.rows.append({"user": str(user), "reply": reply, "at": at or datetime.now().astimezone(),
                          "session": self.session})

    def seed(self, archive: dict, at: datetime) -> int:
        """Decision 64's migration: a store begun beside a memory that was told things before it starts with them, or
        every question the route answers about them is answered from nothing. Each live, unretired entry of the
        memory's told archive (`memory.read_told_archive`, decision 38: every sentence told since 2026-10-04, by id,
        the order they were told in) becomes an exchange with no reply, in a session before the first, dated ``at``
        (the memory file's last save: an entry keeps ticks, not dates) and marked ``before`` (`item`). A retired entry
        is a value a later correction superseded, which the memory no longer recalls, so it is left out. Only an
        empty store is seeded. Returns how many rows were added."""
        if self.rows:
            return 0
        told = [e for e in archive["entries"] if not e["retired"] and str(e["text"] or "").strip()]
        self.rows = [{"user": str(e["text"]), "reply": None, "at": at, "session": -1, "before": True} for e in told]
        return len(told)

    def save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text("".join(json.dumps({**r, "at": r["at"].isoformat()}, ensure_ascii=False) + "\n"
                               for r in self.rows), encoding="utf-8")
        tmp.replace(self.path)

    def keys(self, key_fn) -> tuple[np.ndarray, np.ndarray]:
        """Every exchange's user-turn key and reply key (the user key where there is no reply), computed once."""
        new = self.rows[len(self._keys):]
        if new:
            users = key_fn([r["user"] or (r["reply"] or "") for r in new])
            replies = key_fn([r["reply"] or r["user"] or "" for r in new])
            self._keys += list(zip(users, replies))
        if not self._keys:
            return np.zeros((0, 1)), np.zeros((0, 1))
        return np.stack([u for u, _ in self._keys]), np.stack([r for _, r in self._keys])


def seed_from_memory(store: ExchangeStore, memory_path) -> int:
    """`ExchangeStore.seed` from the memory file at ``memory_path``: its told archive, dated by the file's last save.
    Only the file's header and scalar columns are read (`read_told_archive`)."""
    from .memory import read_told_archive

    path = Path(memory_path)
    return store.seed(read_told_archive(path), datetime.fromtimestamp(path.stat().st_mtime).astimezone())


class SimpleAnswerer:
    """A question answered from the store: the hybrid search, R3's prompt, and ``generate`` (the base model, adapters
    off, thinking on, the shipped budget). ``key_fn`` maps texts to unit-length keys (the product's bge-small key);
    ``generate`` maps a list of prompts to a list of answers with the thinking removed. ``dates`` and ``update`` are
    a55_simple's R3D and R3U (`prompt`); off, both, the prompt is R3's byte for byte."""

    def __init__(self, store: ExchangeStore, key_fn, generate, *, k: int = K, history: int = HISTORY,
                 dates: bool = False, update: bool = False) -> None:
        self.store, self.key_fn, self.generate, self.k, self.history = store, key_fn, generate, k, history
        self.dates, self.update = dates, update

    def build(self, question: str, now: datetime | None = None) -> tuple[str, list[int]]:
        rows = self.store.rows
        now = now or datetime.now().astimezone()
        if not rows:
            return prompt([], [], question, now, update=self.update), []
        user, reply = self.store.keys(self.key_fn)
        q = np.asarray(self.key_fn([question])[0])
        scores = np.maximum(user @ q, reply @ q)
        picked = pick_hybrid(rows, scores, self.store.session, question, k=self.k, history=self.history)
        return prompt(rows, picked, question, now, dates=self.dates, update=self.update), picked

    def notes(self, question: str) -> list[str]:
        """P5: what a chat turn is shown from the store in place of the latent memory's reconstructions
        (`system.Mind._simple_notes`). R3's hybrid picks for ``question`` without the session's last ``history``,
        which are in the chat route's window already, written by `note`, oldest first. Empty on an empty store."""
        rows = self.store.rows
        if not rows:
            return []
        user, reply = self.store.keys(self.key_fn)
        q = np.asarray(self.key_fn([question])[0])
        picked = pick_hybrid(rows, np.maximum(user @ q, reply @ q), self.store.session, question, k=self.k,
                             history=self.history)
        recent = set([i for i, r in enumerate(rows) if r["session"] == self.store.session][-self.history:]
                     if self.history > 0 else [])
        return [note(rows[i], self.dates) for i in picked if i not in recent]

    def probe(self, question: str) -> float:
        """The closest exchange's cosine to ``question`` (the higher of its user turn's and its reply's), 0 on an
        empty store: what v1.4's router reads to tell a memory question from a world one (`system.whole_turn_plan_v14`).
        Nothing is generated."""
        if not self.store.rows:
            return 0.0
        user, reply = self.store.keys(self.key_fn)
        q = np.asarray(self.key_fn([question])[0])
        return float(np.maximum(user @ q, reply @ q).max())

    def probe_words(self, question: str) -> float:
        """The best BM25 score of ``question`` over the store's exchanges (R3's lexical half, `bm25_scores`), 0 on an
        empty store: a word the question shares with what was told, weighted by how rare it is in this store."""
        if not self.store.rows:
            return 0.0
        docs = [tokens(r["user"] + " " + (r["reply"] or "")) for r in self.store.rows]
        return float(bm25_scores(docs, tokens(question)).max())

    def answer(self, question: str, now: datetime | None = None) -> tuple[str, list[int]]:
        text, picked = self.build(question, now)
        return str(self.generate([text])[0]).strip(), picked
