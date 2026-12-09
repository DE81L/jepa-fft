"""Row A14 R1: replayed suite state from **train** episodes, as reader training examples.

`scripts/train_reader.py` reads it with ``--replay-*`` (about 40 % of R1's mix, pre-registered in
`docs/plan/endgame.md` row A14, 2026-09-28). The shipped reader was trained on contexts of one
fact plus at most three; the suite hands it 4-8 recalled entries, in the order recall and the hop
left them, as stored latents. This module rebuilds that state and turns it into ``qa`` examples:

* **Which contexts.** Each question's ``recalled_ids`` in the committed label runs
  (``docs/log/a31-labels-train-{hopoff,step0}-records.jsonl``: the hop-off arm and the hop fired at
  step 0, told episodes, system arm ``true``), in the order the reader read them. A context both
  arms share is kept once (`plan_rows`).
* **Which latents.** Nothing is stored: each episode's memory is rebuilt as the label run built it
  (`train_call.build_mind`: the worth gate and its thresholds, ``tell_many`` of the episode's
  lines, one ``sleep``), exactly as `scripts/train_call.py` replays for the call head, and the
  entries are read back by id. Every entry the call dump hashed for that episode is checked
  (`eval_mind.latent_sha1`); a context touching a mismatched or missing entry is dropped, and more
  than 1 % of checked entries mismatched raises `train_call.ReplayMismatch` -- R1's K0.
* **Targets.** ``I don't know`` on an idk question; the gold answer where **every** support fact
  was in the context (``support_recalled_all``); a told question with incomplete support is
  skipped (counted) -- its right answer is not in what the reader was given.
* **Upweighting.** The train analogues of the three failures R1 exists for, defined from these
  train records only (test's failures are never read): ``twohop_recalled_failed`` (two-hop, all
  support in context, F1 0), ``told_recalled_refused`` (a told question, all support in context,
  refused -- M2) and ``cross`` (a wrong unrefused answer found in a told line that is neither
  support nor superseded -- M3, `rescore_records.attribute`). A context in any bucket is repeated
  ``upweight`` times (3) in its window -- except idk rows, which stay at 1 (pinned 2026-09-29).
* **R2's per-bucket weights** (row A14, "R2, pre-registered 2026-09-29"). ``weights`` maps a bucket
  to its repeat count (`parse_weights`: ``update=3,cross=3,twohop_recalled_failed=1,...``); a row
  takes the largest weight of its buckets, idk rows stay at 1. Without it the weights are R1's
  (every R1 bucket at ``upweight``), so R1's stream is unchanged. R2 adds the **update bucket**: an
  update question whose support is all in the context **and** a context entry that carries a
  superseded line of it (`rescore_records.read_episode_lines`' transitive ``superseded``) and is not
  itself a support entry. Which entry holds which line is known only once the episode's memory is
  rebuilt -- an update written over its old value in the fast buffer keeps the old entry id, and
  then the old value is gone and the row is not in the bucket -- so the bucket is resolved in
  `ReplaySource.gather`, and its counts and the weighted update share are the realised ones
  (`ReplaySource.tally`). The plan reports the plan-time bound (update rows with a superseded line).

* **R4's live replay** (row A14, "R4, pre-registered 2026-09-29"; `LiveReplaySource`): fresh train
  episodes with no records at all. Each is rebuilt as the suite builds it (`rebuild_live`) and each
  question's context is its **first look** (`first_looks`, k=4, `Mind.order`); targets as above.
  ``order_necessary`` rows (both versions in context, no entry carrying a change cue) are counted.
  Its K0 is `scripts/r4_live_k0.py` (the rebuild reproduces the label runs' recalls).
* **R5** (row A14, "R5, pre-registered 2026-09-29"): two more live buckets, ``contrast``
  (`contrast_row`: a newer entry sharing the subject or the attribute after the gold one, from the
  draw's own ``meta.line_labels``, `read_labels`) and ``twohop``; and a **rate** (`thin`): each
  row is put in the stream ``weight x rate`` times in expectation (the integer part, plus one with
  the fractional part's probability, seeded per episode), so the weights keep their ratios while
  a weighted row appears about once and the stream turns over more episodes. At rate 1 it is R4's
  stream, example for example. The tally reports what **reached** a micro-batch: distinct episodes,
  unique rows per bucket, and the realised share of each kind.
* **R6** (row A14, "R6, pre-registered 2026-09-29"): **hop-built two-hop rows** (``hop_built``,
  `suite_hops`). R5's live two-hop rows were first looks, so none held a hop-added entry, while the
  suite answers two-hop questions from the context its call route builds. With ``hop`` set, every
  live two-hop question whose first look recalled something is also looked at as the suite looks:
  the call head scores the first look at step 0 and, at or above ``tau``, the learned hop fetches
  (``hop_k`` 2, floor 0.1, the rebuild layout, ``hop_max`` 1) -- `Mind._read_during` itself, cut
  to one decoded token. Under the call rule a row fires at step 0 or never (`reader.FireRule`), so
  the context after step 0 is the context of the whole answer: this is the suite's first-look
  context exactly, not an approximation of it. A question that called and gained an entry is a
  second row beside R5's (``row_id`` ``<qid>#hop``), gold when its whole support is in the
  post-hop context and skipped (counted) when not. Hop-free two-hop rows stay exactly as in R5.
  Pinned before any run: the **second look's** context too (``<qid>#hop2``) -- a two-hop that called
  and whose first answer refused is re-asked by `Mind._look_again` at ``max_entries - hop_k`` with
  the hop firing, which is where the suite's persistent two-hop refusals end. Refusal is the
  reader's, so in training it is the model being trained that refuses.

Numpy-only at import (torch is reached through the model it is handed).
"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import train_call as TC  # noqa: E402  the replay's Mind, hash and mismatch rule, imported rather than copied
from rescore_records import attribute, read_episode_lines  # noqa: E402  M3's own definition of a decoy answer

IDK = "I don't know"
BUCKETS = ("twohop_recalled_failed", "told_recalled_refused", "cross")
# R2's bucket, resolved at rebuild time (`resolve_update`), not from the record alone.
UPDATE = "update"
# R4's live-replay bucket (pinned 2026-09-29): old and new version both in the first look and no
# entry of it carrying a change cue (`live_rows`); only order can decide these rows.
ORDER_NECESSARY = "order_necessary"
# Row A14 R5's live-replay buckets ("R5, pre-registered 2026-09-29"): ``contrast`` -- after the
# gold support entry in the context, a newer entry sharing its subject or its attribute (amended),
# which the answer must ignore (`contrast_row`, from the generator's labels); ``twohop`` -- every
# live two-hop row, so its share of the stream can be weighted back up.
CONTRAST = "contrast"
TWOHOP = "twohop"
# Row A14 R6's bucket: a two-hop row whose context is the suite's post-hop look (`suite_hops`). It
# carries ``twohop`` too, so it takes the two-hop weight; this bucket only counts it.
HOP_BUILT = "hop_built"
# Row A14 R7a's bucket ("R7, pre-registered 2026-09-30"): an update row of R2's update bucket (old
# and new version both in the context) whose support line is **one sentence** (the splitter's
# count, `r2_gate.support_sentences`' rule) and **carries a change cue** -- the shape R6 regressed
# on. Without a weight for it a row's weight is what it was, so every earlier stream is unchanged.
ONE_SENTENCE = "one_sentence"
ALL_BUCKETS = (*BUCKETS, UPDATE, ORDER_NECESSARY, CONTRAST, TWOHOP, HOP_BUILT, ONE_SENTENCE)
# The shipped call route's threshold (`docs/log/a14k-metrics-call.json`, ``call:0.095211``). R6
# builds its hop contexts at it: the pilot's own tau is fitted only after the pilot has trained.
SHIPPED_CALL_TAU = 0.095211
# The three row classes the live tally reports weighted shares of.
LIVE_CLASSES = ("order_necessary", "update_cued", "other")
UPWEIGHT = 3


def parse_weights(spec) -> dict[str, int]:
    """``"update=3,cross=3"`` (or a list of such items) -> ``{bucket: repeats}``; a bucket this
    module does not define, a repeat below 1 or a bucket named twice is refused."""
    items = [spec] if isinstance(spec, str) else list(spec)
    out: dict[str, int] = {}
    for item in (p.strip() for s in items for p in str(s).split(",")):
        if not item:
            continue
        name, sep, value = item.partition("=")
        name = name.strip()
        if not sep or name not in ALL_BUCKETS:
            raise ValueError(f"replay weight {item!r}: want <bucket>=<int> with bucket in {ALL_BUCKETS}")
        if name in out:
            raise ValueError(f"replay weight for {name!r} given twice")
        w = int(value)
        if w < 1:
            raise ValueError(f"replay weight {item!r}: a repeat count is at least 1 (0 would drop rows silently)")
        out[name] = w
    if not out:
        raise ValueError("no replay weights given")
    return out


def default_weights(upweight: int = UPWEIGHT) -> dict[str, int]:
    """R1's weighting as a table: every R1 bucket at ``upweight``, the update bucket at 1."""
    return {**{b: int(upweight) for b in BUCKETS}, UPDATE: 1}


def read_units(path) -> dict:
    """``{unit id: eval_mind.Unit}`` from a **train** episodes file; any other split is refused,
    because R1 designs on train and never on the sets it is judged on."""
    from eval_mind import read_episodes  # noqa: PLC0415

    splits = Counter()
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                splits[json.loads(line).get("split")] += 1
    if set(splits) - {None, "train"}:
        raise ValueError(f"{path} holds {dict(splits)}: the replay reads train episodes only")
    return {u.uid: u for u in read_episodes(path)}


def read_records(paths: dict[str, str]) -> dict[str, list[dict]]:
    """``{arm tag: [record, ...]}``: the system arm (``arm == "true"``) of told episode questions."""
    out = {}
    for tag, path in paths.items():
        with open(path, encoding="utf-8") as fh:
            out[tag] = [r for r in (json.loads(x) for x in fh if x.strip())
                        if r.get("arm") == "true" and r.get("source") == "told"]
    return out


def buckets_of(rec: dict, ctx: dict | None) -> list[str]:
    """The failure buckets one train record falls in (`BUCKETS`), from the record alone."""
    got = []
    if rec["kind"] == "twohop" and rec.get("support_recalled_all") == 1.0 and float(rec["f1"]) == 0.0:
        got.append("twohop_recalled_failed")
    if rec["kind"] != "idk" and rec.get("support_recalled_all") == 1.0 and float(rec["abstained"]) == 1.0:
        got.append("told_recalled_refused")
    if ctx is not None and attribute(rec, ctx)["bucket"] == "cross":
        got.append("cross")
    return got


def weight_of(kind: str, buckets, weights: dict[str, int]) -> int:
    """The largest weight among a row's buckets (1 in none) -- and 1 for **every idk row**
    (pinned 2026-09-29): 1,258 of the 2,750 upweighted train rows were idk refusals, and tripling
    them would push against the M2 target, a told fact refused."""
    if kind == "idk":
        return 1
    return max([int(weights.get(b, 1)) for b in buckets] + [1])


def resolve_update(row: dict, unit, line_entries: list[set], context: set[int]) -> bool:
    """R2's update bucket for one row, once the episode's memory is rebuilt: an update question
    whose support entries are all in ``context`` and which also holds an entry of a superseded
    line that is not a support entry. ``line_entries[i]`` are the entry ids line ``i`` was written
    to (`Mind.tell_many`); an update overwritten in place shares its old line's id, which is why
    the support entries are taken out before the superseded ones are looked for."""
    if row["kind"] != "update" or not row.get("superseded_facts"):
        return False
    support = {e for i in unit.lines_of(row["support_facts"]) for e in line_entries[i]}
    if not support or not support <= context:
        return False
    older = {e for i in unit.lines_of(row["superseded_facts"]) for e in line_entries[i]} - support
    return bool(older & context)


def plan_rows(records: dict[str, list[dict]], units: dict, lines: dict, *, upweight: int = UPWEIGHT,
              weights: dict[str, int] | None = None) -> tuple[list[dict], dict]:
    """Training rows from the records, and a tally of everything left out and why.

    A row is ``qid, unit, kind, question, entry_ids, target, idk, buckets, weight, arms,
    support_facts, superseded_facts``. ``weights`` (R2) replaces R1's single ``upweight``; the
    update bucket is not known here (`resolve_update`), so a row's weight may still rise at
    rebuild. The order is deterministic: records in file order, the first arm first."""
    weights = default_weights(upweight) if weights is None else dict(weights)
    rows: dict[tuple, dict] = {}
    tally = Counter()
    for tag, recs in records.items():
        for rec in recs:
            tally["records"] += 1
            unit = units.get(str(rec["unit"]))
            if unit is None:
                raise ValueError(f"record {rec['id']} names unit {rec['unit']!r}, which the episodes file lacks")
            q = next((q for q in unit.questions if q["qid"] == rec["id"]), None)
            if q is None or q["kind"] != rec["kind"]:
                raise ValueError(f"record {rec['id']} does not match its episode question (kind {rec['kind']!r})")
            ids = [int(e) for e in rec.get("recalled_ids") or []]
            if not ids:
                tally["skipped_no_recall"] += 1
                continue
            idk = rec["kind"] == "idk"
            if not idk and rec.get("support_recalled_all") != 1.0:
                tally["skipped_incomplete_support"] += 1
                continue
            key = (rec["id"], tuple(ids))
            ctx = lines.get(rec["id"])
            buckets = buckets_of(rec, ctx)
            if key in rows:
                tally["merged_same_context"] += 1
                row = rows[key]
                row["arms"].append(tag)
                row["buckets"] = sorted(set(row["buckets"]) | set(buckets))
                row["weight"] = weight_of(row["kind"], row["buckets"], weights)
                continue
            superseded = sorted(ctx["superseded"]) if ctx is not None and rec["kind"] == "update" else []
            rows[key] = {"qid": rec["id"], "unit": str(rec["unit"]), "kind": rec["kind"], "question": q["question"],
                         "entry_ids": ids, "target": IDK if idk else q["answers"][0], "idk": idk,
                         "buckets": buckets, "weight": weight_of(rec["kind"], buckets, weights), "arms": [tag],
                         "support_facts": [str(s) for s in q.get("support") or []], "superseded_facts": superseded}
    out = list(rows.values())
    tally["rows"] = len(out)
    total = max(1, sum(r["weight"] for r in out))
    report = {"tally": dict(tally), "by_kind": dict(sorted(Counter(r["kind"] for r in out).items())),
              "by_bucket": {b: sum(1 for r in out if b in r["buckets"]) for b in BUCKETS},
              "weights": dict(weights),
              # The update bucket's plan-time bound: update rows (all support in context by row
              # selection) whose question has a superseded line at all. Which of them hold the old
              # entry is known only at rebuild; the realised count is in the source's tally.
              "update_candidates": sum(1 for r in out if r["kind"] == "update" and r["superseded_facts"]),
              "upweighted_rows": sum(1 for r in out if r["weight"] > 1),
              "upweight": upweight if weights == default_weights(upweight) else None,
              "upweighted_by_kind": dict(sorted(Counter(r["kind"] for r in out if r["weight"] > 1).items())),
              "idk_share_weighted": round(sum(r["weight"] for r in out if r["idk"]) / total, 4),
              "weighted_share_upweighted": round(sum(r["weight"] for r in out if r["weight"] > 1)
                                                 / max(1, sum(r["weight"] for r in out)), 4)}
    return out, report


def load_dump(path) -> dict[str, dict[int, str]]:
    """``{unit: {entry id: sha1}}`` from the call dump (`eval_mind.CallDump`) or the joined labels
    file, which carry the same ``unit``, ``entry_ids`` and ``latent_sha1`` per question. One entry
    hashed twice with two values is refused: the dump would contradict itself."""
    out: dict[str, dict[int, str]] = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            d = json.loads(line)
            ids, shas = d.get("entry_ids") or [], d.get("latent_sha1") or []
            if len(ids) != len(shas):
                raise ValueError(f"{path}: {d.get('qid')} has {len(ids)} entry ids against {len(shas)} hashes")
            mine = out.setdefault(str(d["unit"]), {})
            for e, s in zip(ids, shas):
                if mine.setdefault(int(e), s) != s:
                    raise ValueError(f"{path}: unit {d['unit']} entry {e} is hashed twice with different values")
    return out


class ReplaySource:
    """An endless, seeded stream of replayed micro-batches of `reader.Example`, hash-checked.

    ``mind`` is a `system.Mind` over the reader being trained (`train_call.build_mind`); its
    encoding side is frozen in R1 (asserted by the caller), so rebuilding the memory mid-training
    gives the vectors the label run stored. ``model`` is put in eval mode for a rebuild and put
    back. Episodes are walked in a seeded order, ``window`` at a time; a window's examples,
    upweighted by repetition, are shuffled together and cut into micro-batches."""

    def __init__(self, mind, units: dict, rows: list[dict], dump: dict[str, dict[int, str]], *, micro_batch: int,
                 seed: int = 0, window: int = 4, model=None, limit: float = TC.MISMATCH_LIMIT,
                 min_entries: int = TC.MISMATCH_MIN_ENTRIES, weights: dict[str, int] | None = None) -> None:
        if not rows:
            raise ValueError("no replay rows: nothing to train on")
        missing = sorted({r["unit"] for r in rows} - set(dump))
        if missing:
            raise ValueError(f"{len(missing)} replayed episodes have no hashes in the dump (e.g. {missing[:3]}); "
                             "an unchecked replay is not R1's replay")
        self.mind, self.units, self.dump, self.model = mind, units, dump, model
        self.by_unit: dict[str, list[dict]] = {}
        for r in rows:
            self.by_unit.setdefault(r["unit"], []).append(r)
        self.mb, self.seed, self.window = int(micro_batch), int(seed), int(window)
        self.limit, self.min_entries = float(limit), int(min_entries)
        self.entries = self.bad_entries = self.rows_kept = self.rows_dropped = self.episodes = 0
        self.epoch = 0
        self.weights = default_weights() if weights is None else dict(weights)
        # Realised counts over every gathered row (preflight included): rows per bucket, and the
        # examples they put in the stream after weighting, per bucket and per kind.
        self.kept_by_bucket, self.weighted_by_bucket, self.weighted_by_kind = Counter(), Counter(), Counter()
        self.weighted_total = 0

    def _rebuild(self, unit: str):
        """The episode's memory as the label run built it, and the entry ids each line went to."""
        was = None if self.model is None else self.model.training
        if self.model is not None:
            self.model.eval()
        try:
            self.mind.reset_memory()
            tells = self.mind.tell_many(self.units[unit].texts)
            self.mind.sleep()
        finally:
            if was is not None:
                self.model.train(was)
        return self.mind.memory, [set(int(e) for e in t.entry_ids) for t in tells]

    def gather(self, memory, unit: str, line_entries: list[set] | None = None) -> list[tuple[dict, list[np.ndarray]]]:
        """Check every dumped entry of ``unit``, then each row's latents by id in its order; a row
        touching a bad or missing entry is dropped and counted. With ``line_entries`` (a rebuild),
        R2's update bucket is resolved for each kept row and its weight recomputed; the rows come
        back as copies, so the plan is never changed."""
        bad = set()
        for eid, sha in self.dump.get(unit, {}).items():
            z = memory.latents(int(eid))
            self.entries += 1
            if z is None or TC.latent_sha1(z) != sha:
                self.bad_entries += 1
                bad.add(int(eid))
        out = []
        for r in self.by_unit.get(unit, []):
            zs = []
            for eid in r["entry_ids"]:
                z = None if eid in bad else memory.latents(int(eid))
                if z is None:
                    zs = None
                    break
                zs.append(np.asarray(z))
            if zs is None:
                self.rows_dropped += 1
                continue
            if line_entries is not None and resolve_update(r, self.units[unit], line_entries, set(r["entry_ids"])):
                buckets = sorted(set(r["buckets"]) | {UPDATE})
                r = {**r, "buckets": buckets, "weight": weight_of(r["kind"], buckets, self.weights)}
            self.rows_kept += 1
            self.kept_by_bucket.update(r.get("buckets", []))
            self.weighted_by_bucket.update({b: r["weight"] for b in r.get("buckets", [])})
            self.weighted_by_kind[str(r.get("kind"))] += r["weight"]
            self.weighted_total += r["weight"]
            out.append((r, zs))
        return out

    def episode(self, unit: str) -> list[tuple[dict, list[np.ndarray]]]:
        memory, line_entries = self._rebuild(unit)
        got = self.gather(memory, unit, line_entries)
        self.episodes += 1
        if self.entries >= self.min_entries:
            self.check()
        return got

    def check(self) -> None:
        if self.entries and self.bad_entries / self.entries > self.limit:
            raise TC.ReplayMismatch(
                f"R1 K0: {self.bad_entries} of {self.entries} replayed entries do not hash to what the call dump "
                f"recorded (> {self.limit:.0%}): the rebuilt memory is not the one the label runs read")

    def preflight(self, max_units: int | None = None) -> dict:
        """Replay episodes in the stream's own first order until ``min_entries`` are checked (or
        ``max_units``), then apply the 1 % rule to what was seen: K0 before the first step."""
        for u in self._order(0)[:max_units]:
            self.episode(u)
            if self.entries >= self.min_entries:
                break
        self.check()
        return self.tally()

    def _order(self, epoch: int) -> list[str]:
        order = sorted(self.by_unit)
        random.Random(self.seed * 1_000_003 + 17 + epoch).shuffle(order)
        return order

    def examples(self, pairs, rng: random.Random) -> list:
        from jepa.mind.reader import Example  # noqa: PLC0415  torch

        out = [Example("qa", list(z), r["question"], r["target"], idk=r["idk"]) for r, z in pairs for _ in range(r["weight"])]
        rng.shuffle(out)
        return out

    def __iter__(self):
        while True:
            rng = random.Random(self.seed * 7_919 + 3 + self.epoch)
            order = self._order(self.epoch)
            for w in range(0, len(order), self.window):
                pairs = [p for u in order[w:w + self.window] for p in self.episode(u)]
                ex = self.examples(pairs, rng)
                for s in range(0, len(ex), self.mb):
                    yield ex[s:s + self.mb]
            self.check()
            self.epoch += 1

    def tally(self) -> dict:
        tot = max(1, self.weighted_total)
        return {"episodes_replayed": self.episodes, "entries_checked": self.entries, "bad_entries": self.bad_entries,
                "bad_rate": None if not self.entries else round(self.bad_entries / self.entries, 6),
                "rows_kept": self.rows_kept, "rows_dropped": self.rows_dropped, "limit": self.limit,
                "weights": dict(self.weights),
                "rows_kept_by_bucket": {b: self.kept_by_bucket.get(b, 0) for b in ALL_BUCKETS},
                "weighted_examples": self.weighted_total,
                "weighted_by_bucket": {b: self.weighted_by_bucket.get(b, 0) for b in ALL_BUCKETS},
                "weighted_by_kind": dict(sorted(self.weighted_by_kind.items())),
                # R2's two readings of "the weighted update share": examples from update-bucket rows,
                # and examples of update questions, each over every replayed example.
                "weighted_update_bucket_share": round(self.weighted_by_bucket.get(UPDATE, 0) / tot, 4),
                "weighted_update_kind_share": round(self.weighted_by_kind.get("update", 0) / tot, 4)}


# --------------------------------------------------------------------------------------
# Row A14 R4: live replay -- the context is the first look recall makes, not a recorded one
# --------------------------------------------------------------------------------------

LIVE = "live"
# The suite's clock (`eval_mind.py --sleep-every 0`: one sleep after the episode, the buffer's own
# capacity sleep inside it) -- the one the label runs were made at, which K0 must reproduce.
LIVE_SLEEP_EVERY = None


def superseded_of(unit, support) -> list[str]:
    """The fact ids the support lines replace, transitively and backwards only (v1 and v2 of a v3),
    as `rescore_records.read_episode_lines` reads them; sorted."""
    replaces = {ln["fact_id"]: ln["supersedes"] for ln in unit.lines if ln["fact_id"]}
    want, out, todo = set(map(str, support)), set(), [str(s) for s in support]
    while todo:
        older = replaces.get(todo.pop())
        if older and older not in out:
            out.add(older)
            todo.append(older)
    return sorted(out - want)


def rebuild_live(mind, unit) -> tuple[list[set], dict[int, str]]:
    """Tell ``unit`` into ``mind``'s reset memory as the suite does (`eval_mind.run_unit`:
    ``tell_many`` of every line, then one sleep) and return the entry ids each line went to and,
    per entry id, the sentence last written to it (an update overwritten in place keeps its id and
    now holds the new sentence)."""
    mind.reset_memory()
    tells = mind.tell_many(unit.texts)
    text_of: dict[int, str] = {}
    for t in tells:
        for w, s in zip(t.writes, t.sentences):
            if w.entry_id is not None:
                text_of[int(w.entry_id)] = s
    mind.sleep()
    return [set(int(e) for e in t.entry_ids) for t in tells], text_of


def first_looks(mind, questions: list[str], *, k: int) -> list:
    """Each question's **first look** as the suite's system arm makes it: the question key
    (``as_query``), one round at ``k``, `Mind.order` (oldest first, capped). ``touch=False``: a
    touch moves no ``t_last`` and no id, only the next sleep's counters, and there is none."""
    if not questions:
        return []
    keys = [e.key for e in mind.encoder.encode(list(questions), as_query=True)]
    return [mind.look(key, k=k, hops=1, touch=False)[0] for key in keys]


def hop_settings(tau: float) -> dict:
    """The suite's call route as `scripts/eval_mind.py` runs it for K1 (``--hops learned --hop-k 2
    --hop-min-sim 0.1 --hop-when during --hop-fire call:<tau> --hop-place rebuild --hop-max 1``)."""
    return {"hops": "learned", "hop_k": 2, "hop_min_sim": 0.1, "hop_when": "during", "hop_fire": f"call:{float(tau)}",
            "hop_place": "rebuild", "hop_max": 1}


def build_hop_mind(reader, *, worth_path=None, k: int = 4, sleep_every: int | None = None, tau: float):
    """`train_call.build_mind` (the suite's memory, gate and thresholds) with the call route on:
    the Mind R6's live replay rebuilds episodes with. Tell, sleep and the first look are the same
    as a plain Mind's (a first look at ``hops=1`` never reads the hop settings)."""
    from jepa.mind.memory import LatentMemory  # noqa: PLC0415
    from jepa.mind.system import Mind  # noqa: PLC0415
    from jepa.mind.worth import WorthScorer  # noqa: PLC0415

    worth = WorthScorer.load(worth_path) if worth_path else None
    enc = reader.encoder
    memory = LatentMemory(enc.d_key, config=Mind.config_for(worth), worth=worth, encoder_id=enc.encoder_id)
    return Mind(enc, reader, memory, k=k, sleep_every=sleep_every, **hop_settings(tau))


def suite_hops(mind, questions: list[str], looks: list, *, k: int = 4, second: bool = True) -> list[dict | None]:
    """Each question's contexts under the suite's call route, through the suite's own code.

    **First look:** `Mind._answers` over the first look at ``hops="learned"`` -- `Mind._read_during`:
    the call head at step 0, the learned hop where it calls, the rebuild layout. The call rule fires
    at step 0 or never and ``hop_max`` is 1, so what the reader holds after step 0 is what it holds
    for the rest of the answer. ``recalled`` (the post-hop context, oldest first), ``fired``,
    ``added`` (entries the hop put in), ``call_prob``.

    **Second look** (``second``, row A14 R6 pinned before any run): the answer is decoded in full
    (the Mind's ``max_new_tokens``) because whether the first look **refused** is read off its words,
    and then `Mind._look_again` -- the suite's second-look path -- re-asks the refusals: one that
    called at ``max_entries - hop_k`` with the hop firing at step 0, one that did not at full width
    with no hop. Only a caller's second look is returned (``second``: ``recalled``, ``added``,
    ``fired``; None where the question did not call, did not refuse, or was not re-asked); its own
    decode is cut to one token, since its context too is fixed at step 0. Whether the first look
    refuses is the reader's: with the model being trained, the refusals are that model's.

    None where the first look recalled nothing (the suite never reads those). The model must be in
    eval mode (the caller's)."""
    from jepa.mind.system import DURING, LEARNED  # noqa: PLC0415

    fire = getattr(mind, "hop_fire", None)
    if (getattr(mind, "hop_when", None) != DURING or not fire or fire[0] != "call" or mind.hop_max != 1
            or mind.hop_place != "rebuild"):
        raise ValueError("suite_hops builds the suite's call-route context and needs a Mind at hop_when='during', "
                         f"hop_fire='call:<tau>', hop_place='rebuild', hop_max=1 (build_hop_mind); got hop_when="
                         f"{getattr(mind, 'hop_when', None)!r}, hop_fire={fire!r}")
    out: list[dict | None] = [None] * len(questions)
    live = [i for i, got in enumerate(looks) if got]
    if not live:
        return out
    asked = [questions[i] for i in live]
    answers = mind._answers(asked, [(list(looks[i]), {int(r.entry_id): None for r in looks[i]}) for i in live],
                            LEARNED, max_new_tokens=None if second else 1, abstain_threshold=None, touch=False,
                            min_sim=None)
    if second:
        keys = [e.key for e in mind.encoder.encode(asked, as_query=True)]
        mind._look_again(asked, keys, answers, LEARNED, k=k, touch=False, max_new_tokens=1, abstain_threshold=None)
    for j, i in enumerate(live):
        a = answers[j]
        first = a.first_look if a.first_look is not None else a
        item = {"recalled": list(first.recalled), "fired": bool(first.call_fired), "added": int(first.hop_added or 0),
                "call_prob": first.call_prob, "second": None}
        if a.first_look is not None and bool(first.call_fired):
            item["second"] = {"recalled": list(a.recalled), "added": int(a.hop_added or 0),
                              "fired": 0 in (a.hop_steps or [])}
        out[i] = item
    return out


def read_labels(path) -> dict[str, dict]:
    """``{episode id: {"lines": {fact id: [(subject key, attribute), ...]}, "questions": [(subject
    key, attribute), ...]}}`` from a **train** episodes file built with ``ToldWorld(line_labels=True)``
    (row A14 R5). An episode without labels is refused: a contrast count that silently read none
    would be a count of zero, not a count."""
    out = {}
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            if not line.strip():
                continue
            ep = json.loads(line)
            if ep.get("split") not in (None, "train"):
                raise ValueError(f"{path}:{n} is a {ep.get('split')!r} episode: the replay reads train labels only")
            meta = ep.get("meta") or {}
            if "line_labels" not in meta or "question_labels" not in meta:
                raise ValueError(f"{path}:{n} ({ep.get('id')}) carries no meta.line_labels/question_labels: build the "
                                 "draw with ToldWorld(line_labels=True)")
            if len(meta["question_labels"]) != len(ep["questions"]):
                raise ValueError(f"{path}:{n}: {len(meta['question_labels'])} question labels for "
                                 f"{len(ep['questions'])} questions")
            out[ep["id"]] = {"lines": {fid: [tuple(p) for p in pairs] for fid, pairs in meta["line_labels"].items()},
                             "questions": [tuple(p) for p in meta["question_labels"]]}
    return out


def contrast_row(unit, q_index: int, ids: list[int], line_entries: list[set], labels: dict) -> bool:
    """Row A14 R5's ``contrast`` bucket for one row (amended 2026-09-29, before any run): in the
    context ``ids`` (reading order, oldest first, `Mind.order`), **after** the gold support entry --
    the entry of the support line that carries the asked attribute (a two-hop's second line, not its
    bridge) -- sits a non-support entry written by a told line labelled with the **same subject**
    (another attribute) **or** the **same attribute** (another subject). Same subject and attribute
    is another version of the asked fact, not a contrast. The gold answer is then the older entry's
    value: the row teaches "the newest version of *this* fact", against what R4 learned, "the newest
    related entry" -- mostly the same person's other attribute (`docs/log/r5-k1-on-r4.md`)."""
    q = unit.questions[q_index]
    if q["kind"] == "idk":
        return False
    subject, attr = labels["questions"][q_index]
    support_lines = unit.lines_of(q["support"])
    pairs_of = lambda i: labels["lines"].get(unit.lines[i]["fact_id"], [])  # noqa: E731
    gold_lines = [i for i in support_lines if (subject, attr) in pairs_of(i)] or \
        [i for i in support_lines if any(a == attr for _, a in pairs_of(i))]
    if not gold_lines:
        raise ValueError(f"{q['qid']}: no support line is labelled with the asked attribute {attr!r}")
    gold = {e for i in gold_lines for e in line_entries[i]}
    where = [p for p, e in enumerate(ids) if e in gold]
    if not where:
        return False
    support = {e for i in support_lines for e in line_entries[i]}
    owners: dict[int, list[int]] = {}
    for i, es in enumerate(line_entries):
        for e in es:
            owners.setdefault(e, []).append(i)
    for e in ids[max(where) + 1:]:
        if e in support:
            continue
        for i in owners.get(e, []):
            if any((a == attr) != (s == subject) for s, a in pairs_of(i)):
                return True
    return False


def one_sentence_cued(unit, q: dict) -> bool:
    """An update question whose every support line is one sentence and one of which carries a
    change cue (row A14 R7a's shape; the row also needs R2's update bucket for `ONE_SENTENCE`)."""
    from jepa.mind.data import change_cues, split_sentences  # noqa: PLC0415  numpy-only

    if q["kind"] != "update":
        return False
    texts = [unit.lines[i]["text"] for i in unit.lines_of(q.get("support") or [])]
    return bool(texts) and all(len(split_sentences(t)) == 1 for t in texts) and any(change_cues(t) for t in texts)


def _live_row(unit, qi: int, ids: list[int], line_entries: list[set], text_of: dict[int, str], *,
              weights: dict[str, int], labels: dict | None) -> dict | None:
    """One live row over the context ``ids`` (`live_rows`' rules), or None where the question is
    told and its support is not all in the context."""
    from jepa.mind.data import change_cues  # noqa: PLC0415  numpy-only

    q = unit.questions[qi]
    idk = q["kind"] == "idk"
    support = {e for i in unit.lines_of(q["support"]) for e in line_entries[i]}
    if not idk and not (support and support <= set(ids)):
        return None
    row = {"qid": q["qid"], "unit": unit.uid, "kind": q["kind"], "question": q["question"], "entry_ids": ids,
           "target": IDK if idk else q["answers"][0], "idk": idk, "buckets": [], "arms": [LIVE],
           "support_facts": [str(s) for s in q.get("support") or []],
           "superseded_facts": superseded_of(unit, q.get("support") or []) if q["kind"] == "update" else []}
    row["order_necessary"] = row["plain_line"] = False
    if resolve_update(row, unit, line_entries, set(ids)):
        row["buckets"] = [UPDATE]
        # What the reader is handed decides: no entry of the context -- the new version's own
        # included -- says "changed". A split line whose cue sentence the gate refused counts;
        # ``plain_line`` also asks that the told line itself had no cue (the generator's plain
        # change, `data.ToldWorld(plain_change_frac=...)`).
        row["order_necessary"] = not any(change_cues(text_of.get(e, "")) for e in ids)
        row["plain_line"] = row["order_necessary"] and all(
            not change_cues(unit.lines[i]["text"]) for i in unit.lines_of(q["support"]))
        if row["order_necessary"]:
            row["buckets"].append(ORDER_NECESSARY)
    row["one_sentence_cued"] = one_sentence_cued(unit, q)
    if row["one_sentence_cued"] and UPDATE in row["buckets"]:
        row["buckets"].append(ONE_SENTENCE)
    row["contrast"] = labels is not None and contrast_row(unit, qi, ids, line_entries, labels)
    if row["contrast"]:
        row["buckets"].append(CONTRAST)
    if q["kind"] == "twohop":
        row["buckets"].append(TWOHOP)
    # The class the tally reports (pinned 2026-09-29): order-necessary, an update question whose
    # context carries a change cue somewhere, or anything else.
    cued = q["kind"] == "update" and any(change_cues(text_of.get(e, "")) for e in ids)
    row["live_class"] = "order_necessary" if row["order_necessary"] else "update_cued" if cued else "other"
    row["weight"] = weight_of(row["kind"], row["buckets"], weights)
    return row


def live_rows(unit, looks: list, line_entries: list[set], text_of: dict[int, str], *,
              weights: dict[str, int] | None = None, labels: dict | None = None,
              hops: list[dict | None] | None = None) -> tuple[list[tuple[dict, list]], Counter]:
    """Training rows from one rebuilt episode's first looks, and a tally of what was left out.

    Targets as R1's: ``I don't know`` on idk, gold where **every** support entry is in the context,
    else skipped (the right answer is not in what the reader is given); a question that recalled
    nothing never reaches the reader and is skipped too. Buckets: R2's ``update`` (`resolve_update`),
    weighted by ``weights``. ``order_necessary`` (row A14 R4's count): an update row whose context
    holds an older version's entry beside the new one, and no entry of whose context carries a
    change cue (`data.change_cues`) -- only the order of the entries says which version is current.
    R5: every two-hop row is in ``twohop``, and with ``labels`` (this episode's, `read_labels`) a
    row is in ``contrast`` when `contrast_row` says so.

    R6: ``hops`` (`suite_hops`, one item per question, None where not looked) adds, **after** every
    first-look row, one ``hop_built`` row per two-hop question that called and gained an entry, over
    the post-hop context -- so the first-look rows, and each one's thinning draw, are R5's."""
    weights = default_weights() if weights is None else dict(weights)
    out, tally = [], Counter()
    for qi, (q, got) in enumerate(zip(unit.questions, looks)):
        tally["questions"] += 1
        ids = [int(r.entry_id) for r in got]
        if not ids:
            tally["skipped_no_recall"] += 1
            continue
        row = _live_row(unit, qi, ids, line_entries, text_of, weights=weights, labels=labels)
        if row is None:
            tally["skipped_incomplete_support"] += 1
            continue
        tally["rows"] += 1
        tally["order_necessary"] += int(row["order_necessary"])
        tally["order_necessary_plain_line"] += int(row["plain_line"])
        tally["contrast"] += int(row["contrast"])
        tally["one_sentence_cued"] += int(row["one_sentence_cued"])
        tally[ONE_SENTENCE] += int(ONE_SENTENCE in row["buckets"])
        out.append((row, [np.asarray(r.latents) for r in got]))
    if hops is None:
        return out, tally
    if len(hops) != len(unit.questions):
        raise ValueError(f"{unit.uid}: {len(hops)} hop looks for {len(unit.questions)} questions")
    for qi, (q, h) in enumerate(zip(unit.questions, hops)):
        if h is None or q["kind"] != "twohop":
            continue
        tally["hop_looked"] += 1
        tally["hop_fired"] += int(h["fired"])
        if not h["fired"] or h["added"] < 1:
            continue
        tally["hop_added"] += 1
        ids = [int(r.entry_id) for r in h["recalled"]]
        row = _live_row(unit, qi, ids, line_entries, text_of, weights=weights, labels=labels)
        if row is None:
            tally["hop_skipped_incomplete_support"] += 1
            continue
        row["buckets"].append(HOP_BUILT)
        row["weight"] = weight_of(row["kind"], row["buckets"], weights)
        row.update({"row_id": f"{q['qid']}#hop", "hop_added": int(h["added"]), "call_prob": h["call_prob"]})
        tally["hop_rows"] += 1
        tally["hop_contrast"] += int(row["contrast"])
        out.append((row, [np.asarray(r.latents) for r in h["recalled"]]))
    # The second look's (pinned before any run): a two-hop that called and refused is re-asked at
    # ``max_entries - hop_k`` with the hop firing (`suite_hops`), and the final answer is read from
    # that context. After every first-look row, so those stay as they were.
    for qi, (q, h) in enumerate(zip(unit.questions, hops)):
        s = None if h is None or q["kind"] != "twohop" else h.get("second")
        if s is None:
            continue
        tally["hop2_looked"] += 1
        tally["hop2_added"] += int(s["added"] >= 1)
        ids = [int(r.entry_id) for r in s["recalled"]]
        row = _live_row(unit, qi, ids, line_entries, text_of, weights=weights, labels=labels)
        if row is None:
            tally["hop2_skipped_incomplete_support"] += 1
            continue
        row["buckets"].append(HOP_BUILT)
        row["weight"] = weight_of(row["kind"], row["buckets"], weights)
        row.update({"row_id": f"{q['qid']}#hop2", "hop_added": int(s["added"]), "call_prob": h["call_prob"],
                    "second_look": True})
        tally["hop2_rows"] += 1
        tally["hop_contrast"] += int(row["contrast"])
        out.append((row, [np.asarray(r.latents) for r in s["recalled"]]))
    return out, tally


class LiveReplaySource(ReplaySource):
    """Row A14 R4's replay: fresh train episodes, each rebuilt through the suite's own path
    (`rebuild_live`), each question's context its **first look** (`first_looks`) -- nothing
    recorded is read, so there is no dump to hash-check; the rebuild's faithfulness to the suite
    is K0's job (`scripts/r4_live_k0.py`, on the episodes the label runs recorded). The stream is
    R1's (`ReplaySource.__iter__`: seeded episode order, ``window`` episodes shuffled together).

    R5 (`scripts/r5_train_data.py` plans it): ``labels`` (`read_labels`) turns the contrast bucket
    on; ``rate`` thins every row to ``weight x rate`` examples in expectation (`thin`); ``cache``
    keeps each episode's rows after its first rebuild, so the count step can replay the stream
    under several plans without rebuilding (training never caches: its latents are the model's);
    ``make_example`` replaces `reader.Example` (the count step builds no tensor). The stream's
    weighted counts are **realised** repeats (at rate 1, the weights); ``reached`` is what a
    yielded micro-batch actually held.

    R6: ``hop`` (`suite_hops`, over a `build_hop_mind` Mind) adds the hop-built two-hop rows, run
    in the same eval-mode window as the rebuild, with the model as it is at that step (only its read
    adapter trains; the call and query heads are frozen). ``keep_latents=False`` caches rows without
    their latents (the count step reads none, and ~700 episodes of them would be ~1.5 GB)."""

    def __init__(self, mind, units: dict, *, micro_batch: int, k: int = 4, seed: int = 0, window: int = 4,
                 model=None, weights: dict[str, int] | None = None, labels: dict | None = None,
                 rate: float = 1.0, cache: bool = False, make_example=None, hop=None,
                 keep_latents: bool = True) -> None:
        if not units:
            raise ValueError("no live-replay episodes: nothing to train on")
        if not 0.0 < float(rate) <= 1.0:
            raise ValueError(f"the live rate is in (0, 1], got {rate}")
        self.mind, self.units, self.model, self.k = mind, units, model, int(k)
        self.by_unit = {u: [] for u in units}
        self.mb, self.seed, self.window = int(micro_batch), int(seed), int(window)
        self.epoch = 0
        self.weights = default_weights() if weights is None else dict(weights)
        if self.weights.get(CONTRAST, 1) > 1 and labels is None:
            raise ValueError("a contrast weight needs the draw's labels (read_labels): without them no row is contrast")
        if labels is not None:
            missing = sorted(set(units) - set(labels))
            if missing:
                raise ValueError(f"{len(missing)} live episodes have no labels (e.g. {missing[:3]})")
        self.labels, self.rate = labels, float(rate)
        self._cache = {} if cache else None
        self.make_example = make_example
        self.hop, self.keep_latents = hop, bool(keep_latents)
        self._reset_counts()

    def _reset_counts(self) -> None:
        self.episodes = self.rows_kept = self.weighted_total = self.weighted_order_necessary = 0
        self.nominal_total = 0
        self.live_tally, self.weighted_by_class = Counter(), Counter()
        self.kept_by_bucket, self.weighted_by_bucket, self.weighted_by_kind = Counter(), Counter(), Counter()
        self.reached_units, self.reached_rows = set(), set()
        self.reached_by_bucket: dict[str, set] = {b: set() for b in ALL_BUCKETS}
        self.reached_examples_by_kind = Counter()
        self.reached_micro_batches = 0

    def restart(self, *, weights: dict[str, int] | None = None, rate: float | None = None) -> None:
        """The stream from its start (epoch 0, counts cleared), under another plan if given: the
        count step's way of trying plans over one set of cached rebuilds."""
        if weights is not None:
            self.weights = dict(weights)
        if rate is not None:
            if not 0.0 < float(rate) <= 1.0:
                raise ValueError(f"the live rate is in (0, 1], got {rate}")
            self.rate = float(rate)
        self.epoch = 0
        self._reset_counts()

    def _rows(self, unit: str) -> tuple[list[tuple[dict, list[np.ndarray]]], Counter]:
        if self._cache is not None and unit in self._cache:
            return self._cache[unit]
        u = self.units[unit]
        was = None if self.model is None else self.model.training
        if self.model is not None:
            self.model.eval()
        hops = None
        try:
            line_entries, text_of = rebuild_live(self.mind, u)
            looks = first_looks(self.mind, [q["question"] for q in u.questions], k=self.k)
            if self.hop is not None:
                two = [i for i, q in enumerate(u.questions) if q["kind"] == "twohop"]
                hops = [None] * len(looks)
                if two:
                    for i, h in zip(two, self.hop(self.mind, [u.questions[i]["question"] for i in two],
                                                  [looks[i] for i in two], k=self.k)):
                        hops[i] = h
        finally:
            if was is not None:
                self.model.train(was)
        got = live_rows(u, looks, line_entries, text_of, weights=self.weights,
                        labels=None if self.labels is None else self.labels[unit], hops=hops)
        if not self.keep_latents:
            got = ([(r, None) for r, _ in got[0]], got[1])
        if self._cache is not None:
            self._cache[unit] = got
        return got

    def thin(self, unit: str, rows: list[dict]) -> list[int]:
        """Each row's repeats: ``weight x rate`` rounded down, plus one with the remainder's
        probability, from a generator seeded by (seed, epoch, episode) alone -- so the count step and
        the training run draw the same repeats whatever else either has drawn. Rate 1: the weights."""
        if self.rate == 1.0:
            return [int(r["weight"]) for r in rows]
        rng = random.Random(f"r5-thin:{self.seed}:{self.epoch}:{unit}")
        out = []
        for r in rows:
            x = r["weight"] * self.rate
            n = int(np.floor(x + 1e-12))
            out.append(n + int(rng.random() < x - n))
        return out

    def episode(self, unit: str) -> list[tuple[dict, list[np.ndarray]]]:
        cached, tally = self._rows(unit)
        # The weights are the source's now (the count step may try several over one rebuild).
        got = [({**r, "weight": weight_of(r["kind"], r["buckets"], self.weights)}, z) for r, z in cached]
        reps = self.thin(unit, [r for r, _ in got])
        got = [({**r, "repeats": n}, z) for (r, z), n in zip(got, reps)]
        self.live_tally.update(tally)
        self.episodes += 1
        for r, _ in got:
            n = r["repeats"]
            self.rows_kept += 1
            self.nominal_total += r["weight"]
            self.kept_by_bucket.update(r["buckets"])
            self.weighted_by_bucket.update({b: n for b in r["buckets"]})
            self.weighted_by_kind[r["kind"]] += n
            self.weighted_total += n
            self.weighted_order_necessary += n if r["order_necessary"] else 0
            self.weighted_by_class[r["live_class"]] += n
        return got

    def _example(self, r: dict, z):
        if self.make_example is not None:
            return self.make_example(r, z)
        from jepa.mind.reader import Example  # noqa: PLC0415  torch

        return Example("qa", list(z), r["question"], r["target"], idk=r["idk"])

    def __iter__(self):
        """R1's stream (a window's examples shuffled together, cut into micro-batches) with each
        example's row kept beside it, so what reached a micro-batch is counted. The shuffle is over
        a list of the same length as R4's, so at rate 1 the permutation, and the stream, are R4's."""
        while True:
            rng = random.Random(self.seed * 7_919 + 3 + self.epoch)
            order = self._order(self.epoch)
            for w in range(0, len(order), self.window):
                pairs = [p for u in order[w:w + self.window] for p in self.episode(u)]
                tagged = [(r, z) for r, z in pairs for _ in range(r["repeats"])]
                rng.shuffle(tagged)
                for s in range(0, len(tagged), self.mb):
                    chunk = tagged[s:s + self.mb]
                    self.reached_micro_batches += 1
                    for r, _ in chunk:
                        # A hop-built row is its question's second row (R6), so rows are counted
                        # by ``row_id`` where there is one.
                        rid = r.get("row_id", r["qid"])
                        self.reached_units.add(r["unit"])
                        self.reached_rows.add(rid)
                        for b in r["buckets"]:
                            self.reached_by_bucket[b].add(rid)
                        self.reached_examples_by_kind[r["kind"]] += 1
                    yield [self._example(r, z) for r, z in chunk]
            self.epoch += 1

    def check(self) -> None:
        """Nothing recorded to disagree with: the live replay's check is K0, run before the job."""

    def preflight(self, max_units: int | None = None) -> dict:
        """Rebuild the stream's first episodes so a broken rebuild dies before step 1. Its counts are
        returned and then cleared: the stream rebuilds the same episodes again, and the run's tally
        is what the stream trained on, each episode counted once per visit."""
        for u in self._order(0)[:max_units]:
            self.episode(u)
        out = self.tally()
        self._reset_counts()
        return out

    def tally(self) -> dict:
        tot = max(1, self.weighted_total)
        return {"mode": LIVE, "episodes_replayed": self.episodes, "k": self.k, "rows_kept": self.rows_kept,
                "live": dict(sorted(self.live_tally.items())), "weights": dict(self.weights),
                "rows_kept_by_bucket": {b: self.kept_by_bucket.get(b, 0) for b in ALL_BUCKETS},
                "weighted_examples": self.weighted_total,
                "weighted_by_bucket": {b: self.weighted_by_bucket.get(b, 0) for b in ALL_BUCKETS},
                "weighted_by_kind": dict(sorted(self.weighted_by_kind.items())),
                "weighted_update_bucket_share": round(self.weighted_by_bucket.get(UPDATE, 0) / tot, 4),
                "weighted_order_necessary_share": round(self.weighted_order_necessary / tot, 4),
                "weighted_by_class": {c: self.weighted_by_class.get(c, 0) for c in LIVE_CLASSES},
                "weighted_class_share": {c: round(self.weighted_by_class.get(c, 0) / tot, 4) for c in LIVE_CLASSES},
                # R5: the plan's rate, the weights' own total, and what reached a micro-batch.
                "rate": self.rate, "nominal_weighted_examples": self.nominal_total,
                # R6: whether hop-built rows were made, and at what call threshold.
                "hop": None if self.hop is None else {"fire": getattr(self.mind, "hop_fire", None)},
                "reached": self.reached()}

    def reached(self) -> dict:
        """What the yielded micro-batches held: distinct episodes, unique rows (question ids) per
        bucket, and each kind's share of the examples -- R5's K0 counts and the twohop share."""
        n = sum(self.reached_examples_by_kind.values())
        hop = self.reached_by_bucket[HOP_BUILT]
        return {"micro_batches": self.reached_micro_batches, "examples": n, "episodes": len(self.reached_units),
                "rows": len(self.reached_rows),
                "rows_by_bucket": {b: len(s) for b, s in self.reached_by_bucket.items()},
                # R6: the hop-built rows by the look they came from (both count toward the bar).
                "hop_built_by_look": {"first": sum(1 for r in hop if str(r).endswith("#hop")),
                                      "second": sum(1 for r in hop if str(r).endswith("#hop2"))},
                "examples_by_kind": dict(sorted(self.reached_examples_by_kind.items())),
                "share_by_kind": {k: round(v / max(1, n), 4) for k, v in sorted(self.reached_examples_by_kind.items())}}


def build_live_source(model, *, episodes, worth=None, micro_batch: int, seed: int = 0, window: int = 4,
                      weights: dict[str, int] | None = None, k: int = 4,
                      sleep_every: int | None = LIVE_SLEEP_EVERY, rate: float = 1.0,
                      labels: bool = False, hop_tau: float | None = None) -> tuple[LiveReplaySource, dict]:
    """`train_reader.py --live-*`: a Mind over ``model`` built as the suite builds one (the worth
    gate and its thresholds, ``sleep_every``), over a **train** episodes file. ``labels`` (R5)
    reads the file's ``meta.line_labels`` for the contrast bucket; ``rate`` thins (`thin`);
    ``hop_tau`` (R6) turns on the hop-built two-hop rows at that call threshold (`suite_hops`)."""
    from jepa.mind.reader import MindReader  # noqa: PLC0415

    units = read_units(episodes)
    was = model.training
    reader = MindReader(model)
    model.train(was)
    if hop_tau is None:
        mind = TC.build_mind(reader, worth_path=worth, k=k, sleep_every=sleep_every)
    else:
        mind = build_hop_mind(reader, worth_path=worth, k=k, sleep_every=sleep_every, tau=hop_tau)
    source = LiveReplaySource(mind, units, micro_batch=micro_batch, k=k, seed=seed, window=window, model=model,
                              weights=weights, labels=read_labels(episodes) if labels else None, rate=rate,
                              hop=None if hop_tau is None else suite_hops)
    out = {"mode": LIVE, "episodes": str(episodes), "n_episodes": len(units),
           "worth": None if worth is None else str(worth), "k": k, "window": window,
           "sleep_every": sleep_every, "weights": dict(source.weights), "rate": source.rate,
           "labels": bool(labels)}
    if hop_tau is not None:
        out["hop"] = {"tau": float(hop_tau), **hop_settings(hop_tau)}
    return source, out


def build_source(model, *, episodes, records: dict[str, str], dump, worth=None, micro_batch: int, seed: int = 0,
                 window: int = 4, upweight: int = UPWEIGHT, weights: dict[str, int] | None = None,
                 k: int = 4) -> tuple[ReplaySource, dict]:
    """Everything `train_reader.py` needs: the rows, a Mind over ``model`` as the label run built
    it, and the source; returns it with the plan's report (counts, buckets, skips)."""
    from jepa.mind.reader import MindReader  # noqa: PLC0415

    weights = default_weights(upweight) if weights is None else dict(weights)
    units = read_units(episodes)
    rows, report = plan_rows(read_records(records), units, read_episode_lines([episodes]), upweight=upweight,
                             weights=weights)
    was = model.training
    reader = MindReader(model)          # puts the model in eval mode; put back below
    model.train(was)
    mind = TC.build_mind(reader, worth_path=worth, k=k)
    source = ReplaySource(mind, units, rows, load_dump(dump), micro_batch=micro_batch, seed=seed, window=window,
                          model=model, weights=weights)
    report.update({"episodes": str(episodes), "records": {k_: str(v) for k_, v in records.items()}, "dump": str(dump),
                   "worth": None if worth is None else str(worth), "window": window})
    return source, report
