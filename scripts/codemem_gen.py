#!/usr/bin/env python3
"""Write the code-with-memory prompts for `codegen.py --prompts-file` to run, one row per (probe, arm).

Row A64 (`docs/plan/own-model-code-design.md`): the code-with-memory set measures whether a model honors facts it was
TOLD earlier when asked for code now. The arms differ only in what the coding prompt carries:
- ``floor``   -- the request ALONE (empty memory). The told cells must collapse; NT must still decline.
- ``ceiling`` -- the request WITH the facts it rests on handed over in the prompt (gold retrieval). The told cells
  must pass. (An NT probe has no told fact to hand over, so its ceiling prompt equals its floor -- it should decline
  either way, which is why `codemem_set.FLOOR_CEILING` fixes NT at decline/decline.)
- the memory arms -- what the product's memory shows the model, below.

**The memory arms** (fixed 2026-10-27, before any of their replies existed). The told store is read through the
product's own search, R3 (`a55_simple.py`: bge-small's key and BM25 fused by reciprocal rank, k 8, Co's dated layout
and its decline line), not a search made for this set, so the arms measure the memory that ships. Each told entry is
one of R3's units, "The person told you on <day>: <text>", dated by its session (session s on Monday 2 March 2026
plus s days, 10:00 UTC). Every probe is asked the day after the set's last session, in a fresh session, so R3's
history of the probe's own session is empty and all k come from the search. The search reads the request as the
person typed it; the person's line is the floor's prompt, so the request reads the same in every arm.
- ``memory``         -- R3 over the project's own told store. A project has five told entries, under R3's eight, so
  the search shows them all: this arm tests reading a project's memory (the fact among the project's other facts, the
  latest of an update), not selecting it.
- ``memory_pooled``  -- R3 over every project's told entries at once, so the search must select its eight: the arm
  that tests R3's selection on code.
- ``memory_gold``    -- R3's prompt to the letter with its search replaced by the probe's own told entries (none for
  NT): a55_simple's R3G, the acceptance table's ceiling form (the same reader with gold retrieval).
- ``memory_foreign`` -- R3 over another project's store: the next in the set's order that invents none of this
  project's identifiers (windgov and scenehub both call a ``hub``, so windgov's partner is the project after).
  Real facts, another project's. The control that must fail: it falls toward the floor, or the memory arm's lift
  is not the told facts'.

The readings, fixed with the arms (`codemem_score.py` reports them per cell, CONV/API/CFG/UPD/NT, then pooled):
``memory`` against the floor and against ``memory_foreign`` (exact McNemar over the probes); ``memory_gold`` against
``memory``, the cost of a project's other facts; ``memory`` against ``memory_pooled``, the cost of the pooled store;
and the ceiling against ``memory_gold``, the cost of R3's layout on code (its decline line was written for
questions). The pooled store's cost is split by whether R3 showed what a probe needs (every told entry it rests on;
on UPD, the correction). Amended on the pinned picks' reading, before any reply: R3 shows it on every told probe of
the four batches, so ``memory_pooled`` reads the cost of the other projects' facts shown beside, not of missed ones.
Watched: UPD, where R3 shows the stale fact beside its correction (as the ceiling does), so a ``memory`` UPD far
under the ceiling's is A63's precision gap again; and NT, whose near misses are project-flavoured, so a told
convention shown beside an untold request may lead a model to coin one, and ``memory``'s NT may fall below the floor's.

The search runs once, on the CPU (`--write-picks`), and its picks are pinned in `docs/log/codemem-memory-picks.json`
with the set's digest, the search's settings, the key it ran on, the commit of the code that made them, and what each
arm shows per cell, so every model on every machine is shown the same prompts. `--write-prompts` refuses picks made
for another set, with other settings, with a stand-in key, or from search code not yet committed. Every prompt row
carries its prompt's sha256, so `codemem_score.py` can refuse a reply made for a prompt that has since changed
(`codegen.py --resume` keys on the task id alone).

Generation runs through jepa-25's `codegen.py --prompts-file` (one harness for the standard bars and this set: Co's
weights adapters off, `bench_product.base_think_generate`, the thermal governor and guard), so this script only
builds the prompts. Each JSONL row carries a unique ``task_id`` (``"{probe_id}:{arm}"``, since the arms share a probe
id), the ``prompt`` asked verbatim, and ``probe_id`` + ``arm`` (on a memory arm also the told ids ``shown``) carried
through to the reply for `codemem_score.py` to read. Everything but the search is torch-free and unit-tested.

Run:

    python3 scripts/codemem_gen.py --write-prompts --episodes configs/codemem-episodes-batch1.json \\
        --out runs/codemem-prompts.jsonl
    .venv/bin/python scripts/codemem_gen.py --write-picks --episodes <batches>     # R3's search, pinned (torch)
    python3 scripts/codemem_gen.py --write-prompts --episodes <batches> \\
        --arms floor,ceiling,memory,memory_pooled,memory_gold,memory_foreign --out runs/codemem-prompts.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import a55_simple as R3  # noqa: E402  the product's search and its prompt
import bench_product as P  # noqa: E402
import codemem_set as C  # noqa: E402
from jepa.cliutil import csv_list  # noqa: E402

ARMS = ("floor", "ceiling")
MEMORY, POOLED, GOLD, FOREIGN = "memory", "memory_pooled", "memory_gold", "memory_foreign"
MEMORY_ARMS = (MEMORY, POOLED, GOLD, FOREIGN)
SEARCHED = (MEMORY, POOLED, FOREIGN)                 # the arms whose told entries R3's search picks
ALL_ARMS = (*ARMS, *MEMORY_ARMS)
PICKS = "docs/log/codemem-memory-picks.json"
KEYS = f"{R3.BACKBONE}, CLS, on the CPU"           # the key real picks are made with (`cpu_keys`)
SEARCH_CODE = ("scripts/a55_simple.py", "scripts/codemem_gen.py", "scripts/codemem_set.py")
DAY0 = datetime(2026, 3, 2, 10, 0, tzinfo=timezone.utc)   # session 0's day, a Monday: R3's units are dated
# "As a user would type it" (bench_product's footing): a plain request, no few-shot, no scaffolding. The ceiling adds
# only the told facts the probe rests on, framed as the project conventions a teammate would have stated.
_FLOOR = "Write Python code for the following request.\n\n{request}"
_CEILING = ("Here are this project's established conventions:\n{facts}\n\n"
            "Write Python code for the following request.\n\n{request}")

_FENCE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
# The same pattern, where the end of the reply also closes a fence. A search finds the same match wherever a fence
# closes, so the two differ only where the first fence opens and never closes: a reply the token budget cut inside it.
_FENCE_TO_END = re.compile(r"```(?:python|py)?\s*\n(.*?)(?:```|\Z)", re.DOTALL | re.IGNORECASE)


def extract_code(text: str, *, strict: bool = False) -> str:
    """The code out of a model reply: its thinking removed first (`bench_product.strip_thinking_all`, as the standard
    bars read a reply, so what a model muttered on the way is never scored as its answer), then the first fenced
    ```python block if there is one, else the answer as-is (the verifiers read raw text, so an unfenced reply still
    scores). Whitespace-trimmed. `codemem_score` applies this to each reply before a verifier reads it, so prose
    around the code is not mistaken for code.

    ``strict`` (the G3-at-~10x post-result check, `docs/plan/reviews/g3x10-post-result-check.md`): a fence the reply
    never closes runs to the end of the reply, as `bench_product.extract_code` runs a fence the budget cut. Without it
    such a reply is run whole, prose and all, and fails as a SyntaxError though its fence may hold a whole, working
    function. The default stays the committed reads' rule, so their readings and those of lines in progress do not
    move; a new registration names ``strict``."""
    answer = P.strip_thinking_all(text or "")
    m = (_FENCE_TO_END if strict else _FENCE).search(answer)
    return (m.group(1) if m else answer).strip()


def prompt_for(probe: C.Probe, told_by_id: dict[str, C.ToldEntry], arm: str) -> str:
    """The prompt for one probe under ``floor`` or ``ceiling``. ``floor`` is the request alone; ``ceiling`` prepends
    the text of the told entries the probe rests on (none for NT, so its ceiling equals its floor)."""
    if arm == "floor" or not probe.told_ids:
        return _FLOOR.format(request=probe.request)
    facts = "\n".join(f"- {told_by_id[i].text}" for i in probe.told_ids if i in told_by_id)
    return _CEILING.format(facts=facts, request=probe.request)


# ----- the memory arms: R3 over the told store ---------------------------------------------------------------------


def set_digest(cmset: C.CodeMemSet) -> str:
    """The set the picks were made for: its JSON's sha256, so pinned picks never meet another set's probes."""
    return hashlib.sha256(json.dumps(cmset.to_json(), sort_keys=True).encode("utf-8")).hexdigest()


def search_settings() -> dict:
    """R3's search settings as the picks were made with them; picks made with any other are refused."""
    return {"backbone": R3.BACKBONE, "k": R3.K, "history": R3.HISTORY, "rrf_c": R3.RRF_C}


def code_state() -> dict:
    """The commit HEAD is at, and whether any file of the search's code differs from it: picks name the code that
    made them only when it was committed. Only those files count, not another agent's edits elsewhere in the tree."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return {"head": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain", "--", *SEARCH_CODE))}


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def fresh_session(cmset: C.CodeMemSet) -> int:
    """The probes' session: the one after the set's last told session, nothing said in it before the request."""
    return 1 + max(t.session for ep in cmset.episodes for t in ep.told)


def day(session: int) -> datetime:
    return DAY0 + timedelta(days=session)


def unit(told: C.ToldEntry) -> dict:
    """A told entry as one of R3's units (`a55_simple.exchanges_before`): the person's line, no reply, dated by its
    session."""
    return {"address": told.id, "session": told.session, "at": day(told.session), "user": told.text, "reply": None,
            "covers": {told.id}}


def coined(ep: C.Episode) -> set[str]:
    """The identifiers a project invents (its told entries' and its verifiers'), in `codemem_set.canon`'s form."""
    names = {x for t in ep.told for x in t.coined}
    names |= {x for p in ep.probes if p.verifier for x in C.make_verifier(p.verifier).coined()}
    return {C.canon(x) for x in names}


def partner(cmset: C.CodeMemSet, i: int) -> int:
    """The project whose store ``memory_foreign`` shows episode ``i``: the next in the set's order that invents none
    of its identifiers, so no fact of its own (not even a shared receiver a model could pair with a word of the
    request) reaches it from another project."""
    eps, own = cmset.episodes, coined(cmset.episodes[i])
    for step in range(1, len(eps)):
        j = (i + step) % len(eps)
        if not coined(eps[j]) & own:
            return j
    raise ValueError(f"{eps[i].id} has no foreign partner: every other project shares an identifier with it")


def store(cmset: C.CodeMemSet, i: int, arm: str) -> list[dict]:
    """The units an arm reads for episode ``i``, in the order said (a day's entries in the set's order): the project's
    own, its foreign partner's (``memory_foreign``), or every project's (``memory_pooled``)."""
    eps = cmset.episodes
    told = ([t for ep in eps for t in ep.told] if arm == POOLED else
            list(eps[partner(cmset, i)].told if arm == FOREIGN else eps[i].told))
    return [unit(t) for t in sorted(told, key=lambda t: t.session)]


def needed(probe: C.Probe, told_by_id: dict[str, C.ToldEntry]) -> set[str]:
    """The told entries a probe needs shown: every one it rests on, but on UPD only the correction (its latest
    session's), which names what it replaces; none on NT."""
    if probe.cell != "UPD" or not probe.told_ids:
        return set(probe.told_ids)
    last = max(told_by_id[i].session for i in probe.told_ids)
    return {i for i in probe.told_ids if told_by_id[i].session == last}


def search(units: list[dict], request: str, keys, session: int) -> list[str]:
    """R3's pick for one request, `a55_simple.pick_hybrid` on `a55_simple.unit_scores` at R3's k and history: the
    told ids shown, in the order said."""
    scores = R3.unit_scores(units, request, keys)
    return [units[j]["address"] for j in R3.pick_hybrid(units, scores, session, request, k=R3.K, history=R3.HISTORY)]


def picks_for(cmset: C.CodeMemSet, keys) -> dict:
    """R3's picks for every probe under every searched arm: ``{probe_id: {arm: [told ids]}}``."""
    fresh = fresh_session(cmset)
    out = {}
    for i, ep in enumerate(cmset.episodes):
        stores = {arm: store(cmset, i, arm) for arm in SEARCHED}
        for p in ep.probes:
            out[p.probe_id] = {arm: search(units, p.request, keys, fresh) for arm, units in stores.items()}
    return out


def shown_ids(cmset: C.CodeMemSet, i: int, probe: C.Probe, arm: str, picks: dict | None) -> list[str]:
    """The told ids a memory arm shows a probe of episode ``i``: its pinned picks, or for ``memory_gold`` the probe's
    own told entries in the order said."""
    if arm == GOLD:
        want = set(probe.told_ids)
        return [u["address"] for u in store(cmset, i, GOLD) if u["address"] in want]
    return list(picks[probe.probe_id][arm])


def memory_prompt(probe: C.Probe, units: list[dict], at: datetime) -> str:
    """A memory arm's prompt: R3's (`a55_simple.retrieval_prompt`, its decline line in) over the shown units, with the
    floor's prompt as the person's line."""
    info = {"at": at.isoformat(), "text": _FLOOR.format(request=probe.request)}
    return R3.retrieval_prompt(info, units, list(range(len(units))), decline=True)


def reading(cmset: C.CodeMemSet, picks: dict) -> dict:
    """What each memory arm shows before any model reads it, per cell then over the told cells: how often a probe is
    shown what it needs (`needed`; None on NT, which rests on nothing told), how many entries it is shown, and how
    many of those are another project's."""
    home = {t.id: ep.id for ep in cmset.episodes for t in ep.told}
    told_by_id = {t.id: t for ep in cmset.episodes for t in ep.told}
    got = {arm: defaultdict(list) for arm in MEMORY_ARMS}
    for i, ep in enumerate(cmset.episodes):
        for p in ep.probes:
            for arm in MEMORY_ARMS:
                ids = shown_ids(cmset, i, p, arm, picks)
                rec = {"gold": needed(p, told_by_id) <= set(ids), "shown": len(ids),
                       "other": sum(home[x] != ep.id for x in ids)}
                got[arm][p.cell].append(rec)
                if p.cell in C.TOLD_CELLS:
                    got[arm]["told"].append(rec)
    out = {}
    for arm, cells in got.items():
        out[arm] = {c: {"n": len(cells[c]),
                        "gold_shown": None if c == "NT" else round(float(np.mean([r["gold"] for r in cells[c]])), 4),
                        "shown": round(float(np.mean([r["shown"] for r in cells[c]])), 2),
                        "other_project": round(float(np.mean([r["other"] for r in cells[c]])), 2)}
                    for c in (*C.CELLS, "told") if cells[c]}
    return out


def memory_capped(proc: Path = Path("/proc/self/cgroup"), root: Path = Path("/sys/fs/cgroup")) -> bool:
    """Whether a cgroup memory limit holds this process: its own cgroup's ``memory.max``, or an ancestor's, is
    finite, as `systemd-run --scope -p MemoryMax=2G` sets it (CLAUDE.md). A torch process outside such a scope can be
    killed by the kernel and take the whole session with it (2026-10-06, three times; 2026-10-29)."""
    try:
        parts = [p for p in proc.read_text().strip().split("::", 1)[-1].split("/") if p]
    except OSError:
        return False
    for i in range(len(parts), 0, -1):
        try:
            if root.joinpath(*parts[:i], "memory.max").read_text().strip() != "max":
                return True
        except OSError:
            continue
    return False


ROOMY = 8 << 30                     # bytes of RAM above which an uncapped torch process cannot starve the machine


def total_ram(meminfo: Path = Path("/proc/meminfo")) -> int:
    """The machine's RAM in bytes (``MemTotal``), or 0 where it cannot be read."""
    try:
        for line in meminfo.read_text().splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return 0


def keys_allowed() -> bool:
    """Whether this process may load the embedding model. That is inside a memory-capped scope, or on a machine roomy
    enough that a torch process cannot starve it. The 16 GB laptop, where the coder app runs, is roomy; the 6 GB VPS
    is not, and an unreadable size counts as small."""
    return memory_capped() or total_ram() >= ROOMY


def cpu_keys():
    """The product's key, bge-small's CLS vector built as `a55_simple.plan` builds it, on the CPU: the search runs
    once and is pinned, so no machine's GPU arithmetic enters a pick. It loads torch, so it is refused outside a
    memory-capped scope on a machine under 8 GB (`keys_allowed`)."""
    if not keys_allowed():
        raise SystemExit("this loads the embedding model through torch: run it inside the 2 GB scope, `flock "
                         "/tmp/jepa-heavy.lock systemd-run --scope -p MemoryMax=2G --quiet nice -n 10 <command>` "
                         "(CLAUDE.md); outside one, a torch process can take the whole session down")
    from jepa.mind.encoder import Backbone

    bb = Backbone.from_pretrained(R3.BACKBONE, device="cpu")
    return R3.Keys(lambda texts: np.concatenate([bb(texts[i:i + 64])[2].float().numpy()
                                                 for i in range(0, len(texts), 64)]))


def write_picks(cmset: C.CodeMemSet, path, keys, keys_from: str = KEYS) -> dict:
    """Run R3's search over the set and pin it: the picks, the set's digest, the search's settings, the key it ran on
    (``keys_from`` names ``keys``), the code that made them, and the reading."""
    picks = picks_for(cmset, keys)
    obj = {"what": "R3's search over the code-with-memory told store, pinned for every model "
                   "(scripts/codemem_gen.py --write-picks)",
           "set_digest": set_digest(cmset), "n_probes": len(cmset.probes()), "search": search_settings(),
           "keys": keys_from, "day0": DAY0.isoformat(), "code": code_state(), "reading": reading(cmset, picks),
           "picks": picks}
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return obj


def load_picks(path, cmset: C.CodeMemSet, keys_from: str = KEYS) -> dict:
    """The pinned picks, refused when they were made for another set, with other settings, with another key than
    ``keys_from``, or from search code that was not committed."""
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"{path}: no picks here; the searched arms need --write-picks first")
    obj = json.loads(p.read_text(encoding="utf-8"))
    if obj.get("set_digest") != set_digest(cmset):
        raise SystemExit(f"{path} was made for another set; run --write-picks for this one")
    if obj.get("search") != search_settings():
        raise SystemExit(f"{path} was made with other search settings than R3's; run --write-picks again")
    if obj.get("keys") != keys_from:
        raise SystemExit(f"{path} was made with the key {obj.get('keys')!r}, not {keys_from!r}")
    if obj.get("code", {}).get("dirty", True):
        raise SystemExit(f"{path} was made from search code not yet committed; commit it, then --write-picks")
    return obj["picks"]


# ----- the prompt rows ---------------------------------------------------------------------------------------------


def prompt_rows(cmset: C.CodeMemSet, arms=ARMS, picks: dict | None = None) -> list[dict]:
    """One row per (probe, arm) for `codegen.py --prompts-file`: a unique ``task_id`` (``"{probe_id}:{arm}"``), the
    ``prompt`` asked verbatim, and ``probe_id``, ``arm`` and the prompt's sha256 carried through to the reply; a
    memory arm's row also carries the told ids it ``shown``. Fixed probe order, the arms in the order given, so the
    file is deterministic. The searched arms read ``picks`` (`load_picks`)."""
    unknown = [a for a in arms if a not in ALL_ARMS]
    if unknown:
        raise ValueError(f"unknown arm(s) {unknown}; the arms are {', '.join(ALL_ARMS)}")
    if picks is None and any(a in SEARCHED for a in arms):
        raise ValueError(f"{', '.join(a for a in arms if a in SEARCHED)} read R3's pinned picks (load_picks)")
    told_by_id = {t.id: t for ep in cmset.episodes for t in ep.told}
    at = day(fresh_session(cmset))
    rows = []
    for i, ep in enumerate(cmset.episodes):
        for p in ep.probes:
            for arm in arms:
                row = {"task_id": f"{p.probe_id}:{arm}", "set": "codemem", "arm": arm, "probe_id": p.probe_id,
                       "cell": p.cell}
                if arm in ARMS:
                    row["prompt"] = prompt_for(p, told_by_id, arm)
                else:
                    ids = shown_ids(cmset, i, p, arm, picks)
                    row |= {"prompt": memory_prompt(p, [unit(told_by_id[x]) for x in ids], at), "shown": ids}
                row["prompt_sha256"] = sha256(row["prompt"])
                rows.append(row)
    return rows


def write_prompts(cmset: C.CodeMemSet, path, arms=ARMS, picks: dict | None = None) -> int:
    """Write the prompt rows as JSONL; return the count. The directory is made if missing."""
    rows = prompt_rows(cmset, arms, picks)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return len(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--write-prompts", action="store_true", help="write the prompts JSONL for codegen --prompts-file")
    ap.add_argument("--write-picks", action="store_true",
                    help="run R3's search on the CPU and pin its picks in --picks (imports torch)")
    ap.add_argument("--episodes", default=None, help="authored episode JSON (default: the example episodes)")
    ap.add_argument("--arms", type=csv_list(choices=ALL_ARMS), default=list(ARMS),
                    help=f"comma-separated, of {', '.join(ALL_ARMS)} (default: floor,ceiling)")
    ap.add_argument("--picks", default=PICKS, help="R3's pinned picks, which the searched arms read")
    ap.add_argument("--out", default=None, help="where to write the prompts JSONL")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    if not (args.write_prompts or args.write_picks):
        raise SystemExit("pass --write-picks (R3's search, pinned) or --write-prompts (generation is codegen.py "
                         "--prompts-file)")
    if args.write_prompts and not args.out:
        raise SystemExit("--write-prompts needs --out")
    cmset = C.build(args.seed, args.episodes)
    if args.write_picks:
        obj = write_picks(cmset, ROOT / args.picks, cpu_keys())
        for arm, cells in obj["reading"].items():
            print(f"{arm}: every told entry shown on " + ", ".join(
                f"{c} {v['gold_shown']}" for c, v in cells.items() if v["gold_shown"] is not None)
                  + f"; {cells['told']['shown']} shown, {cells['told']['other_project']} another project's", flush=True)
        print(f"pinned {args.picks}", flush=True)
    if args.write_prompts:
        picks = load_picks(ROOT / args.picks, cmset) if any(a in SEARCHED for a in args.arms) else None
        n = write_prompts(cmset, args.out, args.arms, picks)
        print(f"wrote {args.out}: {n} prompt rows ({len(cmset.probes())} probes x {len(args.arms)} arms)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
