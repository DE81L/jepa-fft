#!/usr/bin/env python3
"""Wall 3's probes, read task by task against the stock model's greedy replies, at the attempt's size (the
registrations: `docs/plan/wall3-sample-claim.md` for the sampled probe, the section "The edit" of
`docs/plan/wall3-direction-claim.md` for the edit; `conclusions.md` "Open walls" 3). The predictions, their bars
and the verdict's words are fixed here and there, before any number.

The tasks (`scripts/wall3_probe_tasks.py` chose them): a seeded sample of the no-think replies the greedy decode
cut at 13,824 tokens (the runaways), and of the ones that finished (the control for harm). Two things can be done
to them, each into a file of its own and scored by the harness's own read:
- `--sampled`: decoded once more with the card's sampler at temperature 0.6;
- `--edited`: decoded by the EDITED weights, greedy, the direction removed from the blocks that write it.
Both are ATTEMPTS: sized to read a direction. The artefact states what its size can resolve.

Predictions, each able to fail:
- S1, the change ends the loops: the one-sided 95% lower bound of the runaways' ended share lies above one half.
- S2, the change harms the replies that finished: more than two in a hundred are harmed, a harmed reply being one
  cut at the budget, or ending and failing where its greedy reply passed. At 50 finished replies the bar is one,
  and the artefact says what zero or one harmed still allows.
- The net on the redone rows: the passes gained among the runaways, against the greedy-passing replies harmed
  among the finished, each scaled from its sample to its whole group.
The wall's bar for anything that ships says: runaways ended above the floor with a one-sided interval excluding
zero; the finished replies harmed no more than 2 of 100; the board's greedy row not below its own floor. This
read states the first two at the attempt's size and cannot read the third.

    python3 scripts/lcb_sample_read.py --smoke-check a.jsonl b.jsonl c.jsonl --json smoke.json
    python3 scripts/lcb_sample_read.py --sampled <file> --sampled-score <read artefact> --greedy-score <read artefact> \\
        --json docs/log/frontier/wall3-sample-read-no-think.json
    python3 scripts/lcb_sample_read.py --edited <file> --edited-score <read artefact> --greedy-score <read artefact> \\
        --json docs/log/frontier/wall3-edit-read-no-think.json
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import bench_general as BG  # noqa: E402  the exact paired test
import lcb_v6 as L  # noqa: E402  iter_lines_of_replies, row_seed, decode_signature, SERVER_FIELDS

TASKS = "docs/log/frontier/wall3-probe2-tasks.json"
TEMPERATURE = 0.6
SAMPLE_SEED = 20261127
HARMED_PER_HUNDRED = 2       # the wall's own bar; the attempt's bar is the same rate at its size
ROW = L.RELEASE_COUNT        # the row the projection speaks about: 1055 problems
KINDS = {
    "sampled": {"tag": "wall3-sample", "cause": "under the card's sampler at 0.6",
                "what": "wall 3's sampled probe read task by task against the stock model's greedy replies: one "
                        "draw, the card's sampler at temperature 0.6, an attempt at its size, never a row",
                "fix": "the board's other reopen condition is next (draws read inside a selection)"},
    "edited": {"tag": "wall3-edit", "cause": "with the direction removed from the blocks that write it",
               "what": "wall 3's edit read task by task against the stock model's greedy replies: the direction "
                       "removed from the blocks that write it, greedy, an attempt at its size, never a row",
               "fix": "the direction reads the loop but does not carry it: the next edit is the readers after the "
                      "boundary, or a subspace"},
}


def here(path: str) -> Path:
    return Path(path) if Path(path).is_absolute() else ROOT / path


def binom_tail(k: int, n: int, p: float) -> float:
    """P(X >= k) for X ~ Binomial(n, p)."""
    return sum(math.comb(n, i) * p ** i * (1.0 - p) ** (n - i) for i in range(k, n + 1))


def exact_interval(k: int, n: int, alpha: float = 0.05) -> list[float]:
    """Clopper-Pearson by bisection on the binomial tail: honest at 0 of n, where a bootstrap's interval
    collapses to a point (`a40_replies.exact_interval`, carried)."""
    def cdf(j: int, p: float) -> float:
        return sum(math.comb(n, i) * p ** i * (1.0 - p) ** (n - i) for i in range(j + 1))

    def solve(f) -> float:
        a, b = 0.0, 1.0
        for _ in range(60):
            m = (a + b) / 2
            a, b = (m, b) if f(m) > 0 else (a, m)
        return (a + b) / 2

    lo = 0.0 if k == 0 else solve(lambda p: alpha / 2 - (1.0 - cdf(k - 1, p)))
    hi = 1.0 if k == n else solve(lambda p: cdf(k, p) - alpha / 2)
    return [round(lo, 4), round(hi, 4)]


def exact_lower(k: int, n: int, alpha: float = 0.05) -> float:
    """The one-sided lower bound: the smallest rate at which k of n is still more than a 1-in-20 event (the tail
    P(X >= k) grows with the rate, so the bound is where it rises through alpha)."""
    if k == 0:
        return 0.0
    a, b = 0.0, 1.0
    for _ in range(60):
        m = (a + b) / 2
        a, b = (a, m) if binom_tail(k, n, m) > alpha else (m, b)
    return round((a + b) / 2, 4)


def s1_threshold(n: int) -> int:
    """How many of n must end for S1's bar (the one-sided bound above one half); n + 1 when none can."""
    return next((k for k in range(n + 1) if exact_lower(k, n) > 0.5), n + 1)


def tokens(row: dict) -> int | None:
    return (row.get("usage") or {}).get("completion_tokens")


def by_id(path: Path, name: str) -> dict[str, dict]:
    rows = {}
    for r in L.iter_lines_of_replies(path):
        if r["question_id"] in rows:
            raise SystemExit(f"{name}: {path} holds {r['question_id']} twice")
        rows[r["question_id"]] = r
    if not rows:
        raise SystemExit(f"{name}: {path} holds no rows")
    return rows


def echoes(server: dict, row: dict) -> dict:
    """Where the server's echo of the sampler it applied differs from the row's own decode, field by field. The
    server keeps its sampler in single precision and echoes that: 0.6 comes back as 0.6000000238418579. A number
    is the same when it is the row's to six significant digits, not only when it is the row's double. (The first
    smoke on the laptop, 2026-11-28, failed this control on exactly those last digits, with the sampler honoured.)"""
    off = {}
    for k in L.SERVER_FIELDS:
        s, r = server.get(k), row.get(k)
        if s == r:
            continue
        try:
            same = not isinstance(r, bool) and math.isclose(float(s), float(r), rel_tol=1e-6, abs_tol=0.0)
        except (TypeError, ValueError):
            same = False
        if not same:
            off[k] = [s, r]
    return off


def smoke_check(a) -> int:
    """The sampled job's control step, before the long decode: the server honours the seed (the same seeds decode
    the same replies twice), the temperature (other seeds decode other replies), the sampler is not the greedy one,
    and the server echoed the sampler these rows say they were decoded with. A control that fails stops the job
    here, at three short files."""
    tag = KINDS["sampled"]["tag"]
    rows = {k: by_id(here(p), k) for k, p in (("a", a.smoke_check[0]), ("b", a.smoke_check[1]), ("c", a.smoke_check[2]))}
    ids = sorted(rows["a"])
    greedy = by_id(here(a.greedy), "the greedy file")
    if sorted(rows["b"]) != ids or sorted(rows["c"]) != ids:
        raise SystemExit(f"the three smoke files hold different ids: {[sorted(v) for v in rows.values()]}")
    same = [t for t in ids if rows["a"][t]["reply"] == rows["b"][t]["reply"]]
    other = [t for t in ids if rows["a"][t]["reply"] != rows["c"][t]["reply"]]
    vs_greedy = [t for t in ids if rows["a"][t]["reply"] != greedy[t]["reply"]]
    checks = [
        {"check": "the same seeds decode the same replies twice (the seed is honoured)", "holds": len(same) == len(ids),
         "detail": f"{len(same)} of {len(ids)} identical"},
        {"check": "other seeds decode other replies (the temperature is honoured: not greedy)", "holds": len(other) >= 1,
         "detail": f"{len(other)} of {len(ids)} differ"},
        {"check": "a sampled reply is not the greedy one", "holds": len(vs_greedy) >= 1,
         "detail": f"{len(vs_greedy)} of {len(ids)} differ from the greedy reply"},
    ]
    for k, seed in (("a", a.sample_seed), ("b", a.sample_seed), ("c", a.sample_seed + 1)):
        bad = [t for t in ids if rows[k][t]["decoding"].get("seed") != L.row_seed(seed, t, "no-think")
               or rows[k][t]["decoding"].get("temperature") != a.temperature]
        checks.append({"check": f"file {k} carries the registered decode on every row", "holds": not bad,
                       "detail": f"{len(ids) - len(bad)} of {len(ids)}"})
    # the server's own word on the sampler it applied (the first row decoded in file a asked for it under __verbose)
    asked = [t for t in ids if rows["a"][t].get("server")]
    if asked:
        t0 = asked[0]
        off = echoes(rows["a"][t0]["server"], rows["a"][t0]["decoding"])
        detail = f"server {rows['a'][t0]['server']}" + (f"; differs from the row: {off}" if off else "")
    else:
        off, detail = {"echo": "nothing"}, "the server echoed no settings: was the first row asked?"
    checks.append({"check": "the server echoed the sampler its row carries (temperature, top_p, top_k, min_p, "
                            "repetition penalty and its window, the order, the seed)",
                   "holds": not off, "detail": detail})
    speeds = [rows[k][t].get("decode_tok_s") for k in rows for t in ids if rows[k][t].get("decode_tok_s")]
    out = {"what": "wall 3's sampled probe, the smoke's controls (never a result)",
           "temperature": a.temperature, "seeds": {"a": a.sample_seed, "b": a.sample_seed, "c": a.sample_seed + 1},
           "checks": checks, "speed": {k: {"decode_tok_s": [rows[k][t].get("decode_tok_s") for t in ids],
                                           "seconds": [rows[k][t].get("seconds") for t in ids],
                                           "completion_tokens": [tokens(rows[k][t]) for t in ids],
                                           "finish": [rows[k][t].get("finish") for t in ids]} for k in rows}}
    if speeds:
        tasks = json.loads(here(a.tasks).read_text(encoding="utf-8"))
        per_row = tasks["greedy_budget"][0]
        out["ceiling_hours"] = round(len(tasks["order"]) * per_row / min(speeds) / 3600, 2)
        out["ceiling_what"] = (f"if every one of the {len(tasks['order'])} replies ran to the cap of {per_row} at the "
                               f"slowest smoke speed ({min(speeds):.0f} new tokens a second)")
    holds = all(c["holds"] for c in checks)
    out["holds"] = holds
    if a.json:
        here(a.json).parent.mkdir(parents=True, exist_ok=True)
        here(a.json).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    for c in checks:
        print(f"[{tag}] {'holds' if c['holds'] else 'FAILS'}: {c['check']} -- {c['detail']}", flush=True)
    for k, s in out["speed"].items():
        print(f"[{tag}] {k}: finish {s['finish']}, completion tokens {s['completion_tokens']}, seconds "
              f"{s['seconds']}, decode tok/s {s['decode_tok_s']}", flush=True)
    if "ceiling_hours" in out:
        print(f"[{tag}] {out['ceiling_what']}: {out['ceiling_hours']} h", flush=True)
    print(f"[{tag}] the smoke's controls " + ("hold" if holds else "DO NOT hold: the job stops here"), flush=True)
    return 0 if holds else 1


def scored(path: Path, name: str, greedy: bool) -> dict[str, tuple[bool, str]]:
    """A read artefact's task-by-task verdicts, one mode, the decode it is expected to be."""
    art = json.loads(path.read_text(encoding="utf-8"))
    if art.get("decoding", {}).get("greedy") is not greedy:
        raise SystemExit(f"{name}: {path} is {'a greedy' if art['decoding'].get('greedy') else 'a sampled'} read, "
                         f"not {'greedy' if greedy else 'sampled'}: the pairs would be the same decode twice")
    if sorted(art.get("modes", {})) != ["no-think"]:
        raise SystemExit(f"{name}: {path} holds modes {sorted(art.get('modes', {}))}, not the no-think rows alone")
    per = art["modes"]["no-think"].get("per_task")
    if not per:
        raise SystemExit(f"{name}: {path} was written before the read kept task-by-task verdicts: re-run the read")
    return {r["qid"]: (bool(r["passed"]), r.get("difficulty")) for r in per}


def read_probe(a) -> dict:
    kind = "edited" if getattr(a, "edited", "") else "sampled"
    k = KINDS[kind]
    probe_path = a.edited if kind == "edited" else a.sampled
    probe_score_path = a.edited_score if kind == "edited" else a.sampled_score
    tasks = json.loads(here(a.tasks).read_text(encoding="utf-8"))
    greedy = by_id(here(a.greedy), "the greedy file")
    probe = by_id(here(probe_path), f"the {kind} file")
    want = set(tasks["order"])
    controls: list[dict] = []

    def control(name: str, ok: bool, detail: str) -> None:
        controls.append({"control": name, "holds": bool(ok), "detail": detail})
        if not ok:
            raise SystemExit(f"{name}: {detail}")

    control("the probe's file holds the whole probe, no foreign row", set(probe) == want,
            f"{len(want - set(probe))} of the probe's {len(want)} rows missing, "
            f"{len(set(probe) - want)} foreign; a stopped run resumes before it is read")
    runaways_g = {t for t, r in greedy.items() if r.get("finish") == "length"}
    finished_g = {t for t, r in greedy.items() if r.get("finish") == "stop"}
    R, F = tasks["runaways"], tasks["finished_sample"]
    control("both groups are samples of the greedy file's own groups",
            set(R) <= runaways_g and set(F) <= finished_g and len(set(R) & runaways_g) == len(R)
            and len(set(F) & finished_g) == len(F) and len(R) == len(set(R)) and len(F) == len(set(F))
            and sorted(R + F) == sorted(want),
            f"{len(R)} runaways of the greedy file's {len(runaways_g)}, {len(F)} finished of its {len(finished_g)}")
    stock = {(greedy[t]["gguf"], greedy[t].get("spec")) for t in want}
    budget = tasks["greedy_budget"]
    if kind == "sampled":
        signatures, bad = set(), []
        for t, r in probe.items():
            d = r.get("decoding") or {}
            signatures.add(L.decode_signature(r))
            if (r["mode"] != "no-think" or d.get("temperature") != a.temperature or budget != [a.budget]
                    or d.get("max_tokens") != a.budget or d.get("seed") != L.row_seed(a.sample_seed, t, "no-think")
                    or (r["gguf"], r.get("spec")) not in stock):
                bad.append(t)
        control("every sampled row carries the registered decode, budget, seed and quant", not bad and len(signatures) == 1,
                f"{len(bad)} rows off ({bad[:4]}), {len(signatures)} decode signatures; budget {budget}")
    else:
        want_decoding = {"temperature": 0, "top_p": 1, "max_tokens": a.budget}
        bad = [t for t, r in probe.items()
               if r["mode"] != "no-think" or budget != [a.budget] or (r.get("decoding") or {}) != want_decoding
               or r["gguf"] in {g for g, _ in stock} or r.get("spec") not in {s for _, s in stock}]
        one_gguf = len({r["gguf"] for r in probe.values()}) == 1
        control("every edited row is the stock greedy decode, at the same budget, from ONE other model file with "
                "the same drafter", not bad and one_gguf,
                f"{len(bad)} rows off ({bad[:4]}); model files {sorted({r['gguf'] for r in probe.values()})}; "
                f"budget {budget}")
    p_score = scored(here(probe_score_path), f"the {kind} read", greedy=(kind == "edited"))
    g_score = scored(here(a.greedy_score), "the greedy read", greedy=True)
    control(f"the {kind} read scored exactly the probe's rows", set(p_score) == want,
            f"{len(want ^ set(p_score))} ids differ")
    if kind == "sampled":
        control("the greedy read scored exactly the finished sample", set(g_score) == set(F),
                f"{len(set(F) ^ set(g_score))} ids differ")
    else:
        model = lambda p: json.loads(here(p).read_text(encoding="utf-8")).get("model", {})  # noqa: E731
        # A read names its model file by the path it was given, a row by the file's name: compared by name. (The
        # edit job's cold read, 2026-11-28: as strings this control refused every real pair after the decode.)
        name = lambda p: Path(str(p)).name  # noqa: E731
        pm, gm = model(probe_score_path), model(a.greedy_score)
        control("the edited read is of the edited file and the greedy read of the stock one",
                name(pm.get("gguf")) == name(next(iter(probe.values()))["gguf"])
                and name(gm.get("gguf")) == name(next(iter(greedy.values()))["gguf"])
                and name(pm.get("gguf")) != name(gm.get("gguf")),
                f"edited read {pm.get('gguf')}, greedy read {gm.get('gguf')}")
        control("the greedy read scored at least the finished sample", set(F) <= set(g_score),
                f"{len(set(F) - set(g_score))} of the finished sample unscored")

    ended = [t for t in R if probe[t].get("finish") == "stop"]
    r_pass = [t for t in R if p_score[t][0]]
    cut_f = [t for t in F if probe[t].get("finish") != "stop"]
    kept = [t for t in F if g_score[t][0] and p_score[t][0]]
    lost = [t for t in F if g_score[t][0] and not p_score[t][0] and t not in cut_f]
    lost_cut = [t for t in F if g_score[t][0] and t in cut_f]
    won = [t for t in F if not g_score[t][0] and p_score[t][0]]
    harmed = cut_f + lost                      # cut at the budget, or ended and failing where greedy passed
    g_pass = sum(1 for t in F if g_score[t][0])
    f_pass = sum(1 for t in F if p_score[t][0])
    lower = exact_lower(len(ended), len(R))
    s1 = lower > 0.5
    bar = max(1, round(HARMED_PER_HUNDRED * len(F) / 100))
    s2 = len(harmed) > bar
    scale_r = len(tasks["runaways_all"]) / len(R)
    scale_f = len(finished_g) / len(F)
    gained_row = len(r_pass) * scale_r
    lost_row = (len(lost_cut) + len(lost)) * scale_f
    net = gained_row - lost_row
    reasoning = {name: sum(1 for t in ids if (probe[t].get("reasoning_chars") or 0) > 0)
                 for name, ids in (("runaways", R), ("finished", F))}

    def tok_median(rows: dict, ids: list[str]) -> float | None:
        got = [tokens(rows[t]) for t in ids if tokens(rows[t]) is not None]
        return statistics.median(got) if got else None

    def half(ids: list[str], i: int) -> list[str]:
        return sorted(ids)[i::2]

    def group(ids: list[str]) -> dict:
        return {"n": len(ids), "ended": sum(1 for t in ids if probe[t].get("finish") == "stop"),
                "passed": sum(1 for t in ids if p_score[t][0]),
                "cut": sum(1 for t in ids if probe[t].get("finish") != "stop"),
                "harmed": sum(1 for t in ids if t in harmed),
                "harmed_passing_at_greedy": sum(1 for t in ids if t in lost or t in lost_cut)}

    bar_text = f"more than {bar} of {len(F)} harmed (two in a hundred at this size)"
    # The verdict is its claim page's registered sentence, word for word; what the number was goes beside it. (The
    # sampled probe's first read, 2026-11-28, came out in another sentence than its page had fixed.)
    not_shown = ("the loops are not shown to be a greedy artefact at 0.6 on this row: hit again, or change wall"
                 if kind == "sampled" else
                 f"the loops are not shown to end {k['cause']} on this row: hit again, or change wall")
    verdict = (f"a crack: the loops end {k['cause']} and the finished replies are not harmed beyond the wall's bar"
               if s1 and not s2 else
               f"the loops end {k['cause']}, and it harms the finished replies beyond the wall's bar ({bar} of "
               f"{len(F)}): {k['fix']}" if s1 else not_shown)
    verdict_detail = "" if s1 else (f"the lower bound of the ended share ({100 * lower:.1f}%, one-sided 95%) does "
                                    f"not pass one half")
    cracks = []
    if len(R) - len(ended):
        cracks.append({"cell": f"runaways still cut at 13,824 {k['cause']}", "number": len(R) - len(ended),
                       "expected": 0, "why": "none, if this change ended the loops",
                       "cheapest_probe": "their text against the finished replies (scripts/lcb_cut_read.py)",
                       "cost": "CPU"})
    if len(lost):
        cracks.append({"cell": "replies that end under the change and fail where the stock model passed",
                       "number": len(lost), "expected": 0,
                       "why": "the change alone turned a passing reply into a failing one",
                       "cheapest_probe": "k draws on these tasks, read by the first that runs", "cost": "GPU"})
    if sum(reasoning.values()):
        cracks.append({"cell": "rows with a reasoning block the no-think decode should not write",
                       "number": sum(reasoning.values()), "expected": 0,
                       "why": "a sampled <think> moves the code out of the reply, and the scorer sees none",
                       "cheapest_probe": "read those rows' reasoning_head", "cost": "CPU"})
    finished_greedy_share = round(g_pass / len(F), 4)
    out = {
        "what": k["what"],
        "inputs": {"kind": kind, "tasks": a.tasks, "greedy": a.greedy, "probe": probe_path,
                   "probe_score": probe_score_path, "greedy_score": a.greedy_score, "budget": a.budget,
                   **({"temperature": a.temperature, "sample_seed": a.sample_seed} if kind == "sampled" else
                      {"edited_gguf": next(iter(probe.values()))["gguf"]})},
        "controls": controls,
        "what_this_size_can_read": {
            "S1_needs_ended": s1_threshold(len(R)), "S1_of": len(R),
            "S2_bar": f"at most {bar} of {len(F)} harmed",
            "harmed_at_bar_two_sided95": exact_interval(bar, len(F)),
            "nothing_harmed_two_sided95": exact_interval(0, len(F)),
            "note": "an attempt: it reads a direction. The wall's own rate (2 of 100) is confirmed only by a "
                    "full-size run, which this size cannot stand in for"},
        "runaways": {"n": len(R), "of": len(tasks["runaways_all"]), "ended": len(ended),
                     "ended_share": round(len(ended) / len(R), 4),
                     "ended_one_sided95_lower": lower, "ended_two_sided95": exact_interval(len(ended), len(R)),
                     "passed": len(r_pass), "passed_two_sided95": exact_interval(len(r_pass), len(R)),
                     "completion_tokens_median_probe": tok_median(probe, R),
                     "completion_tokens_median_greedy": tok_median(greedy, R),
                     "floor": {"ended": 0, "passed": 0, "what": "the same rows at the same budget, the stock model"},
                     "ceiling": {"ended": len(R), "what": "every runaway ends"},
                     "reference": {"finished_greedy_pass_share": finished_greedy_share,
                                   "what": "the runaways pass as the finished replies do at greedy, once ended"},
                     "by_difficulty": {d: {"n": sum(1 for t in R if p_score[t][1] == d),
                                          "ended": sum(1 for t in R if p_score[t][1] == d and t in ended)}
                                      for d in sorted({p_score[t][1] for t in R})}},
        "finished": {"n": len(F), "of": len(finished_g), "greedy_passed": g_pass, "probe_passed": f_pass,
                     "kept": len(kept), "won": len(won), "lost": len(lost), "lost_cut": len(lost_cut),
                     "cut": len(cut_f), "harmed": len(harmed), "harmed_two_sided95": exact_interval(len(harmed), len(F)),
                     "mcnemar_won_lost": {"won": len(won), "lost": len(lost) + len(lost_cut),
                                          "p": BG.mcnemar_exact(len(won), len(lost) + len(lost_cut))},
                     "completion_tokens_median_probe": tok_median(probe, F),
                     "completion_tokens_median_greedy": tok_median(greedy, F),
                     "floor": {"harmed": 0, "probe_passed": "greedy_passed", "what": "the change alters nothing"},
                     "ceiling": {"harmed": len(F), "what": "every finished reply cut or lost"}},
        "probe_rows_with_reasoning": reasoning,
        "halves": {"runaways": {"even": group(half(R, 0)), "odd": group(half(R, 1))},
                   "finished": {"even": group(half(F, 0)), "odd": group(half(F, 1))}},
        "projection": {"what": "on the redone rows: passes gained among the runaways against greedy-passing "
                               "replies harmed among the finished, each scaled from its sample to its whole group",
                       "gained": round(gained_row, 2), "lost": round(lost_row, 2),
                       "scale": {"runaways": round(scale_r, 4), "finished": round(scale_f, 4)},
                       "net_problems": round(net, 2), "net_points_of_the_row": round(100 * net / ROW, 2),
                       "floor": {"net_problems": round(-(g_pass * scale_f), 2),
                                 "what": "nothing gained and every greedy pass in the sample lost"},
                       "ceiling": {"net_problems": round(float(len(R) * scale_r), 2),
                                   "what": "every runaway passes, nothing lost"}},
        "predictions": {"S1_ends_the_loops": {"holds": s1, "bar": "one-sided 95% lower bound above 0.5",
                                              "lower": lower, "cause": k["cause"]},
                        "S2_harms_the_finished": {"holds": s2, "bar": bar_text, "harmed": len(harmed)}},
        "spend_bar": {"runaways_ended_above_the_floor": {"holds": lower > 0, "lower": lower},
                      "finished_harmed_no_more_than_two_in_a_hundred": {
                          "holds": len(harmed) <= bar, "harmed": len(harmed), "bar": f"at most {bar} of {len(F)}",
                          "reads_as": exact_interval(len(harmed), len(F))},
                      "board_greedy_row_above_its_floor": "unread here"},
        "verdict": verdict, "verdict_detail": verdict_detail, "cracks": cracks,
    }
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--smoke-check", nargs=3, metavar=("A", "B", "C"), default=None,
                    help="the sampled job's control step: the same rows at seeds S, S and S+1")
    ap.add_argument("--tasks", default=TASKS)
    ap.add_argument("--greedy", default="docs/log/eval/lcb-v6-minicpm5/replies-budget13824-no-think.jsonl")
    ap.add_argument("--sampled", default="")
    ap.add_argument("--sampled-score", default="")
    ap.add_argument("--edited", default="")
    ap.add_argument("--edited-score", default="")
    ap.add_argument("--greedy-score", default="")
    ap.add_argument("--temperature", type=float, default=TEMPERATURE)
    ap.add_argument("--sample-seed", type=int, default=SAMPLE_SEED)
    ap.add_argument("--budget", type=int, default=13824)
    ap.add_argument("--json", default="")
    args = ap.parse_args(argv)
    if args.smoke_check:
        return smoke_check(args)
    kinds = [name for name in ("sampled", "edited") if getattr(args, name)]
    if len(kinds) != 1:
        ap.error("the read wants one probe: --sampled with --sampled-score, or --edited with --edited-score")
    if not args.greedy_score or (kinds == ["sampled"] and not args.sampled_score) or \
            (kinds == ["edited"] and not args.edited_score):
        ap.error(f"the {kinds[0]} read wants its score file and --greedy-score")
    tag = KINDS[kinds[0]]["tag"]
    out = read_probe(args)
    if args.json:
        here(args.json).parent.mkdir(parents=True, exist_ok=True)
        here(args.json).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    r, f, p, size = out["runaways"], out["finished"], out["projection"], out["what_this_size_can_read"]
    print(f"[{tag}] this size reads: S1 from {size['S1_needs_ended']} of {size['S1_of']} ended; S2's bar "
          f"{size['S2_bar']} (reads as {size['harmed_at_bar_two_sided95']}); nothing harmed reads as "
          f"{size['nothing_harmed_two_sided95']}", flush=True)
    print(f"[{tag}] runaways (n = {r['n']} of {r['of']}): {r['ended']} END at the budget "
          f"({100 * r['ended_share']:.1f}%, one-sided 95% lower bound {100 * r['ended_one_sided95_lower']:.1f}%), "
          f"{r['passed']} pass (the stock model on the same rows: 0 end, 0 pass); by difficulty {r['by_difficulty']}",
          flush=True)
    print(f"[{tag}] finished (n = {f['n']} of {f['of']}): greedy passed {f['greedy_passed']}, probe "
          f"{f['probe_passed']}; kept {f['kept']}, won {f['won']}, lost {f['lost']} and {f['lost_cut']} cut where "
          f"greedy passed; harmed {f['harmed']} of {f['n']} (bar: at most {size['S2_bar'].split()[2]}); McNemar "
          f"{f['mcnemar_won_lost']}; probe rows with a reasoning block {out['probe_rows_with_reasoning']}",
          flush=True)
    print(f"[{tag}] projection on the redone rows: +{p['gained']} gained, -{p['lost']} lost "
          f"(scaled {p['scale']}), net {p['net_problems']} problems = {p['net_points_of_the_row']} points of the row",
          flush=True)
    print(f"[{tag}] S1 the change ends the loops: {out['predictions']['S1_ends_the_loops']['holds']}; "
          f"S2 harms the finished beyond the bar: {out['predictions']['S2_harms_the_finished']['holds']}",
          flush=True)
    print(f"[{tag}] verdict: {out['verdict']}", flush=True)
    if args.json:
        print(f"[{tag}] wrote {args.json}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
