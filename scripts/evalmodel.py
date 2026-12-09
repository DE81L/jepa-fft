#!/usr/bin/env python3
"""Phase B of the endgame (decision 79): evaluate any model on all our bars, the same way, and read them side by side.

`--write-config` writes the job that evaluates one model, `configs/eval-<name>.json`, chaining the scripts the bars
already use, so every model meets the same prompts, allowance and scorer:
- the standard bars, HumanEval+ and MBPP+ (`codegen.py` answers, `codebars.py` scores);
- the code-with-memory set, all four authored batches (`codemem_gen.py` writes the prompts, `codegen.py` answers,
  `codemem_score.py` scores the floor, with the told facts absent, the ceiling, with them given in the turn, and the
  memory arms, what the product's search R3 shows from the told store, from picks pinned once for every model).
The model is one of:
- `shipped`: the product's base, Qwen3-1.7B on Co's weights with the adapters off, thinking at the product's budget;
- `shipped-nothink`: the same base answering directly;
- `hf:<id>`: any Hugging Face chat model answering directly, in 4-bit with `--nf4`;
- `looped:<run dir>@<k>`: our looped model, a trained `a64_coderun` run read at k loops.
Phase C's bars are opt-in, since each costs hours: `--agentic` adds Level 1 (`scripts/codeagent.py`, turn 1 the
standard bars' own replies) and `--exercism` adds aider's Exercism cells (`scripts/exercism.py`: X, and X′ once its
control and leak check have passed). The job runs on the laptop under decision 77's thermal lines, or on a rented
box with `--box` (no sensor there, so `--no-guard`). Each step resumes, and the new row is added to the registry
`configs/leaderboard.json`.

`--leaderboard` reads every registered row's artefacts and writes `docs/log/leaderboard.json` and a markdown table
beside it. Each bar per model carries its value with its 95% interval, its n, and an exact paired McNemar against
the reference row (the shipped base) on the tasks both answered. A row missing a bar shows nothing there; nothing
is read from a partial run.

    python3 scripts/evalmodel.py --write-config --model hf:Qwen/Qwen2.5-Coder-1.5B-Instruct --name coder-1.5b
    python3 scripts/evalmodel.py --leaderboard
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import bench_general as BG  # noqa: E402  the exact paired test
import codemem_gen as CG  # noqa: E402
import run_job as RJ  # noqa: E402  the job-name rule the laptop enforces

REGISTRY = "configs/leaderboard.json"
OUT = "docs/log/leaderboard.json"
CODEMEM = ",".join(f"configs/codemem-episodes-batch{i}.json" for i in (1, 2, 3, 4))
SETS = ("humanevalplus", "mbppplus")
ENV = {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "TOKENIZERS_PARALLELISM": "false",
       "OMP_NUM_THREADS": "1"}


def say(message: str) -> None:
    print(f"[evalmodel] {message}", flush=True)


def looped(spec: str) -> tuple[str, int] | None:
    """``looped:<run dir>@<k>``: a trained `a64_coderun` run, read at k loops; None for any other spec."""
    m = re.fullmatch(r"looped:(.+)@(\d+)", spec)
    return (m.group(1), int(m.group(2))) if m else None


def model_flags(spec: str, nf4: bool) -> list:
    """codegen's flags for a model spec."""
    if spec == "shipped":
        return ["--thinking", "on"]
    if spec == "shipped-nothink":
        return ["--thinking", "off"]
    if spec.startswith("hf:") and len(spec) > 3:
        return ["--model", spec[3:], "--thinking", "off", *(["--nf4"] if nf4 else [])]
    if spec.startswith("hf-think:") and len(spec) > 9:        # decision 90's thinking row: the model's own switch
        return ["--model", spec[9:], "--thinking", "on", *(["--nf4"] if nf4 else [])]
    raise SystemExit(f"--model is shipped, shipped-nothink, hf:<id> or hf-think:<id>, got {spec!r}")


def thinks(spec: str) -> bool:
    """Whether a spec's row thinks: the shipped base, or a thinking row."""
    return spec == "shipped" or spec.startswith("hf-think:")


def codemem_prompts(spec: str) -> list:
    """codemem_gen's arguments for a model: every arm, the memory arms from R3's pinned picks; the thinking base the
    floor and the ceiling only. Its six arms would take 8-17 laptop hours, and it is the reasoning baseline, not the
    subject of the memory claim (the managing session's call, 2026-10-27)."""
    arms = CG.ARMS if spec == "shipped" else CG.ALL_ARMS
    return ["--write-prompts", "--episodes", CODEMEM, "--arms", ",".join(arms),
            *(["--picks", CG.PICKS] if any(a in CG.SEARCHED for a in arms) else [])]


def paths_for(name: str) -> dict:
    base = f"docs/log/eval/{name}"
    return {"standard_replies": f"{base}/standard-replies.jsonl", "standard": f"{base}/standard.json",
            "codemem_prompts": f"runs/eval-{name}-codemem-prompts.jsonl",
            "codemem_replies": f"{base}/codemem-replies.jsonl", "codemem": f"{base}/codemem.json",
            "agentic_work": f"{base}/agentic", "agentic": f"{base}/agentic.json",
            "x_work": f"{base}/exercism", "x": f"{base}/exercism.json",
            "xprime_work": f"{base}/xprime", "xprime": f"{base}/xprime.json"}


EXERCISM_CHECK = {"x": "docs/log/exercism-check.json", "xprime": "docs/log/exercism-check-xprime.json"}
XPRIME_LEAKS = "docs/log/xprime-leakcheck.json"


def xprime_ready(root: Path = ROOT) -> bool:
    """Whether X′ may be read: its control passed and its leak check found nothing (`scripts/exercism.py`)."""
    files = [root / EXERCISM_CHECK["xprime"], root / XPRIME_LEAKS]
    return all(f.exists() and json.loads(f.read_text()).get("ok") for f in files)


def phase_c_steps(name: str, spec: str, t1: str, *, nf4: bool, box: bool, batch: int, agentic: bool,
                  exercism: bool) -> tuple[list, list]:
    """Phase C's bars for one model, each opt-in since each costs hours: Level 1 (`scripts/codeagent.py`, turn 1 the
    standard bars' own replies, ``t1``) and the Exercism cells (`scripts/exercism.py`: X, and X′ once it is ready),
    each control run again in this machine's box first."""
    if (agentic or exercism) and thinks(spec):
        raise SystemExit("--agentic and --exercism read a model that answers directly; the shipped base thinks, and "
                         "so does a thinking row (use shipped-nothink or hf:<id>)")
    p = paths_for(name)
    model = ["--model", spec, *(["--nf4"] if nf4 else []), "--device", "cuda", "--batch", batch, "--resume",
             *(["--no-guard"] if box else ["--read-every", 0.1, "--start-below", 70])]
    steps, outputs = [], []
    if agentic:
        steps += [{"script": "codeagent.py", "args": ["--mode", "run", *model, "--t1", t1, "--work", p["agentic_work"]]},
                  {"script": "codeagent.py", "args": ["--mode", "score", "--work", p["agentic_work"]]},
                  {"script": "codeagent.py", "args": ["--mode", "read", "--work", p["agentic_work"], "--json",
                                                      p["agentic"]]}]
        outputs += [p["agentic_work"], p["agentic"]]
    for which in (("x", "xprime") if xprime_ready() else ("x",)) if exercism else ():
        steps += [{"script": "exercism.py", "args": ["--mode", "check", "--set", which]},
                  {"script": "exercism.py", "args": ["--mode", "run", "--set", which, *model, "--work",
                                                     p[f"{which}_work"]]},
                  {"script": "exercism.py", "args": ["--mode", "read", "--work", p[f"{which}_work"], "--json",
                                                     p[which]]}]
        outputs += [EXERCISM_CHECK[which], p[f"{which}_work"], p[which]]
    return steps, outputs


def config_for(name: str, spec: str, *, nf4: bool = False, box: bool = False, batch: int = 4, agentic: bool = False,
               exercism: bool = False, standard_only: bool = False) -> dict:
    """The job that evaluates one model on every bar, Phase C's among them when asked for. With `standard_only`, the
    standard bars alone: HumanEval+ and MBPP+, what decision 90's base search reads. Code-with-memory v1 is the bar
    decision 86 found too weak to adjudicate, and v2 (codemem_stale) replaces it on the winner."""
    # The name becomes the job name eval-<name>, which run_job refuses unless it matches NAME_PATTERN (it names the
    # manifest file and the results commit). Checked here, so a bad name fails at write time, not after a round trip.
    if not (re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name) and re.fullmatch(RJ.NAME_PATTERN, f"eval-{name}")):
        raise SystemExit(f"--name is lower-case letters, digits, dashes and underscores (no dots: the job eval-<name> "
                         f"must match run_job's {RJ.NAME_PATTERN}), got {name!r}")
    p = paths_for(name)
    run = ["--device", "cuda", "--batch", batch, "--resume", *(["--no-guard"] if box else
                                                               ["--read-every", 0.1, "--start-below", 70])]
    if looped(spec):
        if standard_only:
            raise SystemExit("--standard-only is for a model codegen answers; a looped row runs its own pipeline")
        return looped_config(name, spec, box=box, agentic=agentic, exercism=exercism)
    flags = model_flags(spec, nf4)
    if spec.startswith("hf-think:") and not standard_only:
        raise SystemExit("a thinking row is standard-only by its pre-registration (frontier-campaign.md, 'Thinking "
                         "rows'): pass --standard-only")
    extra, extra_out = phase_c_steps(name, spec, p["standard_replies"], nf4=nf4, box=box, batch=batch,
                                     agentic=agentic, exercism=exercism)
    standard = [
        {"script": "codegen.py", "args": [*flags, "--sets", ",".join(SETS), "--out", p["standard_replies"], *run]},
        {"script": "codebars.py", "args": ["--mode", "score", "--replies", p["standard_replies"], "--arm", name,
                                           "--json", p["standard"]]},
    ]
    if standard_only:
        think_note = ("Thinking through the model's own template switch under the product's budget (1,536 thinking "
                      "tokens closed the way the product closes them, then the shipped answer allowance), as "
                      "frontier-campaign.md 'Thinking rows' fixes it; codegen refuses a model whose template has no "
                      "switch or whose tokenizer cannot take the budget. Read by scripts/thinking_rows_read.py "
                      "against the shipped Qwen3-1.7B thinking bar. ") if spec.startswith("hf-think:") else ""
        return {
            "name": f"eval-{name}",
            "note": f"Decision 90's {'thinking row' if spec.startswith('hf-think:') else 'base search'}: {spec} on "
                    f"the standard bars alone (scripts/evalmodel.py --standard-only), HumanEval+ and MBPP+, codegen "
                    f"then codebars, the same steps as every other row. {think_note}"
                    f"Code-with-memory v1 is skipped: decision 86 found it too weak to adjudicate. "
                    f"{'A rented box: --no-guard, no sensor there.' if box else 'The laptop, under decision 77.'} "
                    f"Every step resumes. Read by scripts/base_search_read.py and evalmodel --leaderboard.",
            "steps": [*standard, *extra],
            "outputs": [p["standard_replies"], p["standard"], *extra_out],
            "publish": not box,
            "env": ENV,
        }
    return {
        "name": f"eval-{name}",
        "note": f"Decision 79's phase B: {spec} on every bar, the same way as every other row "
                f"(scripts/evalmodel.py). Standard bars: HumanEval+ and MBPP+, codegen then codebars. Code-with-memory: "
                f"the four authored batches, codemem_gen then codegen then codemem_score (the floor and the ceiling"
                f"{'' if spec == 'shipped' else ', and the memory arms'}). "
                f"{'A rented box: --no-guard, no sensor there.' if box else 'The laptop, under decision 77.'} "
                f"Every step resumes. Read by evalmodel --leaderboard.",
        "steps": [
            *standard,
            {"script": "codemem_gen.py", "args": [*codemem_prompts(spec), "--out", p["codemem_prompts"]]},
            {"script": "codegen.py", "args": [*flags, "--prompts-file", p["codemem_prompts"], "--out",
                                              p["codemem_replies"], *run]},
            {"script": "codemem_score.py", "args": ["--replies-jsonl", p["codemem_replies"], "--episodes", CODEMEM,
                                                    "--out", p["codemem"]]},
            *extra,
        ],
        "outputs": [p["standard_replies"], p["standard"], p["codemem_replies"], p["codemem"], *extra_out],
        "publish": not box,
        "env": ENV,
    }


def smoke_config(name: str, spec: str, n: int, *, nf4: bool = False, box: bool = False, batch: int = 4,
                 standard_only: bool = True) -> dict:
    """A smoke of a row's job: the same steps as `config_for` gives ``<name>-smoke`` (so its outputs sit under their
    own directory and never touch the row's), with codegen asked for the first ``n`` tasks of each set only. A smoke
    checks that a model loads, its template switches and its replies score; it is never a row and is not registered.
    With `--standard-only` the standard bars alone, as every thinking row's smoke is."""
    if n < 1:
        raise SystemExit("--smoke takes the number of tasks of each set to run, at least 1")
    cfg = config_for(f"{name}-smoke", spec, nf4=nf4, box=box, batch=batch, standard_only=standard_only)
    for step in cfg["steps"]:
        if step["script"] == "codegen.py":
            step["args"] = [*step["args"], "--limit", n]
    cfg["note"] = (f"SMOKE, never a row: the first {n} tasks of each set of the job eval-{name} would run, to check "
                   f"that the model loads, its template switches and its replies score. {cfg['note']}")
    return cfg


def looped_config(name: str, spec: str, *, box: bool = False, agentic: bool = False, exercism: bool = False) -> dict:
    """Our looped model's job: `a64_coderun --mode generate` answers the same prompts codegen asks every other row,
    at its k loops, then the same scorers. The checkpoint names its own base and training mode."""
    work, k = looped(spec)
    p = paths_for(name)
    std, mem = p["standard_replies"].removesuffix(".jsonl"), p["codemem_replies"].removesuffix(".jsonl")
    gen = ["--mode", "generate", "--work", work, "--read-loops", k, "--device", "cuda", *([] if box else ["--guard"])]
    extra, extra_out = phase_c_steps(name, spec, f"{std}-loops{k}.jsonl", nf4=False, box=box, batch=4,
                                     agentic=agentic, exercism=exercism)
    return {
        "name": f"eval-{name}",
        "note": f"Decision 79's phase B: our looped model ({work}, read at {k} loops) on every bar, the same prompts and "
                f"scorers as every other row (scripts/evalmodel.py). Read by evalmodel --leaderboard.",
        "steps": [
            {"script": "a64_coderun.py", "args": [*gen, "--sets", ",".join(SETS), "--replies", std]},
            {"script": "codebars.py", "args": ["--mode", "score", "--replies", f"{std}-loops{k}.jsonl", "--arm", name,
                                               "--json", p["standard"]]},
            {"script": "codemem_gen.py", "args": [*codemem_prompts(spec), "--out", p["codemem_prompts"]]},
            {"script": "a64_coderun.py", "args": [*gen, "--prompts-file", p["codemem_prompts"], "--replies", mem]},
            {"script": "codemem_score.py", "args": ["--replies-jsonl", f"{mem}-loops{k}.jsonl", "--episodes", CODEMEM,
                                                    "--out", p["codemem"]]},
            *extra,
        ],
        "outputs": [f"{std}-loops{k}.jsonl", p["standard"], f"{mem}-loops{k}.jsonl", p["codemem"], *extra_out],
        "publish": not box,
        "env": ENV,
    }


def register(name: str, spec: str, nf4: bool, registry: Path, *, agentic: bool = False,
             exercism: bool = False, standard_only: bool = False) -> dict:
    reg = json.loads(registry.read_text()) if registry.exists() else {"reference": None, "rows": {}}
    p = paths_for(name)
    reg["rows"][name] = {"spec": spec + (" (nf4)" if nf4 else ""), "standard": p["standard"],
                         **({} if standard_only else {"codemem": p["codemem"]}),
                         **({"agentic": p["agentic"]} if agentic else {}),
                         **({"exercism": p["x"], "xprime": p["xprime"]} if exercism else {})}
    if spec == "shipped" and not reg.get("reference"):
        reg["reference"] = name
    registry.write_text(json.dumps(reg, indent=1) + "\n")
    return reg


# =====================================================================================================================
# the leaderboard (no torch)
# =====================================================================================================================

def bars_of(row: dict, root: Path = ROOT) -> dict[str, dict]:
    """One row's bars as {bar: {value, lo, hi, n, per}} from its artefacts, a bar left out when its file is absent or
    its run stopped part-way (codebars and codemem_score count an unanswered task wrong, so a partial run would read
    low). The
    standard bars may be one codebars file or a list of them, one a set, as decision 73's baselines were scored."""
    out = {}
    std = row.get("standard") or []
    for rel in [std] if isinstance(std, str) else std:
        if not (root / rel).exists():
            continue
        for s, rec in json.loads((root / rel).read_text())["sets"].items():
            if rec.get("replied", rec.get("tasks")) == rec.get("tasks"):
                out[s] = {"value": rec["pass_at_1"], "lo": rec["lo"], "hi": rec["hi"], "n": rec["tasks"],
                          "per": {t["task_id"]: bool(t["correct"]) for t in rec["per_task"]}}
    mem = root / row["codemem"] if row.get("codemem") else None
    if mem and mem.exists():
        rep = json.loads(mem.read_text())
        for arm in (a for a in CG.ALL_ARMS if a in rep and rep[a].get("replied", rep[a]["n"]) == rep[a]["n"]):
            a = rep[arm]
            out[f"codemem_{arm}"] = {"value": round(a["e1"], 4), "lo": round(a["ci95"][0], 4),
                                     "hi": round(a["ci95"][1], 4), "n": a["n"],
                                     "per": {k: bool(v) for k, v in a["per_probe"].items()}}
    ag = root / row["agentic"] if row.get("agentic") else None
    if ag and ag.exists():                        # Level 1's arms on the claim's score (pooled, disjoint)
        for arm, v in json.loads(ag.read_text())["scores"]["disjoint"]["pooled"]["arms"].items():
            out[f"L1_{arm}"] = {"value": v["pass"], "lo": v["lo"], "hi": v["hi"], "n": v["n"]}
    for key, bar in (("exercism", "X"), ("xprime", "Xprime")):
        f = root / row[key] if row.get(key) else None
        if f and f.exists():
            rep = json.loads(f.read_text())
            for k in ("pass_at_1", "pass_at_2"):
                out[f"{bar}_{k}"] = {**{x: rep[k][x] for x in ("value", "lo", "hi")}, "n": rep["n"],
                                     **({"per": rep["per"][k]} if "per" in rep else {})}
    return out


def paired(a: dict[str, bool], b: dict[str, bool]) -> dict:
    both = sorted(set(a) & set(b))
    won = sum(1 for t in both if a[t] and not b[t])
    lost = sum(1 for t in both if b[t] and not a[t])
    return {"n": len(both), "won": won, "lost": lost, "mcnemar_p": BG.mcnemar_exact(won, lost)}


def leaderboard(reg: dict, root: Path = ROOT) -> dict:
    rows = {name: bars_of(row, root) for name, row in reg["rows"].items()}
    ref = rows.get(reg.get("reference") or "", {})
    out = {"what": "Every registered model on every bar, the same way (decision 79, phase B)",
           "reference": reg.get("reference"), "rows": {}}
    for name, bars in rows.items():
        # a row's flag travels with it (Qwen2.5-Coder-3B's licence, decision 80: the internal board only until read)
        row = reg["rows"][name]
        out["rows"][name] = {"spec": row.get("spec"), "flag": row.get("flag"), "bars": {
            bar: {**{k: v for k, v in got.items() if k != "per"},
                  **({"vs_reference": paired(got["per"], ref[bar]["per"])}
                     if bar in ref and name != out["reference"] and "per" in got and "per" in ref[bar] else {})}
            for bar, got in bars.items()}}
        ag = root / row["agentic"] if row.get("agentic") else None
        if ag and ag.exists():                    # Level 1's own claim beside its bars (MT over RS and PL, decision 80)
            out["rows"][name]["agentic_claim"] = json.loads(ag.read_text())["claim"]
        mem = root / row["codemem"] if row.get("codemem") else None
        if mem and mem.exists():                  # the memory arms' claims beside the bars (codemem_score)
            got = json.loads(mem.read_text()).get("claims")
            if got is not None:
                out["rows"][name]["codemem_claim"] = got
    return out


def markdown(board: dict) -> str:
    bars = sorted({b for r in board["rows"].values() for b in r["bars"]})
    lines = [f"| model | {' | '.join(bars)} |", "|---|" + "---|" * len(bars)]
    for name, r in board["rows"].items():
        cells = []
        for b in bars:
            got = r["bars"].get(b)
            cells.append("" if got is None else f"{got['value']:.3f} [{got['lo']:.2f}, {got['hi']:.2f}] n={got['n']}")
        flag = f" (flag: {r['flag']})" if r.get("flag") else ""
        lines.append(f"| {name}{' (reference)' if name == board['reference'] else ''}{flag} | {' | '.join(cells)} |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--write-config", action="store_true")
    ap.add_argument("--leaderboard", action="store_true")
    ap.add_argument("--model", default="", help="shipped, shipped-nothink, hf:<id>, or hf-think:<id> (decision 90's "
                                                 "thinking row; --standard-only)")
    ap.add_argument("--smoke", type=int, default=0,
                    help="write a SMOKE of the config instead: the first N tasks of each set (codegen --limit N), "
                         "named eval-<name>-smoke, its outputs under its own directory, no registry row")
    ap.add_argument("--name", default="", help="the row's name: lower case, digits, dashes, underscores (no dots)")
    ap.add_argument("--nf4", action="store_true")
    ap.add_argument("--box", action="store_true", help="a rented GPU box: --no-guard, nothing published")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--agentic", action="store_true", help="also Phase C's Level 1 (codeagent; hours)")
    ap.add_argument("--exercism", action="store_true", help="also Phase C's Exercism cells, X and X′ (hours)")
    ap.add_argument("--standard-only", action="store_true",
                    help="the standard bars alone (HE+, MBPP+): decision 90's base search, without code-with-memory v1")
    ap.add_argument("--registry", default=REGISTRY)
    ap.add_argument("--json", default=OUT)
    args = ap.parse_args(argv)
    if args.write_config and args.smoke:
        cfg = smoke_config(args.name, args.model, args.smoke, nf4=args.nf4, box=args.box, batch=args.batch,
                           standard_only=args.standard_only)
        path = ROOT / "configs" / f"{cfg['name']}.json"
        path.write_text(json.dumps(cfg, indent=1) + "\n")
        say(f"wrote {path.relative_to(ROOT)} (a smoke: the first {args.smoke} tasks of each set; no registry row)")
    elif args.write_config:
        cfg = config_for(args.name, args.model, nf4=args.nf4, box=args.box, batch=args.batch, agentic=args.agentic,
                         exercism=args.exercism, standard_only=args.standard_only)
        path = ROOT / "configs" / f"{cfg['name']}.json"
        path.write_text(json.dumps(cfg, indent=1) + "\n")
        register(args.name, args.model, args.nf4, ROOT / args.registry, agentic=args.agentic, exercism=args.exercism,
                 standard_only=args.standard_only)
        say(f"wrote {path.relative_to(ROOT)} and registered {args.name}")
    if args.leaderboard:
        board = leaderboard(json.loads((ROOT / args.registry).read_text()))
        (ROOT / args.json).write_text(json.dumps(board, indent=1) + "\n")
        (ROOT / args.json).with_suffix(".md").write_text(markdown(board))
        say(f"{len(board['rows'])} rows; wrote {args.json} and its markdown table")
    if not (args.write_config or args.leaderboard):
        raise SystemExit("--write-config (with --model and --name) or --leaderboard")
    return 0


if __name__ == "__main__":
    sys.exit(main())
