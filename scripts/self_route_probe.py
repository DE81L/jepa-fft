#!/usr/bin/env python3
"""Row A33 routing v4, stage S0: can Qwen3-1.7B's own state tell a question about what the assistant
said from one about what the user told it (`docs/plan/endgame.md`, "A33 routing v4, pre-registered
2026-10-01")?

v3's head on the 384-d encoder key reached 19 of 40 self lines on dev at its constrained cut: the key
barely carries who did the past action. v4 fits the same head (`WorthScorer`, l2 0.01) on the reader's
own language model's state, every adapter off, over A35 K0's grid (`scripts/a35_probe.py`'s features):

  layers {7, 14, 21, 28} x pooling {last, mean} x input {plain, prompted}

with ``PROMPT`` here asking the routing question. Training rows are exactly v3's
(`docs/log/a33v3-self-route-rows.jsonl`, 4,490 rows, 465 self). Dev is v3's: the spent v2 file
(`configs/a33-self-questions-independent.txt`, 40 self / 40 user / 20 other) and the A1-A3 dev
questions. Each configuration's cut is the lowest at which no A1-A3 dev question fires and at most one
user or other line does (`constrained_cut`); its dev self recall there is the number. The zero-shot
floor is the prompted Yes-against-No logit under the same rule; M1 refits the pick on shuffled labels.

S0 PROCEEDS to the one held-out check only if a configuration reaches >= 0.95 dev self recall under the
constraints. One JSON artefact. About 10-15 min on the RTX 3060.

``--mode check`` fitted S0's pick, saved the head and scored the held-out file once (2026-10-02). The head
was not committed, so ``--mode fit`` is how the shipped head is shown to be the checked one: the same fit
(`fit_head`, the one both modes run), its sha256 printed and compared with the check's recorded
``head.sha256``; the head reaches ``--head`` only when they are equal, and a difference exits
``EXIT_SHA_MISMATCH``. It never reads the held-out file. About 3 min on the RTX 3060 (the whole
check, which computes every feature twice, took 260 s).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import a35_probe as A  # noqa: E402  (the probe's features, pooling and one-token answers: one implementation)

from jepa.mind import lm_state  # noqa: E402
from jepa.mind.lm_state import parse_config  # noqa: E402,F401  (the names a head's config carries: one implementation)
from jepa.mind.worth import WorthScorer, auroc  # noqa: E402

PROMPT =("A person sent this message to their personal assistant:\n\n{text}\n\n"
          "Is the message asking about something the assistant itself said, suggested or wrote earlier, "
          "rather than about the person's own life or general knowledge? Answer Yes or No.")
PROCEED = 0.95
MAX_OTHER_FIRES = 1
L2 = 1e-2
M1_MAX = 0.5
# ``--mode fit``: the refitted head is not the checked one.
EXIT_SHA_MISMATCH = 4
START = time.time()


def say(message: str) -> None:
    print(f"[{time.time() - START:7.1f}s] {message}", flush=True)


# --------------------------------------------------------------------------------------
# pure parts
# --------------------------------------------------------------------------------------

def read_sections(path) -> dict[str, list[str]]:
    """A ``## <section>`` phrasing file as ``{section: [lines]}``, ``#`` lines skipped."""
    out: dict[str, list[str]] = {}
    section = None
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            section = line[3:].strip()
            out.setdefault(section, [])
        elif section and line.strip() and not line.lstrip().startswith("#"):
            out[section].append(line.strip())
    return out


def constrained_cut(self_scores, other_scores, a13_scores, *, max_other: int = MAX_OTHER_FIRES) -> dict:
    """The lowest cut at which no A1-A3 dev question fires (a score at or above the cut fires) and at
    most ``max_other`` user or other lines do, and the self recall there. The cut sits just above the
    highest A1-A3 score and just above the (max_other+1)-th highest user/other score, whichever is higher."""
    s, o, q = (np.asarray(x, float) for x in (self_scores, other_scores, a13_scores))
    floor_a13 = np.nextafter(q.max(), np.inf) if q.size else -np.inf
    top = np.sort(o)[::-1]
    floor_other = np.nextafter(top[max_other], np.inf) if top.size > max_other else -np.inf
    cut = float(max(floor_a13, floor_other))
    return {"cut": cut, "self_recall": float((s >= cut).mean()) if s.size else None,
            "self_fired": int((s >= cut).sum()), "n_self": int(s.size),
            "other_fired": int((o >= cut).sum()), "a13_fired": int((q >= cut).sum()),
            "bound_by": "a13" if floor_a13 >= floor_other else "user_other"}


def score_config(train_x, train_y, dev: dict, *, seed: int) -> dict:
    """Fit on the training rows; read each dev part's scores; the constrained cut."""
    head = WorthScorer().fit(train_x, train_y, l2=L2, seed=seed)
    sc = {k: head.predict(v) for k, v in dev.items()}
    out = constrained_cut(sc["self"], sc["other"], sc["a13"])
    y = np.r_[np.ones(len(sc["self"])), np.zeros(len(sc["other"]))]
    out["auroc_self_vs_user_other"] = auroc(np.r_[sc["self"], sc["other"]], y)
    return out


def pick(configs: dict) -> dict:
    """The configuration with the highest constrained dev self recall, and whether S0 proceeds."""
    name = max(configs, key=lambda k: (configs[k]["self_recall"] or 0.0, -configs[k]["other_fired"], k))
    return {"pick": name, "self_recall": configs[name]["self_recall"], "proceed": bool(
        (configs[name]["self_recall"] or 0.0) >= PROCEED), "rule": f"proceed only at >= {PROCEED} dev self recall "
            f"with 0 A1-A3 dev firings and at most {MAX_OTHER_FIRES} user/other firing"}


# --------------------------------------------------------------------------------------
# the run
# --------------------------------------------------------------------------------------

def filtered_rows(rows: list[dict], leak_reports: list[dict]) -> tuple[list[dict], list[str]]:
    """v3's training rows less every row a leak report names as a held-out line's near copy (by id
    only: this script never reads the held-out text). Re-checked afterwards against the held-out file
    by `scripts/check_heldout_overlap.py`, since a report names only each line's nearest row."""
    drop = {f["nearest_id"] for rep in leak_reports for f in (rep.get("leak") or rep).get("flagged", [])}
    drop |= {r for rep in leak_reports for e in (rep.get("leak") or rep).get("exact", []) for r in e.get("rows", [])}
    return [r for r in rows if r["id"] not in drop], sorted(drop)


def held_out_bars(fired: dict[str, np.ndarray]) -> dict:
    """The pre-registered held-out bars on per-section firings: self >= 0.95, user and other together
    at most 0.02 (one line of 90)."""
    s, u, o = (np.asarray(fired[k], bool) for k in ("self", "user", "other"))
    other = np.r_[u, o]
    out = {"self": {"k": int(s.sum()), "n": int(s.size), "rate": float(s.mean()) if s.size else None},
           "user": {"k": int(u.sum()), "n": int(u.size)}, "other": {"k": int(o.sum()), "n": int(o.size)},
           "user_other_rate": float(other.mean()) if other.size else None}
    out["self_ok"] = out["self"]["rate"] is not None and out["self"]["rate"] >= PROCEED
    out["user_other_ok"] = out["user_other_rate"] is not None and out["user_other_rate"] <= 0.02
    out["passes"] = bool(out["self_ok"] and out["user_other_ok"])
    return out


def a13_questions(path) -> list[str]:
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            ep = json.loads(line)
            out += [str(q["question"]) for q in ep.get("questions", [])]
    return out


def run(args) -> dict:
    from jepa.encoder import pick_device
    from jepa.mind.reader import load_reader

    rows = [json.loads(line) for line in Path(args.rows).read_text(encoding="utf-8").splitlines() if line.strip()]
    texts, y = [r["text"] for r in rows], np.array([int(r["label"]) for r in rows])
    spent = read_sections(args.dev_file)
    dev_text = {"self": spent["self"], "other": spent["user"] + spent["other"], "a13": a13_questions(args.a13_dev)}
    say(f"{len(rows)} training rows ({int(y.sum())} self); dev {len(dev_text['self'])} self, "
        f"{len(dev_text['other'])} user/other, {len(dev_text['a13'])} A1-A3 dev questions")
    model = load_reader(args.checkpoint, pick_device(args.device)).model
    yes, no = A.single_token(model.tok, A.YES), A.single_token(model.tok, A.NO)
    report: dict = {"row": "A33 routing v4", "stage": "S0", "config": vars(args), "prompt": PROMPT, "l2": L2,
                    "proceed_at": PROCEED, "max_other_fires": MAX_OTHER_FIRES}
    configs: dict = {}
    kept: dict = {}
    for inp in A.INPUTS:
        kw = dict(prompted=inp == "prompted", layers=args.layers, batch=args.batch, max_len=args.max_len,
                  yes=yes, no=no, prompt=PROMPT)
        f_tr, _ = A.features(model, texts, **kw)
        f_dev, margins = {}, {}
        for part, lines in dev_text.items():
            f_dev[part], margins[part] = A.features(model, lines, **kw)
        if inp == "prompted":
            zero = constrained_cut(margins["self"], margins["other"], margins["a13"])
            report["zero_shot"] = zero
            say(f"zero-shot: self recall {zero['self_recall']:.3f} at its constrained cut")
        for layer in args.layers:
            for how in A.POOLS:
                name = A.config_name(inp, layer, how)
                dev = {part: f_dev[part][(layer, how)] for part in dev_text}
                configs[name] = score_config(f_tr[(layer, how)], y, dev, seed=args.seed)
                kept[name] = (f_tr[(layer, how)], dev)
                say(f"{name}: self recall {configs[name]['self_recall']:.3f} (cut bound by "
                    f"{configs[name]['bound_by']}), AUROC {configs[name]['auroc_self_vs_user_other']:.3f}")
    report["configs"] = configs
    verdict = pick(configs)
    x_tr, dev = kept[verdict["pick"]]
    shuffled = np.random.default_rng(args.seed).permutation(y)
    m1 = score_config(x_tr, shuffled, dev, seed=args.seed)
    verdict["m1_self_recall"] = m1["self_recall"]
    verdict["m1_ok"] = bool((m1["self_recall"] or 0.0) < M1_MAX)
    report["verdict"] = verdict
    return report


def load_model(checkpoint: str, device: str):
    """The reader's model (its language model, tokenizer and ``adapters_off``) and the one-token Yes and No."""
    from jepa.encoder import pick_device
    from jepa.mind.reader import load_reader

    model = load_reader(checkpoint, pick_device(device)).model
    return model, A.single_token(model.tok, A.YES), A.single_token(model.tok, A.NO)


def fit_head(args) -> dict:
    """S0's pick fitted on v4's rows (``--rows``), its cut chosen on dev by S0's rule, and the meta the head
    is saved with: the one fit `fit_and_check` and ``--mode fit`` both run, so the head the check scored and
    the head that ships are the same computation. The pick is read from S0's artefact, so nothing about it is
    chosen here, and the held-out file is not read. The texts go through the features in the order and the
    batches the check read them in (``--batch``), since a batch's padding moves a state at the forward's
    precision (`lm_state.features`)."""
    import hashlib

    s0 = json.loads(Path(args.s0).read_text(encoding="utf-8"))
    pick = s0["verdict"]["pick"]
    if not s0["verdict"]["proceed"]:
        raise SystemExit(f"S0 did not proceed ({args.s0}); there is no check to run")
    inp, layer, how = parse_config(pick)
    rows = [json.loads(line) for line in Path(args.rows).read_text(encoding="utf-8").splitlines() if line.strip()]
    texts, y = [r["text"] for r in rows], np.array([int(r["label"]) for r in rows])
    spent = read_sections(args.dev_file)
    dev_text = {"self": spent["self"], "other": spent["user"] + spent["other"], "a13": a13_questions(args.a13_dev)}
    model, yes, no = load_model(args.checkpoint, args.device)
    kw = dict(prompted=inp == "prompted", layers=(layer,), batch=args.batch, max_len=args.max_len, yes=yes, no=no,
              prompt=PROMPT)

    def feats(lines):
        return A.features(model, lines, **kw)[0][(layer, how)]

    head = WorthScorer().fit(feats(texts), y, l2=L2, seed=args.seed)
    dev_scores = {part: head.predict(feats(lines)) for part, lines in dev_text.items()}
    cut = constrained_cut(dev_scores["self"], dev_scores["other"], dev_scores["a13"])
    head.meta = {"row": "A33 routing v4", "config": pick, "cut": cut["cut"], "prompt": PROMPT, "l2": L2,
                 "rows_sha256": hashlib.sha256(Path(args.rows).read_bytes()).hexdigest(),
                 "checkpoint": args.checkpoint, "s0": args.s0}
    return {"head": head, "pick": pick, "cut": cut, "feats": feats, "texts": texts, "y": y, "dev_text": dev_text}


def fit_and_check(args) -> dict:
    """S0's pick fitted on v4's rows and saved with its dev cut (``--head``, `fit_head`), then the one
    held-out check on ``--test`` at the fingerprint of the head file and the code that computed it (refused
    at another fingerprint once the check has run)."""
    import hashlib

    from jepa.mind.system import about_self, about_self_v2

    out_path = Path(args.json)
    old = json.loads(out_path.read_text(encoding="utf-8")) if out_path.is_file() else {}
    held = read_sections(args.test)
    fit = fit_head(args)
    head, pick, cut, feats = fit["head"], fit["pick"], fit["cut"], fit["feats"]
    texts, y, dev_text = fit["texts"], fit["y"], fit["dev_text"]
    Path(args.head).parent.mkdir(parents=True, exist_ok=True)
    head.save(args.head)
    # The features moved into the package (`lm_state`) after the check ran, so its file is read as well.
    fingerprint = hashlib.sha256(Path(args.head).read_bytes() + Path(__file__).read_bytes()
                                 + Path(A.__file__).read_bytes() + Path(lm_state.__file__).read_bytes()).hexdigest()
    report = {"row": "A33 routing v4", "stage": "fit and the one held-out check", "pick": pick, "dev": cut,
              "fingerprint": fingerprint, "head": {"path": args.head, "sha256": hashlib.sha256(
                  Path(args.head).read_bytes()).hexdigest()}, "test_file": args.test, "config": vars(args)}
    if (old.get("test") or {}).get("ran") and old.get("fingerprint") != fingerprint:
        report["test"] = {"ran": False, "why": "the held-out file was scored at another fingerprint"}
        out_path.write_text(json.dumps(report, indent=1, default=str) + "\n", encoding="utf-8")
        raise SystemExit(report["test"]["why"])
    fired = {sec: head.predict(feats(lines)) >= cut["cut"] for sec, lines in held.items()}
    report["test"] = {"ran": True, **held_out_bars(fired)}
    report["floors"] = {name: held_out_bars({sec: np.array([rule(t) for t in lines]) for sec, lines in held.items()})
                        for name, rule in (("v1", about_self), ("v2", about_self_v2))}
    shuffled = np.random.default_rng(args.seed).permutation(y)
    m1 = WorthScorer().fit(feats(texts), shuffled, l2=L2, seed=args.seed)
    m1_dev = {part: m1.predict(feats(lines)) for part, lines in dev_text.items()}
    report["m1"] = constrained_cut(m1_dev["self"], m1_dev["other"], m1_dev["a13"])
    report["m1_ok"] = bool((report["m1"]["self_recall"] or 0.0) < M1_MAX)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=1, default=str) + "\n", encoding="utf-8")
    return report


def fit_only(args) -> dict:
    """``--mode fit``: the checked head refitted (`fit_head`), saved beside ``--head`` as ``*.refit.npz``, its
    sha256 compared with the one the check recorded (``--check-json``'s ``head.sha256``), and moved to
    ``--head`` only when the two are equal, so a head that is not the checked one never sits where the system
    reads it. The file is deterministic in the fit (`WorthScorer.save` writes no clock), so equal bytes mean
    the same features, the same rows, the same cut and the same meta."""
    import hashlib
    import os

    want = json.loads(Path(args.check_json).read_text(encoding="utf-8"))["head"]["sha256"]
    fit = fit_head(args)
    head_path = Path(args.head)
    refit = head_path.with_name(f"{head_path.stem}.refit{head_path.suffix}")
    refit.parent.mkdir(parents=True, exist_ok=True)
    fit["head"].save(refit)
    got = hashlib.sha256(refit.read_bytes()).hexdigest()
    matches = got == want
    if matches:
        os.replace(refit, head_path)
    report = {"row": "A33 routing v4", "stage": "fit: the checked head, refitted and compared",
              "pick": fit["pick"], "dev": fit["cut"],
              "head": {"path": str(head_path if matches else refit), "sha256": got},
              "want": {"from": args.check_json, "sha256": want}, "matches": matches, "config": vars(args)}
    out_path = Path(args.json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=1, default=str) + "\n", encoding="utf-8")
    return report


# Where each mode writes its artefact unless ``--json`` says otherwise.
JSON_BY_MODE = {"s0": "docs/log/a33v4-s0.json", "check": "docs/log/a33v4-check.json", "fit": "docs/log/a33v4-fit.json"}


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=("rows", "s0", "check", "fit"), default="s0",
                    help="rows (CPU): write v4's training rows, v3's less the near copies the leak reports name; "
                         "s0 (GPU): the probe; check (GPU): S0's pick fitted, saved, and scored once held out; "
                         "fit (GPU): the check's fit again, kept only if its sha256 is the check's head's")
    ap.add_argument("--s0", default="docs/log/a33v4-s0.json", help="check, fit: S0's artefact, which names the pick")
    ap.add_argument("--test", default="configs/a33v3-self-questions-test.txt", help="check: the held-out phrasings")
    ap.add_argument("--head", default="checkpoints/mind-self-route-v4.npz", help="check, fit: where the head is saved")
    ap.add_argument("--check-json", default="docs/log/a33v4-check.json",
                    help="fit: the check's artefact, whose head.sha256 the refitted head must equal")
    ap.add_argument("--leak", default="", help="rows: leak reports (eval_self_route --mode leak), comma-separated")
    ap.add_argument("--out-rows", default="docs/log/a33v4-rows.jsonl", help="rows: where v4's rows go")
    ap.add_argument("--checkpoint", default="checkpoints/mind-reader-qwen3-call.pt")
    ap.add_argument("--rows", default="docs/log/a33v4-rows.jsonl")
    ap.add_argument("--dev-file", default="configs/a33-self-questions-independent.txt")
    ap.add_argument("--a13-dev", default="data/mind/episodes_dev.jsonl")
    ap.add_argument("--layers", type=lambda s: tuple(int(x) for x in s.split(",")), default=A.LAYERS)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=160)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", default=None, help=f"the artefact; by mode {JSON_BY_MODE}")
    args = ap.parse_args(argv)
    args.json = args.json or JSON_BY_MODE.get(args.mode)
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.mode == "fit":
        report = fit_only(args)
        verdict = ("the checked head" if report["matches"] else
                   f"NOT the checked head ({report['want']['sha256']}); left at {report['head']['path']}")
        say(f"head sha256 {report['head']['sha256']}: {verdict}; dev cut {report['dev']['cut']:.6f}; wrote {args.json}")
        return 0 if report["matches"] else EXIT_SHA_MISMATCH
    if args.mode == "rows":
        source = "docs/log/a33v3-self-route-rows.jsonl"
        rows = [json.loads(line) for line in Path(source).read_text(encoding="utf-8").splitlines() if line.strip()]
        reports = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.leak.split(",") if p]
        kept, dropped = filtered_rows(rows, reports)
        Path(args.out_rows).write_text("".join(json.dumps(r) + "\n" for r in kept), encoding="utf-8")
        say(f"{len(kept)} of {len(rows)} rows kept ({sum(r['label'] for r in kept)} self); dropped {dropped}; "
            f"wrote {args.out_rows}")
        return 0
    if args.mode == "check":
        report = fit_and_check(args)
        t = report["test"]
        say(f"held out: self {t['self']['k']}/{t['self']['n']}, user {t['user']['k']}/{t['user']['n']}, other "
            f"{t['other']['k']}/{t['other']['n']}; passes {t['passes']}; v2's rule self "
            f"{report['floors']['v2']['self']['k']}; M1 {report['m1']['self_recall']:.3f}; wrote {args.json}")
        return 0
    report = run(args)
    report["seconds"] = time.time() - START
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(report, indent=1, default=str) + "\n", encoding="utf-8")
    v = report["verdict"]
    say(f"pick {v['pick']}: dev self recall {v['self_recall']:.3f}; {'PROCEED' if v['proceed'] else 'STOP'}; "
        f"M1 {v['m1_self_recall']:.3f}; wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
