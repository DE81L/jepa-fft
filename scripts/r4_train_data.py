#!/usr/bin/env python3
"""Row A14 R4's data: a fresh train draw with cue-free changes, the tau holdout, and their asserts.

    nice -n 10 python3 scripts/r4_train_data.py --dev data/mind/episodes_dev.jsonl \\
        --test data/mind/episodes_test.jsonl --episodes-train data/mind/episodes_train.jsonl \\
        --out runs/r4-data/episodes_train_r4.jsonl --holdout-out runs/r4-data/episodes_tau_holdout.jsonl \\
        --json docs/log/r4-train-data.json [--count --keys-cache runs/r4-data/keys.npz]

Pre-registered in `docs/plan/endgame.md` row A14 ("R4, pre-registered 2026-09-29"), **Data**. In
order, each a stop (exit 4 data, 5 leak) before anything is written:

1. **The world is the pinned one, and the default path did not move.** The told world of
   `runs/attr-data` (`WORLD`, as `scripts/train_correct.py`) at ``plain_change_frac`` 0 rebuilds
   the pinned dev (``56f93c2f``) and test (``b73b055d``) episode files byte for byte, the label
   runs' ``episodes_train.jsonl`` (``fb02ffd2``, 1,000 at seed 0) and T5's draw (``59ad2c2d``, 900
   at seed 0). Where ``--dev``/``--test``/``--episodes-train`` are given, the files must also hash
   to their pins.
2. **The draw.** ``build_episodes(world(plain_change_frac=0.5), "train", 2000, seed=2)``; ids are
   ``ep-train-s2-<index>`` so no id collides with the seed-0 files. **The tau holdout**:
   ``build_episodes(world, "train", 150, seed=3)`` from the default world (cued wording, the
   deployed shape the call is fitted for), ids ``ep-train-s3-<index>``.
3. **Disjoint.** No episode's content (lines and questions, id and seed aside) is shared between
   the draw, the holdout, ``episodes_train.jsonl`` and T5's draw. `told_leak_report` with
   ``assert_disjoint=True`` over the draw, the holdout, dev and test.
4. **Train wording only.** Every template and wrapper id the draw and the holdout record is in the
   world's train partition.
5. **Plain changes are plain.** Every ``meta.plain_updates`` line is an update line with no
   `data.change_cues`; the plain share of update lines is reported, and so is the share of the
   *other* update lines that do carry a cue (the cue list's own mutant check: it must be high).
6. With ``--count`` (torch, for keys): the order-necessary rows the live replay would give
   (`r1_replay.live_rows` over a keys-only rebuild, `r4_live_k0.keys_mind`), bar >= 1,500, exit 4
   below it (the draw is to be enlarged).

``--expect-sha`` / ``--expect-holdout-sha`` pin the outputs once known (row: "sha pinned").
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from jepa.mind import data as D  # noqa: E402

EXIT_DATA = 4
EXIT_LEAK = 5
WORLD = {"seed": 0, "leaky": False, "invented_frac": 0.15, "conversational_frac": 0.35}
PINS = {"dev": ("dev", 300, 0, "56f93c2fe81f8d8cd5bb90e8620c0898ce3fab66e010036c8ec1360a709b2376"),
        "test": ("test", 300, 0, "b73b055d345371b90487829c3db8fbf29a82227c20a7da28d0ed209700565857"),
        "episodes_train": ("train", 1000, 0, "fb02ffd2977ea62ee6092ed689fa070daea2a7a81732287e121b8bf901fa4ab2"),
        "t5_train": ("train", 900, 0, "59ad2c2db8a998982882b9ce0fd063e9fbbac8f0552e37b6b52f05016ccb5958")}
MIN_ORDER_NECESSARY = 1500


def jsonl_bytes(rows) -> bytes:
    """What `data.write_jsonl` writes, as bytes (hashed without a file)."""
    return "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows).encode("utf-8")


def sha(rows) -> str:
    return hashlib.sha256(jsonl_bytes(rows)).hexdigest()


def content(ep: dict) -> str:
    """An episode without its id and seed: two episodes with the same content are one conversation."""
    return json.dumps({"lines": ep["lines"], "questions": ep["questions"]}, sort_keys=True)


def retag(episodes: list[dict], seed: int) -> list[dict]:
    """Ids ``ep-<split>-s<seed>-<index>``: the seed-0 files already use ``ep-train-<index>``."""
    out = []
    for ep in episodes:
        split, index = re.fullmatch(r"ep-(\w+)-(\d+)", ep["id"]).groups()
        out.append({**ep, "id": f"ep-{split}-s{seed}-{index}"})
    return out


def train_partition_violations(world: D.ToldWorld, episodes: list[dict]) -> list[str]:
    """Template and wrapper ids some episode recorded that are not in the world's train partition."""
    bad = set()
    tags = {v: k for k, v in D._TEMPLATE_TAGS.items()}
    for ep in episodes:
        for tid in ep["meta"].get("templates", []):
            ok = False
            m = re.fullmatch(r"(corrections|statement_leadins|question_leadins)(\d+)", tid)
            if m:
                ok = int(m.group(2)) in world.wrappers[m.group(1)]["train"]
            elif tid.startswith("family."):
                _, name, rest = tid.split(".", 2)
                # A kind may end in a digit ("questions0"): the longest kind the id starts with.
                kinds = sorted((k for k in world.family_templates.get(name, {})
                                if rest.startswith(k) and rest[len(k):].isdigit()), key=len, reverse=True)
                ok = bool(kinds) and int(rest[len(kinds[0]):]) in world.family_templates[name][kinds[0]]["train"]
            else:
                m = re.fullmatch(r"([a-z_]+)\.([a-z]+)(\d+)", tid)
                ok = bool(m) and m.group(2) in tags and \
                    int(m.group(3)) in world.templates[m.group(1)][tags[m.group(2)]]["train"]
            if not ok:
                bad.add(tid)
    return sorted(bad)


def plain_report(episodes: list[dict]) -> dict:
    """Plain lines are update lines without a cue (asserted by the caller); shares of both kinds."""
    n_up = n_plain = other_cued = 0
    wrong = []
    for ep in episodes:
        plain = set(ep["meta"].get("plain_updates", []))
        for ln in ep["lines"]:
            if ln["type"] != "update":
                if ln["fact_id"] in plain:
                    wrong.append((ep["id"], ln["fact_id"], "not an update line"))
                continue
            n_up += 1
            if ln["fact_id"] in plain:
                n_plain += 1
                if D.change_cues(ln["text"]):
                    wrong.append((ep["id"], ln["fact_id"], ln["text"]))
            else:
                other_cued += bool(D.change_cues(ln["text"]))
    return {"update_lines": n_up, "plain": n_plain, "plain_share": round(n_plain / max(1, n_up), 4),
            "other_update_lines": n_up - n_plain,
            "other_with_cue_share": round(other_cued / max(1, n_up - n_plain), 4), "violations": wrong[:20],
            "n_violations": len(wrong)}


def count_order_necessary(episodes_path: str, *, worth_path: str, keys_cache: str | None, k: int,
                          sleep_every: int | None, weights: dict | None, device: str = "cpu") -> dict:
    """`r1_replay.live_rows` over a keys-only rebuild of every episode: the rows the live replay
    would train on, and how many of them only order can decide."""
    import r1_replay as RP  # noqa: PLC0415
    import r4_live_k0 as K0  # noqa: PLC0415
    from eval_mind import read_episodes  # noqa: PLC0415
    from jepa.mind.worth import WorthScorer  # noqa: PLC0415

    units = read_episodes(episodes_path)
    worth = WorthScorer.load(worth_path)
    keys, info = K0.load_keys(K0.texts_of(units), keys_cache, device=device)
    mind = K0.keys_mind(keys, worth, k=k, sleep_every=sleep_every)
    tally, by_kind = Counter(), Counter()
    weighted = Counter()
    for n, u in enumerate(units, 1):
        line_entries, text_of = RP.rebuild_live(mind, u)
        looks = RP.first_looks(mind, [q["question"] for q in u.questions], k=k)
        got, t = RP.live_rows(u, looks, line_entries, text_of, weights=weights)
        tally.update(t)
        for r, _ in got:
            by_kind[r["kind"]] += 1
            weighted[r["kind"]] += r["weight"]
            weighted[f"class_{r['live_class']}"] += r["weight"]
        if n % 200 == 0:
            print(f"  counted {n}/{len(units)}: order-necessary {tally['order_necessary']}", flush=True)
    return {"keys": info, "k": k, "sleep_every": sleep_every, "tally": dict(tally), "rows_by_kind": dict(by_kind),
            "weighted_by_kind": dict(weighted), "order_necessary": tally["order_necessary"],
            "order_necessary_plain_line": tally["order_necessary_plain_line"], "bar": MIN_ORDER_NECESSARY,
            "passes": tally["order_necessary"] >= MIN_ORDER_NECESSARY}


def run(args) -> tuple[dict, int]:
    t0 = time.time()
    report: dict = {"script": "scripts/r4_train_data.py", "args": vars(args), "world": WORLD,
                    "pre_registered": "docs/plan/endgame.md row A14, 'R4, pre-registered 2026-09-29' (Data)"}

    def stop(code: int, why: str) -> tuple[dict, int]:
        report.update({"verdict": "STOP", "why": why, "seconds": round(time.time() - t0, 1)})
        print(why, file=sys.stderr)
        return report, code

    # 1. the world, and the default path byte for byte
    world = D.ToldWorld(**WORLD)
    built, pins = {}, {}
    for name, (split, n, seed, pin) in PINS.items():
        built[name], _ = D.build_episodes(world, split, n, seed=seed)
        got = sha(built[name])
        pins[name] = {"rebuilt_sha256": got, "pin": pin, "equal": got == pin}
        given = {"dev": args.dev, "test": args.test, "episodes_train": args.episodes_train}.get(name)
        if given:
            pins[name]["file"] = given
            pins[name]["file_sha256"] = D.sha256_file(given)
            pins[name]["file_equal"] = pins[name]["file_sha256"] == pin
        if got != pin or (given and not pins[name]["file_equal"]):
            report["pins"] = pins
            return stop(EXIT_DATA, f"{name}: the rebuild or the file is not the pinned {pin[:8]}; not the world of "
                                   "runs/attr-data, or the default generator moved")
        print(f"{name}: rebuilt {n} {split} episodes at seed {seed} = pinned {pin[:8]}", flush=True)
    report["pins"] = pins

    # 2. the draw and the holdout
    plain_world = D.ToldWorld(**WORLD, plain_change_frac=args.plain_frac,
                              line_labels=bool(getattr(args, "line_labels", False)))
    draw, draw_rep = D.build_episodes(plain_world, "train", args.n, seed=args.seed)
    draw = retag(draw, args.seed)
    hold, hold_rep = D.build_episodes(world, "train", args.holdout_n, seed=args.holdout_seed)
    hold = retag(hold, args.holdout_seed)
    report["draw"] = {"n": len(draw), "seed": args.seed, "plain_change_frac": args.plain_frac, "build": draw_rep,
                      "line_labels": plain_world.line_labels}
    report["holdout"] = {"n": len(hold), "seed": args.holdout_seed, "build": hold_rep}

    # 3. disjoint
    sets = {"draw": draw, "holdout": hold, "episodes_train": built["episodes_train"], "t5_train": built["t5_train"]}
    contents = {k: {content(e) for e in v} for k, v in sets.items()}
    shared = {f"{a}&{b}": len(contents[a] & contents[b]) for a in ("draw", "holdout")
              for b in sets if b != a and not (a == "holdout" and b == "draw")}
    ids = {f"{a}&{b}": len({e["id"] for e in sets[a]} & {e["id"] for e in sets[b]}) for a in ("draw", "holdout")
           for b in sets if b != a and not (a == "holdout" and b == "draw")}
    report["disjoint"] = {"content_shared": shared, "ids_shared": ids}
    if any(shared.values()) or any(ids.values()) or len(contents["draw"]) != len(draw):
        return stop(EXIT_DATA, f"the draw or the holdout shares an episode: {shared}, ids {ids}")
    try:
        report["leak"] = D.told_leak_report([], draw + hold + built["dev"] + built["test"], assert_disjoint=True)
    except D.LeakError as err:
        return stop(EXIT_LEAK, f"leak: {err}")

    # 4. train wording only
    bad = train_partition_violations(world, draw + hold)
    report["train_partition"] = {"violations": bad,
                                 "correction_wrappers_used": dict(sorted(Counter(
                                     t for e in draw for t in e["meta"]["templates"]
                                     if t.startswith("corrections")).items()))}
    if bad:
        return stop(EXIT_LEAK, f"template or wrapper ids outside the train partition: {bad[:5]}")

    # 5. plain changes
    report["plain"] = plain_report(draw)
    report["plain_holdout"] = plain_report(hold)
    if report["plain"]["n_violations"] or report["plain"]["plain"] == 0:
        return stop(EXIT_DATA, f"plain changes: {report['plain']}")
    if report["plain_holdout"]["plain"]:
        return stop(EXIT_DATA, "the holdout is the default world's and must hold no plain change")

    # write, pin
    for path, rows, want, key in ((args.out, draw, args.expect_sha, "draw"),
                                  (args.holdout_out, hold, args.expect_holdout_sha, "holdout")):
        got = sha(rows)
        report[key]["sha256"] = got
        if want and got != want:
            return stop(EXIT_DATA, f"the {key} hashes to {got}, not the pinned {want}; nothing written")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(jsonl_bytes(rows))
        report[key]["path"] = str(path)
    print(f"draw {len(draw)} -> {args.out} ({report['draw']['sha256'][:12]}), plain {report['plain']['plain']}/"
          f"{report['plain']['update_lines']} update lines; holdout {len(hold)} -> {args.holdout_out} "
          f"({report['holdout']['sha256'][:12]})", flush=True)

    # 6. order-necessary rows
    if args.count:
        import r1_replay as RP  # noqa: PLC0415

        weights = RP.parse_weights(args.weights) if args.weights else None
        report["order_necessary"] = count_order_necessary(args.out, worth_path=args.worth, keys_cache=args.keys_cache,
                                                          k=args.k, sleep_every=args.sleep_every or None,
                                                          weights=weights, device=args.device)
        if not report["order_necessary"]["passes"]:
            return stop(EXIT_DATA, f"{report['order_necessary']['order_necessary']} order-necessary rows, fewer than "
                                   f"{MIN_ORDER_NECESSARY}: enlarge the draw (row A14 R4)")
    report.update({"verdict": "ok", "seconds": round(time.time() - t0, 1)})
    return report, 0


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dev", default=None, help="the pinned dev episodes file, hashed against its pin when given")
    ap.add_argument("--test", default=None, help="the pinned test episodes file, likewise (hashed, never read)")
    ap.add_argument("--episodes-train", default=None, help="the label runs' episodes_train.jsonl, likewise")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--plain-frac", type=float, default=0.5)
    ap.add_argument("--line-labels", action="store_true",
                    help="row A14 R5: the draw records meta.line_labels / question_labels (the holdout never does)")
    ap.add_argument("--holdout-n", type=int, default=150)
    ap.add_argument("--holdout-seed", type=int, default=3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--holdout-out", required=True)
    ap.add_argument("--expect-sha", default="", help="the draw's pinned sha256 ('' before it is known)")
    ap.add_argument("--expect-holdout-sha", default="")
    ap.add_argument("--count", action="store_true", help="count order-necessary rows (keys: torch)")
    ap.add_argument("--worth", default="checkpoints/mind-worth.npz")
    ap.add_argument("--keys-cache", default=None)
    ap.add_argument("--device", default="cpu", help="where --count computes keys (cuda on the laptop)")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--sleep-every", type=int, default=0)
    ap.add_argument("--weights", default="order_necessary=5,update=1",
                    help="the live replay's weights (pinned 2026-09-29: order-necessary x5, other update rows x1)")
    ap.add_argument("--json", required=True)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    report, code = run(args)
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(report, indent=1, default=str) + "\n", encoding="utf-8")
    print(f"R4 train data: {report['verdict']} (exit {code})", flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
