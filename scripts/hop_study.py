#!/usr/bin/env python3
"""A latent hop for the plain search: does a JEPA-style predictor in the frozen bge-small key space find the second fact
of a multi-fact question better than a plain text re-query or a BM25 hybrid? CPU only; nothing generates.

Why. The plain search (a55_simple's R) puts every evidence exchange in front of the model for 0.909 of A55's answerable
questions, but for 0.40 of its counting questions and 0.68 of its two-fact ones (`a55-simple-plan.json`). Those miss
because the second fact shares little with the question: "my manager is Odalys" ... "Odalys is off to Leuven" ->
"where is my manager going?". Note 28 (§2.4, P3) ranks an embedding-level hop (`treehop-numbers`) as the JEPA option
this repo never ran: the question's key and a retrieved unit's key go in, the key of the unit that completes the chain
comes out, with no text and no LLM. J1-J3 (query-side predictors) were dropped; the shipped A31 hop is a different
thing (a head on the reader's state, trained with the reader).

Methods, each showing the same 8 units (plus A55's 3-exchange session history, as R does):
* **dense:** R, the top 8 by the closer of a unit's user-turn and reply keys.
* **hybrid:** the dense and BM25 rankings fused by reciprocal rank (c = 60), top 8: the stronger non-JEPA baseline note
  28 names, which the shipped recall does not have.
* **text-hop:** the top 6 dense, then for each of the top 2 the best new unit for the key of "question + that unit's
  words": pseudo-relevance feedback, no training.
* **latent-hop:** the same, with the key predicted from the question's key and the unit's key by a residual MLP (zero-
  initialised output, so it starts as the question's key), trained by InfoNCE on two-hop chains: the told world's
  training split (`build_mind_data --sources told`, its own entity, value and template hold-outs) and HotpotQA's
  bridge questions. Five seeds.
* **latent-hop-shuffled:** the predictor trained on shuffled targets. The control: it must not beat dense.

The reading is evidence recall: whether every exchange holding the answer is shown (all), per category and pooled, on
A55's 350 answerable test probes and A57's 120 answerable LongMemEval questions, with the hop methods paired against
dense and hybrid (exact McNemar). The training texts are asserted disjoint from both evaluations.

    python3 scripts/relay_submit.py --sync job configs/hop-study.json     # the laptop: bge-small on its GPU
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import a55_eval as E  # noqa: E402
import a55_simple as S1  # noqa: E402

BUDGET, HOPS, HISTORY = 8, 2, 3
SEEDS = (0, 1, 2, 3, 4)
METHODS = ("dense", "hybrid", "text-hop", "latent-hop", "latent-hop-shuffled", "hybrid-hop", "hybrid-hop-shuffled")


def say(message: str) -> None:
    print(f"[hop-study] {message}", flush=True)


DiskKeys = S1.DiskKeys      # the product's key per text, cached on disk (shared with a57_simple's plan)


# =====================================================================================================================
# the methods (pure numpy over unit keys)
# =====================================================================================================================

# BM25, rank and reciprocal-rank fusion live in a55_simple, whose R3 arm uses the same hybrid this study measured.
tokens, bm25_scores, rank, rrf = S1.tokens, S1.bm25_scores, S1.rank, S1.rrf


def unit_keys(units: list[dict], keys) -> tuple[np.ndarray, np.ndarray]:
    """Each unit's user-turn key and reply key (the user key where there is no reply)."""
    user = keys([u["user"] or (u["reply"] or "") for u in units])
    reply = keys([u["reply"] or u["user"] or "" for u in units])
    return user, reply


def dense_scores(q: np.ndarray, ukeys) -> np.ndarray:
    user, reply = ukeys
    return np.maximum(user @ q, reply @ q)


def shown(method: str, units: list[dict], ukeys, q: np.ndarray, question: str, keys, *, held: list[int],
          predictor=None) -> list[int]:
    """The units a method shows: ``held`` (the session history, always shown) and ``BUDGET`` more."""
    base = [i for i in rank(dense_scores(q, ukeys)) if i not in held]
    if method == "dense":
        return sorted(set(held) | set(base[:BUDGET]))
    if method in ("hybrid", "hybrid-hop"):
        bm = rank(bm25_scores([tokens(u["user"] + " " + (u["reply"] or "")) for u in units], tokens(question)))
        fused = [i for i in rrf(base, [i for i in bm if i not in held]) if i not in held]
        if method == "hybrid":
            return sorted(set(held) | set(fused[:BUDGET]))
        base = fused                   # hybrid-hop: the latent hop from the hybrid's top, filled from the hybrid order
    first = base[:BUDGET - HOPS]
    picked = set(held) | set(first)
    for i in first[:HOPS]:
        if method == "text-hop":
            q2 = keys([question + " " + units[i]["user"] + " " + (units[i]["reply"] or "")])[0]
        else:
            q2 = predictor(q, ukeys[0][i])
        nxt = next((j for j in rank(dense_scores(q2, ukeys)) if j not in picked), None)
        if nxt is not None:
            picked.add(nxt)
    for j in base:                     # a hop that found nothing new leaves its place to the dense ranking
        if len(picked) >= len(held) + BUDGET:
            break
        picked.add(j)
    return sorted(picked)


def all_shown(evidence: list[int], picked) -> bool | None:
    return None if not evidence else all(i in set(picked) for i in evidence)


# =====================================================================================================================
# the predictor (torch, CPU)
# =====================================================================================================================

def chains(mind: Path) -> list[dict]:
    """Two-hop training chains: the told world's training split (support fact 1 -> 2, the task's other facts as hard
    negatives) and HotpotQA's bridge questions (its two supporting sentences, in the order given)."""
    out = []
    for split in ("train", "dev", "test"):
        for line in open(mind / f"{split}.jsonl"):
            r = json.loads(line)
            if r["kind"] != "twohop" or len(r.get("support") or ()) != 2:
                continue
            if r["source"] == "told" and split != "train":
                continue                 # the told world's dev and test stay held out
            a, b = (r["facts"][i] for i in r["support"])
            negs = [f for i, f in enumerate(r["facts"]) if i not in r["support"]]
            out.append({"source": r["source"], "question": r["question"], "first": a, "second": b, "negs": negs})
    return out


def train_predictor(rows: list[dict], keys, *, seed: int, shuffled: bool = False, epochs: int = 12):
    """A residual MLP from [q, r, q*r, |q-r|] to a key, zero-initialised at its output so it starts as q; InfoNCE at
    tau 0.05 over the batch's targets and each chain's own hard negatives."""
    import torch

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    q = torch.tensor(keys([r["question"] for r in rows]))
    a = torch.tensor(keys([r["first"] for r in rows]))
    t_np = keys([r["second"] for r in rows])
    if shuffled:
        t_np = t_np[rng.permutation(len(t_np))]
    t = torch.tensor(t_np)
    negs = [torch.tensor(keys(r["negs"])) if r["negs"] else torch.zeros(0, q.shape[1]) for r in rows]
    d = q.shape[1]
    net = torch.nn.Sequential(torch.nn.Linear(4 * d, 1024), torch.nn.GELU(), torch.nn.Linear(1024, d))
    torch.nn.init.zeros_(net[2].weight)
    torch.nn.init.zeros_(net[2].bias)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)

    def fwd(qq, aa):
        out = qq + net(torch.cat([qq, aa, qq * aa, (qq - aa).abs()], dim=-1))
        return torch.nn.functional.normalize(out, dim=-1)

    for _ in range(epochs):
        order = rng.permutation(len(rows))
        for s in range(0, len(order), 256):
            idx = order[s:s + 256]
            p = fwd(q[idx], a[idx])
            logits = p @ t[idx].T / 0.05
            hard = [negs[i] for i in idx]
            width = max(h.shape[0] for h in hard)
            if width:
                pad = torch.full((len(idx), width), -1e4)
                for row, h in enumerate(hard):
                    if h.shape[0]:
                        pad[row, :h.shape[0]] = (p[row:row + 1] @ h.T / 0.05)[0]
                logits = torch.cat([logits, pad], dim=1)
            loss = torch.nn.functional.cross_entropy(logits, torch.arange(len(idx)))
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()

    def predict(qv: np.ndarray, av: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return fwd(torch.tensor(qv)[None], torch.tensor(av)[None])[0].numpy()
    return predict


# =====================================================================================================================
# the evaluations
# =====================================================================================================================

def a55_items() -> list[dict]:
    """A55's answerable test probes as R sees them (earlier probes' replies empty, as in the plan mode)."""
    episodes, _ = E.load_split("test")
    out = []
    for ep in episodes:
        for info in E.episode_probes(ep):
            if info["category"] == E.NT:
                continue
            units = S1.exchanges_before(ep, info, {})
            ev = [i for i, u in enumerate(units) if any(alt["turn"] in u["covers"] for f in info["facts"] for alt in f)]
            need = [[i for i, u in enumerate(units) if any(alt["turn"] in u["covers"] for alt in f)]
                    for f in info["facts"]]
            held = [i for i, u in enumerate(units) if u["session"] == info["session"]][-HISTORY:]
            out.append({"set": "a55", "cell": info["category"], "question": info["text"], "units": units,
                        "need": need, "evidence": ev, "held": held})
    return out


def a57_items(limit: int = 0) -> list[dict]:
    import a57_simple as S7

    out = []
    for q in S7.questions(argparse.Namespace(limit=limit)):
        if q.is_abstention:
            continue
        units = S7.units_of(q)
        ev = [i for i, u in enumerate(units) if u["evidence"]]
        out.append({"set": "a57", "cell": q.question_type, "question": q.question, "units": units,
                    "need": [[i] for i in ev], "evidence": ev, "held": []})
    return out


def covered(item: dict, picked) -> bool | None:
    """Every fact has one of its holding units shown (A55: a fact's alternatives; A57: every evidence exchange)."""
    if not item["need"]:
        return None
    got = set(picked)
    return all(any(i in got for i in alts) for alts in item["need"])     # a fact no unit holds is a miss


def assert_disjoint(train: list[dict], items: list[dict]) -> int:
    seen = {t for r in train for t in (r["question"], r["first"], r["second"], *r["negs"])}
    hits = sum(1 for it in items for u in it["units"] if u["user"] in seen or (u["reply"] or "") in seen)
    if hits:
        raise SystemExit(f"{hits} evaluation turns appear word for word in the training chains")
    return 0


def paired(a: dict, b: dict) -> dict:
    both = [k for k in a if k in b and a[k] is not None and b[k] is not None]
    only_a = sum(1 for k in both if a[k] and not b[k])
    only_b = sum(1 for k in both if b[k] and not a[k])
    return {"n": len(both), "only_this": only_a, "only_that": only_b, "mcnemar_p": S1.mcnemar_p(only_a, only_b)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mind", required=True, help="a build_mind_data --sources told hotpot output directory")
    ap.add_argument("--cache", default="", help="an .npz key cache (default: none)")
    ap.add_argument("--a57-limit", type=int, default=0)
    ap.add_argument("--device", default="cpu", help="where bge-small keys texts (cuda on the laptop)")
    ap.add_argument("--json", default="docs/log/hop-study.json")
    args = ap.parse_args(argv)

    import torch

    from jepa.mind.encoder import Backbone

    torch.set_num_threads(2)
    t0 = time.time()
    bb = Backbone.from_pretrained(S1.BACKBONE, device=args.device)
    keys = DiskKeys(lambda texts: np.concatenate([bb(texts[i:i + 64])[2].float().cpu().numpy()
                                                  for i in range(0, len(texts), 64)]),
                    Path(args.cache) if args.cache else None)
    train = chains(Path(args.mind))
    items = a55_items() + a57_items(args.a57_limit)
    assert_disjoint(train, items)
    say(f"{len(train)} training chains ({Counter(r['source'] for r in train)}), {len(items)} evaluation questions")
    predictors = {("latent-hop", s): train_predictor(train, keys, seed=s) for s in SEEDS}
    predictors.update({("latent-hop-shuffled", s): train_predictor(train, keys, seed=s, shuffled=True)
                       for s in SEEDS})
    keys.save()
    say(f"trained {len(predictors)} predictors in {time.time() - t0:.0f} s")
    got: dict[str, dict] = defaultdict(dict)       # method (or method@seed) -> item id -> covered
    for n, it in enumerate(items):
        ukeys = unit_keys(it["units"], keys)
        q = keys([it["question"]])[0]
        iid = f"{it['set']}:{n}"
        for m in ("dense", "hybrid", "text-hop"):
            got[m][iid] = covered(it, shown(m, it["units"], ukeys, q, it["question"], keys, held=it["held"]))
        for (m, s), pred in predictors.items():
            got[f"{m}@{s}"][iid] = covered(it, shown(m, it["units"], ukeys, q, it["question"], keys, held=it["held"],
                                                     predictor=pred))
            # the two complement each other (the hop wins counting and multi-session, the hybrid two-fact and
            # temporal), so the hop also runs from the hybrid's top; with the shuffled predictor it is the control
            hm = "hybrid-hop" if m == "latent-hop" else "hybrid-hop-shuffled"
            got[f"{hm}@{s}"][iid] = covered(it, shown("hybrid-hop", it["units"], ukeys, q, it["question"], keys,
                                                      held=it["held"], predictor=pred))
        if n % 50 == 49:
            keys.save()
            say(f"{n + 1}/{len(items)} questions read")
    keys.save()
    cells = {it["set"] + ":" + it["cell"] for it in items}
    out = {"what": "evidence recall (every fact shown) of the plain search with a latent hop against a text re-query and "
                   "a BM25 hybrid, at one budget; CPU, no generation", "budget": BUDGET, "hops": HOPS,
           "history_a55": HISTORY, "seeds": list(SEEDS), "train": dict(Counter(r["source"] for r in train)),
           "floor": "dense", "baseline": "hybrid", "methods": {}, "paired": {}}
    ids_by = defaultdict(list)
    for n, it in enumerate(items):
        ids_by[it["set"] + ":" + it["cell"]].append(f"{it['set']}:{n}")
        ids_by[it["set"] + ":all"].append(f"{it['set']}:{n}")
    for m, res in got.items():
        row = {}
        for cell in sorted(cells) + ["a55:all", "a57:all"]:
            xs = [res[i] for i in ids_by[cell] if res.get(i) is not None]
            if xs:
                row[cell] = {"n": len(xs), "all_shown": round(float(np.mean(xs)), 4)}
        out["methods"][m] = row
    for s in SEEDS:
        for ref in ("dense", "hybrid", "text-hop"):
            out["paired"][f"latent-hop@{s} vs {ref}"] = paired(got[f"latent-hop@{s}"], got[ref])
        out["paired"][f"latent-hop-shuffled@{s} vs dense"] = paired(got[f"latent-hop-shuffled@{s}"], got["dense"])
        for ref in ("hybrid", f"latent-hop@{s}"):
            out["paired"][f"hybrid-hop@{s} vs {ref}"] = paired(got[f"hybrid-hop@{s}"], got[ref])
        out["paired"][f"hybrid-hop-shuffled@{s} vs hybrid"] = paired(got[f"hybrid-hop-shuffled@{s}"], got["hybrid"])
    for ref in ("dense", "hybrid"):
        out["paired"][f"text-hop vs {ref}"] = paired(got["text-hop"], got[ref])
    out["paired"]["hybrid vs dense"] = paired(got["hybrid"], got["dense"])
    S1.write_json(ROOT / args.json, out)
    for m in ("dense", "hybrid", "text-hop", "latent-hop@0", "latent-hop-shuffled@0", "hybrid-hop@0",
              "hybrid-hop-shuffled@0"):
        r = out["methods"][m]
        say(f"{m:22s} a55 {r['a55:all']['all_shown']} (TH {r.get('a55:TH', {}).get('all_shown')}, CT "
            f"{r.get('a55:CT', {}).get('all_shown')})  a57 {r['a57:all']['all_shown']}")
    say(f"wrote {args.json} in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
