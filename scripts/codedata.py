#!/usr/bin/env python3
"""Row A64's training data (decision 71; `docs/research/32-code-corpora.md`): the leak check. Common Pile's
stackv2_edu_filtered, the first-choice code corpus, states no decontamination, and web text quotes HumanEval and MBPP,
so every training document is checked against every evaluation item before it can be used.

A document leaks an item when the two share a 13-gram of whitespace tokens, the overlap unit GPT-3's contamination
study introduced. The evaluation items are each HumanEval+ and MBPP+ task's prompt with its canonical solution (the
pinned release files `scripts/codebars.py` reads), and every told entry, request and answer of the code-with-memory
set (`scripts/codemem_set.py`, all four batches). An item shorter than 13 tokens has no gram and cannot be caught this
way; the index counts such items, so that gap is visible. One shared gram is enough to drop a document: a false
positive costs one training file, and the clean controls show few (`controls`).

Grams are kept as 64-bit blake2b hashes, which are stable across processes, unlike Python's own `hash`.

`--mode prepare` builds the training tokens on the funded box. The code is Common Pile's stackv2_edu_filtered: its
Python, JavaScript and shell files at the edu classifier's `int_score` of 3 or more, its shards read whole in the order
given. The text is FineWeb-Edu's sample-10BT at A60c's pinned revision (`a60c_tokenizer.hf_rows`). A document that
leaks is dropped and counted against the items it carries. What is kept becomes uint32 token shards (Qwen's 151k
vocabulary does not fit uint16), each document after `<|endoftext|>`. A manifest records every input, count and
sha256. The provenance lists, one a shard (blob, repo, path, licence for every code file kept), are what the
release must publish under the corpus terms (note 32). The latest Software Heritage `visit_date` among the kept files bounds the code's
cutoff. A finished input shard is never read again, so `--resume` goes on from the manifest.

    python3 scripts/codedata.py --mode index          # the index's own reading: items, grams, the short ones
    .venv/bin/python scripts/codedata.py --mode prepare --tokenizer Qwen/Qwen2.5-0.5B-Instruct --out runs/a64-data
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import codebars as CB  # noqa: E402  the pinned HumanEval+ and MBPP+ releases
import codemem_set as CM  # noqa: E402  the code-with-memory set

N = 13
SETS = ("humanevalplus", "mbppplus")
CODEMEM = ",".join(f"configs/codemem-episodes-batch{i}.json" for i in (1, 2, 3, 4))
OUT = "docs/log/codedata-index.json"
CODE_REPO = "common-pile/stackv2_edu_filtered"
LANGUAGES = ("Python", "JavaScript", "Shell")
MIN_SCORE = 3
# The shards whose first file is Python (73-84), shell (87-88) and JavaScript (50-64), read by the research agent on
# 2026-10-27 (note 32); a neighbour's files are dropped by language, so a boundary off by one costs nothing.
CODE_SHARDS = "73-84,87-88,50-64"
EOT = "<|endoftext|>"
SHARD_TOKENS = 100_000_000                            # a text shard: 400 MB of uint32


def separator(tok) -> tuple[int, str]:
    """The id and the token that end a document in the shards: ``<|endoftext|>`` where the vocabulary has it (Qwen's,
    every shard before 2026-10-30), else the tokenizer's end-of-sequence token (MiniCPM5's ``</s>``, decision 93's
    base). Refused when a tokenizer has neither: a corpus whose documents run together teaches the loop no ending at
    all (`docs/plan/loop-fix-build.md`). Read from the vocabulary, not `convert_tokens_to_ids`, whose answer for a
    missing token is the unknown id, which is an id."""
    vocab = tok.get_vocab() if hasattr(tok, "get_vocab") else None
    if vocab is not None:
        if EOT in vocab:
            return int(vocab[EOT]), EOT
        eos = getattr(tok, "eos_token", None)
        if eos and eos in vocab:
            return int(vocab[eos]), str(eos)
    else:                                              # a tokenizer without a vocabulary table (a test's stub)
        unk = getattr(tok, "unk_token_id", None)
        eot = tok.convert_tokens_to_ids(EOT)
        if isinstance(eot, int) and eot >= 0 and eot != unk:
            return eot, EOT
        eos, eos_id = getattr(tok, "eos_token", None), getattr(tok, "eos_token_id", None)
        if eos and isinstance(eos_id, int) and eos_id >= 0:
            return eos_id, str(eos)
    raise SystemExit(f"the tokenizer has neither {EOT} nor an end-of-sequence token to separate documents")


def say(message: str) -> None:
    print(f"[codedata] {message}", flush=True)


def gram_hashes(text: str, n: int = N) -> set[int]:
    """Every n-gram of ``text``'s whitespace tokens, as a stable 64-bit hash."""
    toks = text.split()
    return {int.from_bytes(hashlib.blake2b(" ".join(toks[i:i + n]).encode(), digest_size=8).digest(), "little")
            for i in range(len(toks) - n + 1)}


class LeakIndex:
    """Which evaluation items each gram belongs to."""

    def __init__(self, items: dict[str, str], n: int = N) -> None:
        self.n = n
        self.owners: dict[int, set[str]] = defaultdict(set)
        self.short = []
        for item, text in items.items():
            got = gram_hashes(text, n)
            if not got:
                self.short.append(item)
            for g in got:
                self.owners[g].add(item)
        self.items = len(items)

    def leaks(self, doc: str) -> set[str]:
        """The evaluation items ``doc`` shares a gram with; empty when it is clean."""
        out: set[str] = set()
        for g in gram_hashes(doc, self.n):
            out |= self.owners.get(g, set())
        return out

    def record(self) -> dict:
        return {"n": self.n, "items": self.items, "grams": len(self.owners), "short_items": len(self.short),
                "short": sorted(self.short)}


def eval_items(sets=SETS, codemem: str = CODEMEM) -> dict[str, str]:
    """Every evaluation item's text by id: a bar task's prompt and canonical solution, and a code-with-memory
    episode's told entries, requests and answers (each episode one item, since its parts are asked together)."""
    items = {}
    for name in sets:
        for t in CB.load(name):
            items[f"{name}:{t['task_id']}"] = t["prompt"] + "\n" + t["canonical_solution"]
    if codemem:
        for ep in CM.load_episodes(codemem):
            parts = [e.text for e in ep.told] + [x for p in ep.probes for x in (p.request, p.floor, p.ceiling)]
            items[f"codemem:{ep.id}"] = "\n".join(parts)
    return items


def planted(clean: str, item: str, width: int = 7) -> str:
    """``item`` set into the middle of ``clean`` with its layout changed (``width`` tokens a line), as a copy pasted
    into another file would be."""
    toks = item.split()
    moved = "\n".join(" ".join(toks[i:i + width]) for i in range(0, len(toks), width))
    half = len(clean) // 2
    return clean[:half] + "\n" + moved + "\n" + clean[half:]


def controls(index: LeakIndex, items: dict[str, str], clean: dict[str, list[str]]) -> dict:
    """The check's floor and ceiling. The floor is how many files of each clean set it flags, and a flag there only
    drops a training file. The ceiling is how many items it catches when each is planted, re-wrapped, into a clean
    file; that must be every item long enough to have a gram."""
    host = next(iter(clean.values()))[0]
    caught = [item for item, text in items.items() if item in index.leaks(planted(host, text))]
    return {"clean": {name: {"files": len(docs), "flagged": sum(1 for d in docs if index.leaks(d))}
                      for name, docs in clean.items()},
            "planted": len(items), "planted_caught": len(caught), "missed": sorted(set(items) - set(caught))[:20]}


def own_code() -> list[str]:
    """This repository's own package code, which quotes no evaluation item. Its one known hit is the month-length table
    in `told_bank.py`, which HumanEval/124's solution also holds."""
    return [f.read_text(encoding="utf-8") for f in sorted((ROOT / "src" / "jepa").rglob("*.py"))]


def stdlib_code() -> list[str]:
    """The running Python's standard library, without its tests: hundreds of real files written long before these
    benchmarks."""
    import sysconfig

    out = []
    for f in sorted(Path(sysconfig.get_paths()["stdlib"]).rglob("*.py")):
        if "test" in f.parts or "site-packages" in f.parts:
            continue
        try:
            out.append(f.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, OSError):
            continue
    return out


# =====================================================================================================================
# the training tokens (--mode prepare)
# =====================================================================================================================

def shard_list(spec: str) -> list[int]:
    """"73-84,87-88" as [73, ..., 84, 87, 88], in the order given."""
    out = []
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        out += list(range(int(lo), int(hi or lo) + 1))
    return out


def code_records(path: Path):
    """One stackv2_edu_filtered shard's files, in file order."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def keep_code(rec: dict, index: LeakIndex, stats: Counter, leaked: Counter, *, languages=LANGUAGES,
              min_score: int = MIN_SCORE) -> bool:
    """Whether a code file may be trained on, with why not counted in ``stats``. The licence is checked on every file,
    not left to the corpus's word."""
    md = rec.get("metadata") or {}
    stats["seen"] += 1
    if md.get("language") not in languages:
        stats["dropped_language"] += 1
        return False
    if (rec.get("int_score") or 0) < min_score:
        stats["dropped_score"] += 1
        return False
    if md.get("license_type") != "permissive":
        stats["dropped_licence"] += 1
        return False
    if not (rec.get("text") or "").strip():
        stats["dropped_empty"] += 1
        return False
    hit = index.leaks(rec["text"])
    if hit:
        stats["dropped_leak"] += 1
        leaked.update(hit)
        return False
    stats["kept"] += 1
    return True


class Shard:
    """One uint32 token shard being filled: each document after ``eot``."""

    def __init__(self, eot: int) -> None:
        self.eot, self.parts, self.tokens, self.docs = eot, [], 0, 0

    def add(self, texts: list[str], tok) -> list[int]:
        """``texts`` tokenised and appended; each one's token count, its ``eot`` included."""
        import numpy as np

        sizes = []
        for ids in tok(texts, add_special_tokens=False)["input_ids"]:
            self.parts.append(np.asarray([self.eot, *ids], dtype="<u4"))
            sizes.append(len(ids) + 1)
        self.tokens += sum(sizes)
        self.docs += len(texts)
        return sizes

    def close(self, path: Path) -> dict:
        import numpy as np

        arr = np.concatenate(self.parts) if self.parts else np.zeros(0, dtype="<u4")
        tmp = path.with_name(path.name + ".part")
        arr.tofile(tmp)
        tmp.replace(path)
        return {"file": path.name, "tokens": int(arr.size), "docs": self.docs,
                "sha256": hashlib.sha256(memoryview(arr)).hexdigest()}


def tokenizer_sha(tok) -> str:
    """A fast tokenizer's whole serialised vocabulary and rules; anything else by its name (never ``repr``, which
    carries an address)."""
    backend = getattr(tok, "backend_tokenizer", None)
    text = backend.to_str() if backend is not None else getattr(tok, "name_or_path", type(tok).__qualname__)
    return hashlib.sha256(text.encode()).hexdigest()


def write_manifest(path: Path, m: dict) -> None:
    m["written"] = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
    tmp = path.with_suffix(".json.part")
    tmp.write_text(json.dumps(m, indent=1) + "\n")
    tmp.replace(path)


def prepare_code(m: dict, mpath: Path, out: Path, tok, index: LeakIndex, *, fetch, shards: list[int],
                 budget: int, min_score: int, batch: int = 500) -> None:
    """Code shards in the order given, each read whole, until ``budget`` tokens; a finished one is never read again."""
    code = m["code"]
    done = {s["input"] for s in code["done"]}
    for i in shards:
        name = f"stack-edu-{i:04d}.json.gz"
        if name in done:
            continue
        if code["tokens"] >= budget:
            break
        t0 = time.time()
        shard, stats, leaked, by_lang = Shard(m["eot_id"]), Counter(), Counter(), Counter()
        texts, langs, prov, latest = [], [], [], None

        def flush() -> None:
            for lang, n in zip(langs, shard.add(texts, tok)):
                by_lang[lang] += n
            texts.clear()
            langs.clear()

        for rec in code_records(fetch(name)):
            if not keep_code(rec, index, stats, leaked, min_score=min_score):
                continue
            md = rec["metadata"]
            texts.append(rec["text"])
            langs.append(md["language"])
            prov.append({k: md.get(k) for k in ("blob_id", "repo_name", "path", "license", "revision_id")})
            if md.get("visit_date"):
                latest = max(latest or md["visit_date"], md["visit_date"])
            if len(texts) >= batch:
                flush()
        flush()
        closed = {"input": name, **shard.close(out / f"code-{i:04d}.bin"), "stats": dict(stats),
                  "tokens_by_language": dict(by_lang), "leaked_items": dict(leaked), "latest_visit_date": latest,
                  "seconds": round(time.time() - t0, 1)}
        # One provenance file a shard, written whole: a shard redone after an interruption rewrites its own list
        # rather than appending a second copy.
        with gzip.open(out / f"provenance-{i:04d}.jsonl.gz", "wt", encoding="utf-8") as f:
            f.writelines(json.dumps(p) + "\n" for p in prov)
        code["done"].append(closed)
        code["tokens"] = sum(s["tokens"] for s in code["done"])
        code["latest_visit_date"] = max(filter(None, (s["latest_visit_date"] for s in code["done"])), default=None)
        write_manifest(mpath, m)
        say(f"{name}: {closed['tokens']:,} tokens from {stats['kept']:,} of {stats['seen']:,} files "
            f"({stats['dropped_leak']} leaking); code {code['tokens']:,} of {budget:,}")


def prepare_text(m: dict, mpath: Path, out: Path, tok, index: LeakIndex, *, rows, budget: int,
                 shard_tokens: int = SHARD_TOKENS, batch: int = 1000) -> None:
    """FineWeb-Edu's rows in stream order until ``budget`` tokens, in shards of ``shard_tokens``. A closed shard
    records the last row it holds, and a resumed run starts after it. A budget already met opens no stream, and the
    stream is closed when the budget stops it: an abandoned streaming iterator's worker threads held the mini run's
    process open after its last line (2026-10-27)."""
    text = m["text"]
    if text["tokens"] >= budget:
        return
    skip = text["next_row_after"]
    shard, stats, leaked, texts, last = Shard(m["eot_id"]), Counter(text["stats"]), Counter(text["leaked_items"]), \
        [], None

    def close() -> None:
        nonlocal shard
        if texts:
            shard.add(texts, tok)
            texts.clear()
        if shard.docs:
            text["shards"].append({**shard.close(out / f"text-{len(text['shards']):04d}.bin"), "last_row": last})
            text["tokens"] = sum(s["tokens"] for s in text["shards"])
            text["next_row_after"], text["stats"], text["leaked_items"] = last, dict(stats), dict(leaked)
            write_manifest(mpath, m)
            say(f"text: {text['tokens']:,} tokens of {budget:,} in {len(text['shards'])} shards")
        shard = Shard(m["eot_id"])

    for idx, row in enumerate(rows):
        if skip is not None and idx <= skip:
            continue
        if text["tokens"] + shard.tokens >= budget:
            break
        stats["seen"] += 1
        last = idx                                    # every row seen, so a resumed run counts none twice
        body = row.get("text") or ""
        if not body.strip():
            stats["dropped_empty"] += 1
            continue
        hit = index.leaks(body)
        if hit:
            stats["dropped_leak"] += 1
            leaked.update(hit)
            continue
        stats["kept"] += 1
        texts.append(body)
        if len(texts) >= batch:
            shard.add(texts, tok)
            texts.clear()
            if shard.tokens >= shard_tokens:
                close()
    close()
    if hasattr(rows, "close"):
        rows.close()


def prepare(args, *, tok=None, fetch=None, rows=None) -> int:
    """The training tokens, as the module docstring says; ``tok``, ``fetch`` (a shard name to its local path) and
    ``rows`` (the text stream) replace the network in tests."""
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    mpath = out / "manifest.json"
    if rows is None and args.text_tokens > 0:
        try:                                          # the text stream needs it, but only after hours of code
            import datasets  # noqa: F401
        except ImportError:
            raise SystemExit("the text slice streams FineWeb-Edu with `datasets`: install it before the code pass")
    if tok is None:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.tokenizer)
    eot, eot_token = separator(tok)
    revision = args.code_revision
    if fetch is None:
        from huggingface_hub import HfApi, hf_hub_download

        revision = revision or HfApi().dataset_info(CODE_REPO).sha

        def fetch(name):
            return Path(hf_hub_download(CODE_REPO, name, repo_type="dataset", revision=revision))
    index = LeakIndex(eval_items(codemem=args.codemem))
    import a60c_tokenizer as T

    base = {"tokenizer": args.tokenizer, "tokenizer_sha256": tokenizer_sha(tok), "eot_id": eot, "dtype": "uint32",
            **({"eot_token": eot_token} if eot_token != EOT else {}),   # Qwen manifests read as they always did
            "leak_index": {k: v for k, v in index.record().items() if k != "short"},
            "code_repo": CODE_REPO, "code_revision": revision, "languages": list(LANGUAGES),
            "min_score": args.min_score, "text_dataset": T.DATASET, "text_config": T.DATASET_CONFIG,
            "text_revision": T.DATASET_REVISION}
    m = json.loads(mpath.read_text()) if args.resume and mpath.exists() else None
    targets = {"code_tokens": args.code_tokens, "text_tokens": args.text_tokens, "code_shards": args.code_shards}
    if m is not None:
        differ = {k: (m.get(k), v) for k, v in base.items() if m.get(k) != v}
        if differ:
            raise SystemExit(f"{mpath} was written for other inputs ({differ}); move it aside")
        if m.get("complete") and m.get("targets") == targets:      # nothing left to do: no corpus, no stream opened
            if args.record:
                write_manifest(ROOT / args.record, m)
            say(f"{mpath.relative_to(ROOT)} is already complete for these targets")
            return 0
    elif mpath.exists():
        raise SystemExit(f"{mpath} exists: --resume goes on from it, or move it aside")
    else:
        m = {**base, "code": {"done": [], "tokens": 0, "latest_visit_date": None},
             "text": {"shards": [], "tokens": 0, "next_row_after": None, "stats": {}, "leaked_items": {}}}
    m["targets"] = targets
    write_manifest(mpath, m)
    prepare_code(m, mpath, out, tok, index, fetch=fetch, shards=shard_list(args.code_shards), budget=args.code_tokens,
                 min_score=args.min_score)
    prepare_text(m, mpath, out, tok, index, rows=T.hf_rows(T.DATASET_REVISION) if rows is None else rows,
                 budget=args.text_tokens)
    m["complete"] = True
    write_manifest(mpath, m)
    if args.record:                                   # the manifest beside the run's other records; the shards stay
        write_manifest(ROOT / args.record, m)
    say(f"code {m['code']['tokens']:,} tokens (latest visit {m['code']['latest_visit_date']}), text "
        f"{m['text']['tokens']:,}; manifest {mpath.relative_to(ROOT)}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=("index", "prepare"), default="index")
    ap.add_argument("--codemem", default=CODEMEM)
    ap.add_argument("--json", default=OUT)
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-0.5B-Instruct", help="prepare: the base's tokenizer")
    ap.add_argument("--out", default="runs/a64-data", help="prepare: the shards, the manifest, the provenance")
    ap.add_argument("--code-shards", default=CODE_SHARDS, help="prepare: stackv2_edu_filtered shards, in order")
    ap.add_argument("--code-revision", default="", help="prepare: the corpus's commit (default: the latest, recorded)")
    ap.add_argument("--code-tokens", type=int, default=5_000_000_000)
    ap.add_argument("--text-tokens", type=int, default=1_000_000_000)
    ap.add_argument("--min-score", type=int, default=MIN_SCORE, help="prepare: the edu classifier's int_score floor")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--record", default="", help="prepare: also write the finished manifest here (docs/log)")
    args = ap.parse_args(argv)
    if args.mode == "prepare":
        code = prepare(args)
        # Leave without the interpreter's shutdown, which joins any thread a streaming dataset left behind: the mini
        # run's step 1 printed its last line and never exited (2026-10-27). Every file is closed by now.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
    items = eval_items(codemem=args.codemem)
    index = LeakIndex(items)
    rec = {**index.record(), "controls": controls(index, items, {"own_code": own_code(), "stdlib": stdlib_code()})}
    out = ROOT / args.json
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"what": "A64's leak index: 13-grams of every evaluation item, with its controls",
                               **rec}, indent=1) + "\n")
    c = rec["controls"]
    clean = "; ".join(f"{k} {v['flagged']} of {v['files']} flagged" for k, v in c["clean"].items())
    say(f"{rec['items']} items, {rec['grams']} grams, {rec['short_items']} too short to catch; {clean}; planted items "
        f"caught {c['planted_caught']} of {c['planted']}; wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
