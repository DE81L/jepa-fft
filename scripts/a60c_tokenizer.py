#!/usr/bin/env python3
"""A60c, stage 1: the English tokenizer, and the data every A60c stage reads.

The contract is the pre-registration in docs/plan/endgame.md, "A60c, pre-registered 2026-10-11"
(decision 51, row A60). This stage trains the pilot's tokenizer:
- byte-level BPE with 32,768 ids, trained with the `tokenizers` library;
- on FineWeb-Edu sample-10BT text from rows after the first 10,600, so that A60a1's rows stay out;
- with the end-of-text token and the chat markers as special tokens.
It then reports bytes per token on held-out English and on FLORES-200 Russian, Chinese and Arabic,
with no bar, beside the reference models' own tokenizers on the same text.

The data functions here are shared by `a60c_pretrain.py` and `a60c_refs.py`:
- `heldout_fineweb` reproduces A60a1's FineWeb-Edu held-out half on this machine with the census's
  own fetch, dedup, cap and split (`scripts/a60_vocab_census.py`, imported, not copied). It asserts
  that the documents, characters, bytes and digest are the ones docs/log/a60a1.json recorded, so
  every A60c number is read on exactly those 5,370 documents.
- `training_rows` streams sample-10BT with `datasets` at a pinned revision. The stream's first
  10,600 rows are read only to check that its order is the one the census read through the rows
  API: their ids must equal the census's, in order. Without that check, "row index" would mean
  two different things on the two paths. Every row it hands on has a row index of at least
  10,600, an id outside the held-out half and a text that is not a held-out text (FineWeb-Edu can
  repeat a text under another id; such rows are dropped and counted).

The tokenizer's training text is a seeded half of those rows (a sha256 of seed and row id), read
until about 1 GB. It is cached as it streams in runs/a60c/tokenizer_text.jsonl, so a run that dies
resumes the stream where it stopped. The BPE itself trains in memory in minutes.

Outputs: runs/a60c/tokenizer.json (the tokenizer, kept on the machine) and
docs/log/a60c-tokenizer.json (the report). The pure parts (fingerprint check, alignment, filter,
seeded sample) need nothing beyond numpy; `datasets` and `tokenizers` are imported where used.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import a60_vocab_census as census  # noqa: E402  the census's fetch, dedup, cap, split and FLORES reader

DATASET = "HuggingFaceFW/fineweb-edu"
DATASET_CONFIG = "sample-10BT"
# The dataset's commit on 2026-10-11. Its sample/10BT/*.parquet files are byte for byte the ones
# behind the datasets-server rows API the census read (refs/convert/parquet holds the same LFS
# objects), so one row order serves both paths; `aligned_stream` checks it on every run.
DATASET_REVISION = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
FIRST_TRAIN_ROW = 10_600  # A60a1 read rows 0..10,599; training starts after them
VOCAB_SIZE = 32_768
EOT, IM_START, IM_END = "<|endoftext|>", "<|im_start|>", "<|im_end|>"
SPECIALS = (EOT, IM_START, IM_END)  # ids 0, 1, 2
FLORES = {"flores_eng": "eng_Latn", "flores_rus": "rus_Cyrl", "flores_zho": "zho_Hans", "flores_arb": "arb_Arab"}
HELDOUT_FIELDS = ("n_docs", "n_chars", "n_bytes", "docs_sha256")
MB = 1_000_000

_T0 = time.time()


def say(msg: str) -> None:
    print(f"[a60c-tok {time.time() - _T0:6.0f}s] {msg}", flush=True)


def resolve(p: str | Path) -> Path:
    path = Path(p)
    return path if path.is_absolute() else ROOT / path


def sha256_file(path: Path) -> str:
    return census.sha256_file(path)


def write_json(path: Path, obj: dict) -> None:
    """Write through a temporary file, so a reader never sees half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


# ---- the held-out half ------------------------------------------------------------------------


class HeldOutMismatch(AssertionError):
    """The held-out set reproduced here is not A60a1's."""


class StreamMisaligned(AssertionError):
    """The stream's row order differs from the census's, so its row indices cannot be trusted."""


@dataclass(frozen=True)
class HeldOutSet:
    docs: list  # census.Doc, A60a1's FineWeb-Edu held-out half, in the census's order
    fingerprint: dict  # census.fingerprint(docs)
    ids: frozenset
    text_hashes: frozenset
    census_ids: tuple  # the id of every row the census read, rows 0..n-1, for the alignment check


def a60a1_reference(path: Path) -> dict:
    """What A60a1 recorded about its FineWeb-Edu rows: the held-out fingerprint, the rows read, the seed and the cap."""
    res = json.loads(path.read_text(encoding="utf-8"))
    src = res["inputs"]["sources"]["fineweb_edu"]
    return {"heldout": {k: src["heldout"][k] for k in HELDOUT_FIELDS}, "rows_read": int(src["rows_read"]),
            "seed": int(res["inputs"]["seed"]), "cap_bytes": int(res["inputs"]["cap_bytes"]),
            "flores_archive_sha256": res["inputs"].get("flores_archive_sha256")}


def check_fingerprint(fp: Mapping, ref: Mapping) -> None:
    """Raise unless the reproduced held-out set has A60a1's documents, characters, bytes and digest."""
    bad = {k: (fp.get(k), ref.get(k)) for k in HELDOUT_FIELDS if fp.get(k) != ref.get(k)}
    if bad:
        raise HeldOutMismatch("the FineWeb-Edu held-out half reproduced here differs from A60a1's "
                              + "; ".join(f"{k}: here {a!r}, A60a1 {b!r}" for k, (a, b) in bad.items()))


def heldout_from_rows(rows: Sequence[Mapping], ref: Mapping) -> HeldOutSet:
    """Rebuild the held-out half from the census's cached rows, exactly as the census built it, and check it."""
    if len(rows) < FIRST_TRAIN_ROW or ref["rows_read"] != FIRST_TRAIN_ROW:
        raise HeldOutMismatch(f"A60a1 read {ref['rows_read']:,} rows and {len(rows):,} are cached here; "
                              f"both must be {FIRST_TRAIN_ROW:,}, the row training starts after")
    docs, _ = census.fineweb_docs(rows[:FIRST_TRAIN_ROW])
    docs, _ = census.dedupe(docs)
    # FineWeb-Edu's cap is a prefix of its rows (seed None), as in the census's own run.
    capped = census.cap_docs(docs, ref["cap_bytes"], None, "fineweb_edu")
    held = census.split_docs("fineweb_edu", capped, ref["seed"])["heldout"]
    fp = census.fingerprint(held)
    check_fingerprint(fp, ref["heldout"])
    return HeldOutSet(docs=held, fingerprint=fp, ids=frozenset(d.id for d in held),
                      text_hashes=frozenset(census.text_hash(d.text) for d in held),
                      census_ids=tuple(r["id"] for r in rows[:FIRST_TRAIN_ROW]))


def heldout_fineweb(data_dir: Path, a60a1_json: Path, *, page: int = 100, pause: float = 0.5) -> HeldOutSet:
    """A60a1's FineWeb-Edu held-out half, fetched (or read from the cache) with the census's own fetch.

    The cache is the census's, data/a60/fineweb_edu.jsonl: the first job on a machine fills it
    through the rows API (a few minutes), and every later stage reads it.
    """
    ref = a60a1_reference(a60a1_json)
    rows = census.fetch_fineweb(data_dir / "fineweb_edu.jsonl", ref["cap_bytes"], page, pause)
    held = heldout_from_rows(rows, ref)
    say(f"held-out: A60a1's FineWeb-Edu half reproduced, {held.fingerprint['n_docs']:,} documents, "
        f"{held.fingerprint['n_chars']:,} characters, digest {held.fingerprint['docs_sha256'][:12]} (asserted)")
    return held


# ---- the training stream ------------------------------------------------------------------------


def aligned_stream(rows: Iterable[Mapping], census_ids: Sequence[str], start: int = FIRST_TRAIN_ROW
                   ) -> Iterator[tuple[int, str, str]]:
    """Number the stream's rows from 0, check the first ones against the census's ids, and yield (index, id, text) from `start` on.

    The check covers every row before `start`, so no row the census numbered differently can slip
    past the exclusion.
    """
    if len(census_ids) < start:
        raise ValueError(f"the census's ids cover {len(census_ids):,} rows; the check needs all {start:,} before training")
    n_check = len(census_ids)
    for idx, row in enumerate(rows):
        if idx < n_check and row["id"] != census_ids[idx]:
            raise StreamMisaligned(f"stream row {idx} has id {row['id']!r}; the census read {census_ids[idx]!r} there")
        if idx < start:
            continue
        yield idx, row["id"], row["text"]


def new_stats() -> dict:
    return {"rows_seen": 0, "rows_kept": 0, "dropped_heldout_id": 0, "dropped_heldout_text": 0, "dropped_empty": 0,
            "min_row_idx": None, "max_row_idx": None}


def clean_rows(numbered: Iterable[tuple[int, str, str]], heldout: HeldOutSet, stats: dict
               ) -> Iterator[tuple[int, str, str]]:
    """Pass on only rows that may be trained on, counting what is dropped in `stats`.

    A row index below 10,600 is an error, not a drop: `aligned_stream` should never yield one.
    """
    for idx, rid, text in numbered:
        if idx < FIRST_TRAIN_ROW:
            raise AssertionError(f"row {idx} is one of A60a1's first {FIRST_TRAIN_ROW:,} rows and reached training")
        stats["rows_seen"] += 1
        stats["min_row_idx"] = idx if stats["min_row_idx"] is None else min(stats["min_row_idx"], idx)
        stats["max_row_idx"] = idx if stats["max_row_idx"] is None else max(stats["max_row_idx"], idx)
        if rid in heldout.ids:
            stats["dropped_heldout_id"] += 1
            continue
        if not text:
            stats["dropped_empty"] += 1
            continue
        if census.text_hash(text) in heldout.text_hashes:
            stats["dropped_heldout_text"] += 1
            continue
        stats["rows_kept"] += 1
        yield idx, rid, text


def hf_rows(revision: str = DATASET_REVISION, batch_size: int = 1000) -> Iterator[dict]:
    """sample-10BT's rows in file order, streamed with `datasets` (id and text only).

    Batched iteration, because row-by-row decoding is the slow part. Passing `columns=` to
    `load_dataset` hung on 2026-10-11 (datasets 5.0.1), so the other columns are read and dropped.
    """
    from datasets import load_dataset  # the laptop has it; the VPS does not need it

    ds = load_dataset(DATASET, name=DATASET_CONFIG, split="train", streaming=True, revision=revision)
    for batch in ds.iter(batch_size=batch_size):
        for rid, text in zip(batch["id"], batch["text"]):
            yield {"id": rid, "text": text}


def training_rows(heldout: HeldOutSet, stats: dict, *, rows: Iterable[Mapping] | None = None,
                  skip_through: int | None = None, revision: str = DATASET_REVISION) -> Iterator[tuple[int, str, str]]:
    """Rows that may be trained on, in stream order: aligned, past row 10,599, and clean of the held-out half.

    `skip_through` resumes a stream: rows up to that index pass the alignment check but are neither
    filtered nor counted again. `rows` replaces the network stream in tests.
    """
    numbered = aligned_stream(hf_rows(revision) if rows is None else rows, heldout.census_ids)
    if skip_through is not None:
        numbered = ((i, r, t) for i, r, t in numbered if i > skip_through)
    return clean_rows(numbered, heldout, stats)


# ---- the tokenizer's training text ----------------------------------------------------------------


def keep_for_tokenizer(seed: int, row_id: str, frac: float) -> bool:
    """A seeded sample by row id, independent of the order rows arrive in and of the machine."""
    h = hashlib.sha256(f"a60c-tok\x00{seed}\x00{row_id}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") < frac * 2.0 ** 64


def read_text_cache(path: Path) -> tuple[int, int, int | None]:
    """(rows, bytes, last row index) of the cached training text. A last line cut by a dead run is dropped."""
    if not path.is_file():
        return 0, 0, None
    n = total = 0
    last = None
    good = 0
    with path.open("rb") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                break
            if not line.endswith(b"\n"):
                break
            n += 1
            total += len(rec["text"].encode("utf-8"))
            last = rec["row_idx"]
            good += len(line)
    if good != path.stat().st_size:
        say(f"{path.name}: dropping a cut-off last line")
        with path.open("r+b") as f:
            f.truncate(good)
    return n, total, last


def collect_text(rows_from: Callable[[int | None], Iterable[tuple[int, str, str]]], path: Path, *, seed: int,
                 frac: float, max_bytes: int) -> dict:
    """Append the seeded sample of training rows to `path` until `max_bytes` of text; resume from what is there.

    `rows_from(skip_through)` returns the clean training rows after that index (None: from the start).
    """
    n, total, last = read_text_cache(path)
    if total >= max_bytes:
        say(f"tokenizer text: {n:,} rows, {total / MB:,.0f} MB cached; nothing to stream")
        return {"rows_kept": n, "bytes": total, "last_row_idx": last, "rows_scanned_this_run": 0}
    say(f"tokenizer text: {n:,} rows, {total / MB:,.0f} MB cached; streaming to {max_bytes / MB:,.0f} MB")
    path.parent.mkdir(parents=True, exist_ok=True)
    t0, scanned = time.time(), 0
    next_report = total + 50 * MB
    with path.open("a", encoding="utf-8") as f:
        for idx, rid, text in rows_from(last):
            scanned += 1
            if not keep_for_tokenizer(seed, rid, frac):
                continue
            f.write(json.dumps({"row_idx": idx, "id": rid, "text": text}, ensure_ascii=False) + "\n")
            n += 1
            total += len(text.encode("utf-8"))
            last = idx
            if total >= next_report:
                f.flush()
                say(f"[{total // MB}/{max_bytes // MB} MB] tokenizer text: {n:,} rows kept, row {idx:,}")
                next_report = total + 50 * MB
            if total >= max_bytes:
                break
    say(f"tokenizer text: {n:,} rows, {total / MB:,.0f} MB, through row {last:,} ({time.time() - t0:.0f} s)")
    return {"rows_kept": n, "bytes": total, "last_row_idx": last, "rows_scanned_this_run": scanned}


def iter_text_cache(path: Path, batch: int = 1000) -> Iterator[list[str]]:
    """The cached texts in batches, the form `train_from_iterator` takes fastest."""
    out: list[str] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            out.append(json.loads(line)["text"])
            if len(out) >= batch:
                yield out
                out = []
    if out:
        yield out


# ---- the tokenizer --------------------------------------------------------------------------------


def new_bpe():
    """An empty byte-level BPE: digits split one by one, then GPT-2's byte-level split.

    The digit split is SmolLM2's (the ceiling at this size), and numbers matter to the tasks this
    project serves. There is no normalizer, so decoding returns the exact bytes, which is what
    bits per byte needs.
    """
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Digits(individual_digits=True),
                                                 pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)])
    tok.decoder = decoders.ByteLevel()
    return tok


def train_bpe(batches: Iterable[Sequence[str]], vocab_size: int = VOCAB_SIZE, specials: Sequence[str] = SPECIALS,
              *, min_frequency: int = 2, length: int | None = None):
    """Train the BPE. Specials take ids 0..k-1, then the 256 byte symbols, then the merges, up to `vocab_size` in all."""
    from tokenizers import pre_tokenizers, trainers

    tok = new_bpe()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, min_frequency=min_frequency, show_progress=False,
                                  special_tokens=list(specials), initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(batches, trainer=trainer, length=length)
    return tok


def check_tokenizer(tok, vocab_size: int = VOCAB_SIZE, specials: Sequence[str] = SPECIALS) -> dict:
    """Assert the size, the special ids and the byte alphabet, and return them for the report."""
    size = tok.get_vocab_size(with_added_tokens=True)
    if size != vocab_size:
        raise AssertionError(f"the tokenizer has {size:,} ids, not {vocab_size:,}")
    ids = {s: tok.token_to_id(s) for s in specials}
    if [ids[s] for s in specials] != list(range(len(specials))):
        raise AssertionError(f"special ids are {ids}, not 0..{len(specials) - 1}")
    vocab = tok.get_vocab(with_added_tokens=False)
    missing = [c for c in census.byte_alphabet().values() if c not in vocab]
    if missing:
        raise AssertionError(f"{len(missing)} byte symbols are not in the vocabulary")
    if vocab_size > 65_536:
        raise AssertionError("ids must fit uint16, the shards' format")
    return {"vocab_size": size, "specials": ids, "n_merges": size - len(specials) - 256}


def encode_ids(tok, texts: Sequence[str]) -> list[list[int]]:
    encode = getattr(tok, "encode_batch_fast", tok.encode_batch)
    return [e.ids for e in encode(list(texts), add_special_tokens=False)]


def bytes_per_token(tok, texts: Sequence[str]) -> dict:
    ids = encode_ids(tok, texts)
    n_tok = sum(len(x) for x in ids)
    n_bytes = sum(len(t.encode("utf-8")) for t in texts)
    return {"n_docs": len(texts), "n_bytes": n_bytes, "n_tokens": n_tok, "bytes_per_token": n_bytes / n_tok}


def roundtrip_failures(tok, texts: Sequence[str]) -> int:
    """How many texts do not decode back to themselves. Bits per byte counts every byte only if this is 0."""
    ids = encode_ids(tok, texts)
    return sum(1 for t, x in zip(texts, ids) if tok.decode(x, skip_special_tokens=False) != t)


def flores_sets(data_dir: Path) -> tuple[dict[str, list[str]], str]:
    """FLORES-200 devtest sentences per set, with the census's fetch and reader, and the archive's sha256."""
    path = data_dir / "flores200_dataset.tar.gz"
    if not path.is_file():
        say("flores: fetching the FLORES-200 archive (about 25 MB)")
        census.download(census.FLORES_URL, path)
    docs = census.flores_devtest(path, list(FLORES.values()))
    return {name: [d.text for d in docs[lang]] for name, lang in FLORES.items()}, sha256_file(path)


# ---- the run ------------------------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seed", type=int, default=0, help="the seed of the tokenizer's text sample")
    ap.add_argument("--text-gb", type=float, default=1.0, help="training text, in GB (10^9 bytes of UTF-8)")
    ap.add_argument("--keep-frac", type=float, default=0.5, help="share of training rows the seeded sample keeps")
    ap.add_argument("--vocab-size", type=int, default=VOCAB_SIZE)
    ap.add_argument("--threads", type=int, default=8, help="tokenizers' threads (RAYON_NUM_THREADS)")
    ap.add_argument("--data-dir", default="data/a60", help="the census's cache: FineWeb-Edu rows, FLORES, tokenizer files")
    ap.add_argument("--run-dir", default="runs/a60c")
    ap.add_argument("--a60a1-json", default="docs/log/a60a1.json")
    ap.add_argument("--json", default="docs/log/a60c-tokenizer.json")
    ap.add_argument("--revision", default=DATASET_REVISION)
    ap.add_argument("--fineweb-page", type=int, default=100)
    ap.add_argument("--fetch-pause", type=float, default=0.5)
    ap.add_argument("--no-refs", action="store_true", help="skip the reference tokenizers (tests)")
    ap.add_argument("--retrain", action="store_true", help="train a new tokenizer even if runs/a60c/tokenizer.json exists")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    global _T0
    _T0 = time.time()
    args = parse_args(argv)
    os.environ.setdefault("RAYON_NUM_THREADS", str(args.threads))
    os.environ.setdefault("RAYON_RS_NUM_CPUS", str(args.threads))
    import tokenizers

    data_dir, run_dir = resolve(args.data_dir), resolve(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    held = heldout_fineweb(data_dir, resolve(args.a60a1_json), page=args.fineweb_page, pause=args.fetch_pause)
    stats = new_stats()

    def rows_from(skip_through):
        return training_rows(held, stats, skip_through=skip_through, revision=args.revision)

    text_path = run_dir / "tokenizer_text.jsonl"
    tok_path = run_dir / "tokenizer.json"
    max_bytes = int(args.text_gb * 1e9)
    t_train = time.time()
    if tok_path.is_file() and not args.retrain:
        # A resubmitted job keeps the tokenizer it trained: the shards and the pilot's checkpoint are
        # bound to its sha256, and nothing promises a retrained BPE would be byte-identical.
        tok = tokenizers.Tokenizer.from_file(str(tok_path))
        collected = {"reused": True}
        say(f"tokenizer: reusing {tok_path} (sha256 {sha256_file(tok_path)[:12]}); --retrain trains a new one")
    else:
        collected = collect_text(rows_from, text_path, seed=args.seed, frac=args.keep_frac, max_bytes=max_bytes)
        n_rows, _, _ = read_text_cache(text_path)
        say(f"training the BPE ({args.vocab_size:,} ids) on {n_rows:,} rows, {args.threads} threads")
        tok = train_bpe(iter_text_cache(text_path), args.vocab_size, SPECIALS, length=(n_rows + 999) // 1000)
        check_tokenizer(tok, args.vocab_size)
        tmp = tok_path.with_name(tok_path.name + ".part")
        tok.save(str(tmp))
        tmp.replace(tok_path)
    checks = check_tokenizer(tok, args.vocab_size)
    n_rows, n_bytes, last_row = read_text_cache(text_path)
    train_s = time.time() - t_train
    say(f"tokenizer: {checks['vocab_size']:,} ids, {checks['n_merges']:,} merges, in {train_s:.0f} s -> {tok_path}")

    texts = {"fineweb_edu_heldout": [d.text for d in held.docs]}
    flores, flores_sha = flores_sets(data_dir)
    texts.update(flores)
    ours = {name: bytes_per_token(tok, t) for name, t in texts.items()}
    roundtrip = {name: roundtrip_failures(tok, t) for name, t in texts.items()}
    for name, r in ours.items():
        say(f"bytes per token, {name}: {r['bytes_per_token']:.3f} ({r['n_tokens']:,} tokens, {r['n_docs']:,} docs);"
            f" round trip failures {roundtrip[name]}")
    refs: dict[str, dict] = {}
    if not args.no_refs:
        import a60c_refs  # the pinned reference models; imported here, after this module has loaded

        for name, spec in a60c_refs.REFS.items():
            try:
                path = census.hf_file("tokenizer.json", data_dir, repo=spec["repo"], rev=spec["revision"])
                rt = tokenizers.Tokenizer.from_file(str(path))
                refs[name] = {"repo": spec["repo"], "revision": spec["revision"],
                              "vocab_size": rt.get_vocab_size(with_added_tokens=True),
                              "sets": {n: bytes_per_token(rt, t) for n, t in texts.items()}}
            except Exception as e:  # a reference that will not load is recorded, not fatal: these are context
                refs[name] = {"repo": spec["repo"], "revision": spec["revision"], "error": repr(e)}
            say(f"reference tokenizer {name}: " + (", ".join(f"{n} {c['bytes_per_token']:.3f}" for n, c in refs[name]["sets"].items())
                                                     if "sets" in refs[name] else refs[name]["error"]))

    ref_a60a1 = a60a1_reference(resolve(args.a60a1_json))
    result = {
        "row": "A60c",
        "stage": "tokenizer",
        "preregistration": "docs/plan/endgame.md, 'A60c, pre-registered 2026-10-11'",
        "script": "scripts/a60c_tokenizer.py",
        "config": "configs/a60c-tokenizer.json",
        "written": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
        "runtime_s": round(time.time() - _T0, 1),
        "tokenizer": {"path": str(tok_path.relative_to(ROOT)) if tok_path.is_relative_to(ROOT) else str(tok_path),
                      "sha256": sha256_file(tok_path), **checks, "model": "BPE, byte-level",
                      "pre_tokenizer": "digits split one by one, then GPT-2's byte-level regex (no normalizer)",
                      "min_frequency": 2, "train_seconds": round(train_s, 1), "tokenizers_version": tokenizers.__version__},
        "training_text": {"dataset": DATASET, "config": DATASET_CONFIG, "revision": args.revision,
                          "first_row": FIRST_TRAIN_ROW, "seed": args.seed, "keep_frac": args.keep_frac,
                          "target_bytes": max_bytes, "rows": n_rows, "bytes": n_bytes, "last_row_idx": last_row,
                          "cache": str(text_path.relative_to(ROOT)) if text_path.is_relative_to(ROOT) else str(text_path),
                          "this_run": collected, "filter_this_run": stats,
                          "rule": "rows with index >= 10,600, id not held out, text not a held-out text; kept when "
                                  "sha256(seed, row id) falls under keep_frac"},
        "heldout": {"fineweb_edu": {**held.fingerprint, "matches_a60a1": True,
                                    "a60a1": ref_a60a1["heldout"]}},
        "bytes_per_token": {"ours": ours, "refs": refs,
                            "floor": {"bytes_per_token": 1.0, "what": "a byte tokenizer, one token a byte"},
                            "bar": "none, as pre-registered"},
        "roundtrip_failures": roundtrip,
        "flores": {"archive": census.FLORES_URL, "sha256": flores_sha,
                   "same_archive_as_a60a1": flores_sha == ref_a60a1["flores_archive_sha256"]},
        "choices": [
            "Pre-tokenizer: digits split one by one, then GPT-2's byte-level regex, as SmolLM2's tokenizer does; the "
            "pre-registration says byte-level BPE and is silent on digits.",
            "Special tokens: <|endoftext|> (0), <|im_start|> (1), <|im_end|> (2), the ChatML markers SmolLM2 and Qwen use.",
            "The training text: a seeded half of the rows after 10,599 (sha256 of seed and row id), read in stream "
            "order until about 1 GB; min_frequency 2.",
        ],
    }
    if any(roundtrip.values()):
        result["error"] = "some texts do not decode back to themselves; bits per byte would not count every byte"
    write_json(resolve(args.json), result)
    say(f"wrote {args.json}")
    return 1 if any(roundtrip.values()) else 0


def run_and_exit(main_fn: Callable[[], int]) -> None:
    """Run `main_fn` and leave without the C-level teardown, whatever way it ends.

    A stream `datasets` leaves half-read can deadlock `exit()`: pyarrow's thread pool waits, in a
    static destructor, for an IO thread parked in PyEval_RestoreThread after Python finalized
    (seen 2026-10-11 in the pre-tokenize smoke; gdb on the core showed ThreadPool::Shutdown under
    exit()). Under the relay a hung exit would hold the GPU slot until the 20-hour timeout, so a
    failure must leave the same way as a success. Every file is written through a temporary and
    closed before `main_fn` returns or raises.
    """
    import traceback

    try:
        code = main_fn()
    except SystemExit as e:
        if isinstance(e.code, int) or e.code is None:
            code = e.code or 0
        else:
            print(e.code, file=sys.stderr)
            code = 1
    except KeyboardInterrupt:
        code = 130
    except BaseException:  # noqa: BLE001  printed, then the same exit
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


if __name__ == "__main__":
    run_and_exit(main)
