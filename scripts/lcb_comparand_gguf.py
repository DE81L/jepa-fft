#!/usr/bin/env python3
"""The ladder's comparands as GGUFs: each model at q8_0, from its hub snapshot at a pinned revision, for
`scripts/lcb_v6.py`'s own serving and read path (the night plans of 2026-11-27 and 2026-11-28, jepa-second; the
registration is `docs/plan/lcb-comparands.md`).

Why a GGUF and not the HF path: the registration's confound clause. Our row decodes on llama.cpp q8_0, so a
comparand on the same runtime at the same precision leaves the drafter as the one difference (DSpark is
MiniCPM's; the comparand runs plain, and the pair's clause says so).

The pin is the model's hub sha (`RUNGS`), and the converter is the Dory fork's own (`scripts/gguf_convert.py`, as
`minicpm_gguf.py` runs it). The written GGUF is checked usable and named by sha256 in the artefact, so the row cites
frozen bytes. Nothing here downloads UNLESS `--fetch` is given, and then only the files of the rung's manifest,
each checked by byte count and sha256: what the converter reads (`CONVERT_READS`), and no more. The first rung
came from the laptop's cache, which holds the weights and the tokenizer and not the repository's other files; a
request for the whole snapshot stopped its first run on those (20261128-102200-18e5). The laptop's cache holds
neither of the next two rungs, so their step is `--rung NAME --fetch`: a snapshot directory under `runs/`, every
file the hub served at the pinned revision, verified against the sha256s read from the hub on 2026-12-02.

A rung with a `released` entry ships its own GGUF, and that file is what is served: fetched at the pinned revision of
the release, checked by byte count and sha256, read by its header, and never converted (the quantization then
differs from our row's, and the pair's clause says so). The first is Nanbeige4.3-3B (2026-12-09): 4.17B parameters,
whose q8_0 is 4.43 GB and would not sit on a 6 GB card beside a looped model's cache, where the release's Q4_K_M is
the footprint of our base's file.

    .venv/bin/python scripts/lcb_comparand_gguf.py --tools runs/dory                      # the first rung, from the cache
    .venv/bin/python scripts/lcb_comparand_gguf.py --rung granite-4.2-3b --fetch --tools runs/dory
    .venv/bin/python scripts/lcb_comparand_gguf.py --rung nanbeige43-3b --fetch --tools runs/dory        # a release's own GGUF
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

MODEL = "Qwen/Qwen2.5-Coder-3B-Instruct"
REVISION = "488639f1ff808d1d3d0ba301aef8c11461451ec5"   # the hub's sha, read 2026-11-27; lastModified 2025-01-12
QUANT = "q8_0"
# What the fork's converter reads from a snapshot: the model's description, the weights it names, and the
# tokenizer. A cache fetched for another purpose may hold these and not the repository's other files -- the
# laptop's, from the base search, lacks .gitattributes, LICENSE and README.md -- and snapshot_download insists on
# the whole snapshot unless asked for less: the comparand's first run stopped on exactly those three
# (20261128-102200-18e5, in 0.8 s), with the weights there.
CONVERT_READS = ("config.json", "generation_config.json", "model.safetensors.index.json", "*.safetensors",
                 "pytorch_model.bin.index.json", "pytorch_model.bin", "pytorch_model-*.bin", "tokenizer.json",
                 "tokenizer.model", "tokenizer_config.json", "special_tokens_map.json", "vocab.json", "vocab.txt",
                 "merges.txt", "added_tokens.json", "preprocessor_config.json", "chat_template.jinja")

# The ladder's rungs: the hub's sha of each (its head on the day read), when the hub last changed it, what the job
# may say of its licence, and -- for the rungs the laptop's cache does not hold -- every file the converter reads,
# with the byte count and sha256 the hub served at that revision (read 2026-12-02). The manifest is what `--fetch`
# downloads: no id and no hash is retyped in a config.
RUNGS = {
    "qwen25-coder-3b": {
        "model": MODEL, "revision": REVISION, "hub_last_modified": "2025-01-12T02:04:23Z",
        "gguf": "runs/qwen25-coder-3b-gguf/qwen25-coder-3b-q8_0.gguf",
        "record": "docs/log/frontier/lcb-comparand-qwen25-coder3b-gguf-convert.json",
        "licence": "Qwen2.5-Coder-3B-Instruct's licence (decision 80): internal board only; never on the endpoint",
        "snapshot": "", "files": {},
    },
    "granite-4.2-3b": {
        "model": "ibm-granite/granite-4.2-3b",
        "revision": "4e9c275e232f10211ec88644d106a1f6a1b60e06",     # read 2026-11-28, the hub's head on 2026-12-02
        "hub_last_modified": "2026-10-20T20:44:28Z",
        "gguf": "runs/granite-4-2-3b-gguf/granite-4.2-3b-q8_0.gguf",
        "record": "docs/log/frontier/lcb-comparand-granite42-3b-gguf-convert.json",
        "licence": ("ibm-granite/granite-4.2-3b is Apache-2.0: nothing in its licence keeps this row internal, and "
                    "where its word may travel is the registration's (docs/plan/lcb-comparands.md)"),
        "snapshot": "runs/comparand-snapshots/ibm-granite--granite-4.2-3b",
        "files": {
            "chat_template.jinja": (9013, "f0ba43f79b3cabca5e5a7584c77aec92f49feae45cdf7779c87d9fc54cd90258"),
            "config.json": (905, "e4f44b9c6924a283f1d1d36057a89f1a04404bf1561fc2c0b64cf98180e72915"),
            "generation_config.json": (207, "1b9baf0a7959d31d7fb58ff6b506c27d09a73d395cadccc7e6dd1d4b7e43fd9d"),
            "merges.txt": (916646, "b6fe424e334903f7fb84d3a106d9730455f4744b9fe3c21ee136d97a00e72502"),
            "model-00001-of-00002.safetensors": (5358533712,
                                                 "db39eb2776b5404dbfd0696cf7fe5ec671f0dad0e0918c62c5aea9e2eb5825d7"),
            "model-00002-of-00002.safetensors": (1960983408,
                                                 "8fba6ea17551d5d129eac519dbd70237139221c7fd0b89623ef54d9711062505"),
            "model.safetensors.index.json": (29893, "e030cfbb2b2dbe4489a522c5d65e73b63c69dc50b4fd23195e1e7b3227247d48"),
            "special_tokens_map.json": (563, "e9435fefd6d838fd9fcbbc44b97a8e3ff322be7f6dfb7e4fd2468586574bb52b"),
            "tokenizer.json": (7153414, "883975314d58743726347caaf2c32ac89afd5ad57222cffbc4f052f2ab27b2d7"),
            "tokenizer_config.json": (17677, "2007f26df166ed10a2d6fa881c1c8f3cdd151e451469f59b274897f14449835f"),
            "vocab.json": (1612694, "a1be0c1e0a89b5bacda6af6f8b63df09668cb8d1f656229ee9123140c9507810"),
        },
    },
    "lfm25-2.6b": {
        "model": "LiquidAI/LFM2.5-2.6B",
        "revision": "7141b56cd4650af95c7c7b86983443aed050c96a",     # read 2026-11-28, the hub's head on 2026-12-02
        "hub_last_modified": "2026-11-03T06:56:42Z",
        "gguf": "runs/lfm25-2.6b-gguf/lfm25-2.6b-q8_0.gguf",
        "record": "docs/log/frontier/lcb-comparand-lfm25-26b-gguf-convert.json",
        "licence": ("LiquidAI/LFM2.5-2.6B is under the LFM Open License v1.0 (lfm1.0): free for non-commercial and "
                    "research use, and licensed for commercial use only under 10 million dollars of annual revenue; "
                    "no clause of it speaks to publishing a benchmark result. By the registration's rule a licence "
                    "that is not open to every use keeps the row internal: internal board only; never on the endpoint"),
        "snapshot": "runs/comparand-snapshots/LiquidAI--LFM2.5-2.6B",
        "files": {
            "LICENSE": (10574, "4d28ca14dedc0b3d0fcc2b3339f0e79931faa33874f3d24f522183a8fc70068c"),
            "chat_template.jinja": (5443, "ea663864491de7ade391839479860ca95541f892f72665c73251fbd4643b1bef"),
            "config.json": (1467, "480f63fa8e1efa534ae8b92774b3b53b8d6812d62a726e9ecfc866933662f273"),
            "generation_config.json": (327, "7366b93f26f8830e7a94441a3d2b9f344ceb9e1e31a808e0656df40720075874"),
            "model-00001-of-00002.safetensors": (5329406264,
                                                 "05be188e6570a7642b4690545ab22ebf4d0a6068775dd776a452eebf738854cc"),
            "model-00002-of-00002.safetensors": (65021192,
                                                 "532f803a9e6f127adc124d977503b438d8cc9c18f96e0862bf6835e38867bca8"),
            "model.safetensors.index.json": (21425, "1be35d0d99dc56f68e6c5b306f7d4d99b6da97d1ab41ee753832bf1495655c4a"),
            "tokenizer.json": (17905598, "695be7802a0e4b8a81048f0ff5ebb7fc811a0ba5a6be63dbb24deb5a81096f41"),
            "tokenizer_config.json": (363, "11f1de897317b489dd09199284528382eeb17f566398b16e2039bb2266d26b09"),
        },
    },
    "nanbeige43-3b": {
        # the first rung served from a GGUF the release itself ships (2026-12-09): no converter runs
        "model": "Nanbeige/Nanbeige4.3-3B-GGUF",
        "revision": "fe50591c889c2beeb957f0bc39a9bec23783846f",     # read 2026-12-09, the hub's head that day
        "hub_last_modified": "2026-12-09T08:27:21Z",
        "gguf": "runs/nanbeige43-3b-gguf/Nanbeige4.3-3B-Q4_K_M.gguf",
        "record": "docs/log/frontier/lcb-comparand-nanbeige43-3b-gguf-fetch.json",
        "licence": ("Nanbeige/Nanbeige4.3-3B is Apache-2.0: nothing in its licence keeps this row internal; where "
                    "its word may travel is the registration's (docs/plan/lcb-comparands.md)"),
        "snapshot": "",
        "files": {"Nanbeige4.3-3B-Q4_K_M.gguf": (2793675360,
                                                 "13e6af49c47760a4f05cb438ca6d0828ff351f937e9f3fd78ae87a54b23c67d8")},
        "released": {
            "quant": "Q4_K_M", "arch": "nanbeige",
            "weights": "Nanbeige/Nanbeige4.3-3B",
            "weights_revision": "e46ac262e4e8baad8ac4c34ea96e49ab4d3a81de",   # lastModified 2026-12-09T08:48:33Z
            # the file's own header, read on 2026-12-09: the loop doubles the cache, which sets the slot's context
            "header": {"block_count": 22, "num_loops": 2, "head_count_kv": 8, "key_length": 128, "context_length": 524288},
            # read at that pin on 2026-12-09 and never fetched: the card, the config and the template it holds
            "read": {"README.md": (24758, "6712a7e399215c6cb7de89a2a99ff549977b34430d95bf57923be50bec642cbd"),
                     "config.json": (1064, "0c43f9fa11615f888efae623b1dc574aac5d741ae8ebe73e8449e26cf03783b3"),
                     "tokenizer_config.json":
                         (11033, "91f4aec9f1fafb9924659bc3d843130bd3b092418327f31a998156aa07aa44b7")},
        },
    },
}


def say(message: str) -> None:
    print(f"[comparand-gguf] {message}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    """The parser by name, so a job config's argv runs through it in a test. The rung fills what is not given."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rung", default="qwen25-coder-3b", choices=sorted(RUNGS))
    ap.add_argument("--model", default=None)
    ap.add_argument("--revision", default=None,
                    help="the pinned hub sha; the cache or the fetched snapshot must hold exactly it")
    ap.add_argument("--snapshot-dir", default="", help="where --fetch puts the rung's files (the rung's own by default)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--json", default=None)
    ap.add_argument("--tools", default="runs/dory", help="the Dory fork's tools directory (its converter)")
    ap.add_argument("--fetch", action="store_true",
                    help="download the rung's manifest files at the pinned revision into --snapshot-dir, each checked "
                         "by byte count and sha256; without it the first rung's cache is read and nothing downloads")
    ap.add_argument("--dry-run", action="store_true", help="print the command and stop")
    return ap


def resolve(args):
    """The rung's facts under the arguments: an explicit argument wins, and the rung fills the rest."""
    rung = RUNGS[args.rung]
    for name in ("model", "revision", "gguf", "record", "snapshot"):
        arg = "out" if name == "gguf" else "json" if name == "record" else "snapshot_dir" if name == "snapshot" else name
        if getattr(args, arg) is None or getattr(args, arg) == "":
            setattr(args, arg, rung[name])
    return rung


def hub_url(model: str, revision: str, name: str) -> str:
    return f"https://huggingface.co/{model}/resolve/{revision}/{name}"


def convert_cmd(p: dict, snapshot: Path, out: Path, python: str) -> list[str]:
    """The fork's converter on the snapshot, to q8_0, as `minicpm_gguf.py` runs it for MiniCPM."""
    import minicpm_gguf as M
    return [*M.converter(p, python), str(snapshot), "--outfile", str(out), "--outtype", QUANT]


def digest_file(path: Path) -> str:
    """A file's sha256, read in blocks (the weights are gigabytes)."""
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def file_checks(dest: Path, want_bytes: int, want_sha256: str) -> bool:
    return dest.is_file() and dest.stat().st_size == want_bytes and digest_file(dest) == want_sha256


def fetch_file(url: str, dest: Path, want_bytes: int, want_sha256: str) -> dict:
    """One file of the manifest, as the harness's own `--mode fetch` takes a part: a file that is there and checks is
    kept; else it is downloaded to a `.part`, checked by byte count and sha256, and renamed only when both hold."""
    if file_checks(dest, want_bytes, want_sha256):
        return {"sha256": want_sha256, "bytes": want_bytes, "kept": True, "seconds": 0.0}
    part = dest.with_name(dest.name + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    say(f"fetching {dest.name} ({want_bytes / 1e9:.2f} GB) ...")
    with urllib.request.urlopen(url, timeout=600) as r, open(part, "wb") as out:
        done = 0
        while chunk := r.read(1 << 20):
            out.write(chunk)
            done += len(chunk)
            if done % (500 << 20) < (1 << 20):
                say(f"  {done / 1e9:.2f} GB, {done / max(time.monotonic() - t0, 1e-9) / 1e6:.0f} MB/s")
    got_sha, got_bytes = digest_file(part), part.stat().st_size
    if (got_sha, got_bytes) != (want_sha256, want_bytes):
        part.unlink(missing_ok=True)
        raise SystemExit(f"{dest.name}: what the hub served does not hold the manifest (sha256 {got_sha[:12]}..., "
                         f"{got_bytes} bytes; want {want_sha256[:12]}..., {want_bytes}): nothing is converted")
    part.rename(dest)
    seconds = round(time.monotonic() - t0, 1)
    say(f"  {dest.name}: verified ({got_bytes / 1e9:.2f} GB in {seconds:.0f} s)")
    return {"sha256": got_sha, "bytes": got_bytes, "kept": False, "seconds": seconds}


def fetch_snapshot(rung: dict, snapshot: Path, *, allow_download: bool, fetch_one=fetch_file) -> dict:
    """Every file of the rung's manifest at the pinned revision, in `snapshot`, each checked by byte count and
    sha256: a file that is there and checks is kept, always. With `allow_download` what is lacking is downloaded;
    without it a file that is lacking or does not check stops the step. A rung with no manifest (the first: its
    snapshot is the laptop's cache) is refused: nothing is fetched that is not listed."""
    if not rung["files"]:
        raise SystemExit(f"{rung['model']}: this rung has no manifest, so nothing is listed to fetch -- it is read "
                         f"from the laptop's cache at revision {rung['revision']}")
    got = {}
    for name, (want_bytes, want_sha256) in rung["files"].items():
        dest = snapshot / name
        if not file_checks(dest, want_bytes, want_sha256) and not allow_download:
            raise SystemExit(f"{dest} is lacking or does not check against the manifest, and this step was not told to "
                             f"fetch (--fetch)")
        got[name] = fetch_one(hub_url(rung["model"], rung["revision"], name), dest, want_bytes, want_sha256)
    return got


def cached_snapshot(model: str, revision: str):
    """The laptop's own copy of the model at the pinned revision, or a stop: this step never downloads. It asks
    the cache only for the files the converter reads (`CONVERT_READS`): the laptop's cache, fetched for the base
    search, holds the weights and the tokenizer and not the repository's other files, and a request for the whole
    snapshot stopped on those (20261128-102200-18e5)."""
    from huggingface_hub import snapshot_download
    try:
        return Path(snapshot_download(model, revision=revision, local_files_only=True,
                                      allow_patterns=list(CONVERT_READS)))
    except Exception as exc:
        raise SystemExit(f"the cache does not hold what the converter reads of {model} at {revision} ({exc!r}); "
                         f"this step never downloads -- bring the snapshot to the laptop at that revision, or pin "
                         f"the one it holds")


def snapshot_has_what_the_converter_reads(snapshot: Path) -> str | None:
    """None when the snapshot holds a model the fork's converter can read: `config.json`; the weights it names
    (a shard index and every shard in it, or the one-file weights); and a tokenizer (`tokenizer.json`, or a
    SentencePiece model, or a vocab with its merges). Else the first thing lacking, by name -- so a cache that is
    missing a shard says the shard, and not an error from inside the converter."""
    if not (snapshot / "config.json").is_file():
        return "config.json"
    index = snapshot / "model.safetensors.index.json"
    if index.is_file():
        shards = sorted(set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()))
        lacking = [shard for shard in shards if not (snapshot / shard).is_file()]
        if lacking:
            return f"its weight shard {lacking[0]}"
    elif (not list(snapshot.glob("*.safetensors")) and not (snapshot / "pytorch_model.bin").is_file()
          and not list(snapshot.glob("pytorch_model-*.bin"))):
        return "the weights: no safetensors shard and no pytorch_model file"
    tokenizer = ((snapshot / "tokenizer.json").is_file() or (snapshot / "tokenizer.model").is_file()
                 or ((snapshot / "vocab.json").is_file() and (snapshot / "merges.txt").is_file()))
    if not tokenizer:
        return "the tokenizer: no tokenizer.json, no tokenizer.model, no vocab.json with merges.txt"
    return None


def existing_is_recorded(out: Path, record_path: Path, gguf: str, revision: str, sha256_of) -> bool:
    """An existing GGUF is kept only when the convert record names it -- this file, this revision -- and the
    file's sha256 is the record's (the cold read's condition 7). A GGUF truncated by an interrupted convert has
    the magic and more than 100 MB, so `usable_gguf` alone would keep it on every resubmission, and the smoke
    would fail to load it until someone deleted it by hand."""
    if not out.exists() or not record_path.exists():
        return False
    try:
        rec = json.loads(record_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not str(rec.get("gguf", "")).endswith(gguf) or rec.get("revision") != revision or not rec.get("sha256"):
        return False
    return sha256_of(out) == rec["sha256"]


def fork_tree_head(src) -> str | None:
    """The HEAD of the fork's source tree on the machine that converts. The pin the tools were built from is a
    constant; whether this tree is at it is a fact to write, not to assume (the cold read's condition 8)."""
    try:
        got = subprocess.run(["git", "-C", str(src), "rev-parse", "HEAD"], capture_output=True, text=True,
                             timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    head = got.stdout.strip()
    return head if got.returncode == 0 and head else None


GGUF_VALUE_FMT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
GGUF_STRING, GGUF_ARRAY = 8, 9


def _gguf_string(buf: bytes, pos: int) -> tuple[str, int]:
    """A GGUF string at `pos`: its uint64 length and its bytes. `IndexError` when it runs past what is read."""
    if pos + 8 > len(buf):
        raise IndexError
    n, = struct.unpack_from("<Q", buf, pos)
    if pos + 8 + n > len(buf):
        raise IndexError
    return buf[pos + 8:pos + 8 + n].decode("utf-8", "replace"), pos + 8 + n


def _gguf_number(buf: bytes, pos: int, fmt: str) -> tuple[object, int]:
    if pos + struct.calcsize(fmt) > len(buf):
        raise IndexError
    value, = struct.unpack_from(fmt, buf, pos)
    return value, pos + struct.calcsize(fmt)


def gguf_header(path: Path) -> dict:
    """A GGUF's metadata as the file holds it: every key-value entry of the header, an array as its length and its
    element type. Read from the file's first bytes, a further 4 MB at a time, and never loading a tensor: the
    tokenizer's arrays are megabytes and are walked, not kept."""
    with open(path, "rb") as f:
        head = f.read(24)
        if len(head) < 24 or head[:4] != b"GGUF":
            raise ValueError(f"{path.name} is no GGUF header: {len(head)} bytes read, magic {head[:4]!r}")
        n_kv, = struct.unpack_from("<Q", head, 16)
        buf, pos, out = head, 24, {}
        while len(out) < n_kv:
            start = pos
            try:
                key, pos = _gguf_string(buf, pos)
                typ, pos = _gguf_number(buf, pos, "<I")
                if typ not in (GGUF_STRING, GGUF_ARRAY) and typ not in GGUF_VALUE_FMT:
                    raise ValueError(f"{path.name}: unknown gguf metadata type {typ}")
                if typ == GGUF_STRING:
                    value, pos = _gguf_string(buf, pos)
                elif typ == GGUF_ARRAY:
                    element, pos = _gguf_number(buf, pos, "<I")
                    count, pos = _gguf_number(buf, pos, "<Q")
                    if element == GGUF_STRING:
                        for _ in range(count):
                            _, pos = _gguf_string(buf, pos)
                    else:
                        width = struct.calcsize(GGUF_VALUE_FMT[element])
                        if pos + count * width > len(buf):
                            raise IndexError
                        pos += count * width
                    value = ("array", count, element)
                else:
                    value, pos = _gguf_number(buf, pos, GGUF_VALUE_FMT[typ])
                out[key] = value
            except IndexError:
                more = f.read(1 << 22)
                if not more:
                    raise ValueError(f"{path.name}: its header ends before its last entry") from None
                buf, pos = buf + more, start
    return out


def fork_head_of(tools: str) -> tuple[Path | None, str | None]:
    """The fork's source tree under `--tools` and its HEAD; (None, None) where no tools directory stands, so a record
    says it instead of stopping: a released GGUF needs no converter."""
    if not (ROOT / tools).is_dir():
        return None, None
    import minicpm_gguf as M
    src = M.fork_paths(tools)["src"]
    return src, fork_tree_head(src)


def fetch_released(args, rung: dict, fork_head=None) -> int:
    """A rung whose release ships its own GGUF: that one file is fetched at the pinned revision into the path the
    harness serves, checked by byte count and sha256, read by its header, and served as it came -- no converter runs,
    so the record names the release's quant and not the fork's. A file that is there and checks is kept, always;
    without `--fetch` one that is lacking stops the step. The header's architecture must be the one the rung
    registered, the one the server at its pin reads (`src/models/<arch>.cpp`): a file of another architecture is
    refused before anything is served."""
    import dory_llamacpp as D

    if len(rung["files"]) != 1:
        raise SystemExit("a released rung lists one file, its GGUF")
    (name, (want_bytes, want_sha256)), = rung["files"].items()
    out = ROOT / args.out
    url = hub_url(args.model, args.revision, name)
    if args.dry_run:
        say(f"fetch {url} -> {out} (the release's own GGUF, {rung['released']['quant']}; nothing is converted)")
        return 0
    if not file_checks(out, want_bytes, want_sha256) and not args.fetch:
        raise SystemExit(f"{out} is lacking or does not check against the manifest, and this step was not told to "
                         f"fetch (--fetch)")
    out.parent.mkdir(parents=True, exist_ok=True)
    got = fetch_file(url, out, want_bytes, want_sha256)
    header = gguf_header(out)
    arch = rung["released"]["arch"]
    if header.get("general.architecture") != arch:
        raise SystemExit(f"{out.name}: its header names the architecture {header.get('general.architecture')!r}, "
                         f"and the rung registered {arch!r}: nothing is served")
    src, head = (fork_head or fork_head_of)(args.tools)
    record = {
        "what": f"{rung['released']['weights']}'s own GGUF ({rung['released']['quant']}), fetched at its pinned "
                f"revision for the LCB comparand and served as the release shipped it: no converter ran "
                f"(docs/plan/lcb-comparands.md)",
        "model": args.model, "revision": args.revision, "hub_last_modified": rung["hub_last_modified"],
        "weights": rung["released"]["weights"], "weights_revision": rung["released"]["weights_revision"],
        "gguf": str(out), "quant": rung["released"]["quant"], "bytes": out.stat().st_size, "sha256": got["sha256"],
        "fetched": {name: got},
        "header": {k: v for k, v in header.items() if k.startswith("general.") or k.startswith(arch + ".")},
        "fork_revision_pinned": D.REVISION, "fork_tree_head": head,
        "fork_tree_at_pin": (head == D.REVISION) if head else None,
        "licence": rung["licence"],
    }
    json_path = ROOT / args.json
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    say(f"{out.name}: the release's {record['quant']}, {record['bytes'] / 1e9:.2f} GB, sha256 "
        f"{record['sha256'][:12]}...; architecture {arch}, nothing converted; the fork's tree at "
        f"{(head or 'an unreadable HEAD')[:12]} against pin {D.REVISION[:12]}; wrote {args.json}")
    return 0


def convert(args) -> int:
    rung = resolve(args)
    if "released" in rung:
        return fetch_released(args, rung)
    import dory_llamacpp as D
    import minicpm_gguf as M

    p = M.fork_paths(args.tools)
    out = ROOT / args.out
    python = sys.executable
    fetched: dict = {}
    if rung["files"]:
        # the rung's own files, each checked against the manifest always; downloaded where this step may (--fetch)
        snapshot = ROOT / args.snapshot_dir
        fetched = fetch_snapshot(rung, snapshot, allow_download=args.fetch)
    else:
        if args.fetch:
            fetch_snapshot(rung, ROOT / args.snapshot_dir, allow_download=True)     # refuses: nothing is listed
        snapshot = cached_snapshot(args.model, args.revision)
    lacking = snapshot_has_what_the_converter_reads(snapshot)
    if lacking:
        raise SystemExit(f"the snapshot {snapshot} lacks {lacking}: the convert never downloads what is not listed "
                         f"-- fetch the rung with --fetch at revision {args.revision}")
    cmd = convert_cmd(p, snapshot, out, python)
    if args.dry_run:
        say(" ".join(cmd))
        return 0
    json_path = ROOT / args.json
    if out.exists() and M.usable_gguf(out) and existing_is_recorded(out, json_path, args.out, args.revision,
                                                                     D.sha256_file):
        say(f"{out.name} exists and its record names its sha256; kept")
    else:
        if out.exists():
            say(f"{out.name} exists and no record names its sha256 (an interrupted convert?): written again")
        out.parent.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "PYTHONPATH": str(p["src"] / "gguf-py") + os.pathsep + os.environ.get("PYTHONPATH", "")}
        say(" ".join(cmd))
        subprocess.run(cmd, check=True, env=env, cwd=str(p["src"]))
    if not M.usable_gguf(out):
        raise SystemExit(f"{out} is no usable GGUF after the convert")
    head = fork_tree_head(p["src"])
    record = {
        "what": f"{args.model} converted to GGUF q8_0 with the Dory fork's converter, for the LCB comparand "
                f"(docs/plan/lcb-comparands.md)",
        "model": args.model, "revision": args.revision, "hub_last_modified": rung["hub_last_modified"],
        "snapshot": str(snapshot), "snapshot_fetched": bool(fetched),
        "snapshot_files": {name: {"sha256": got["sha256"], "bytes": got["bytes"]} for name, got in fetched.items()},
        "gguf": str(out), "quant": QUANT, "bytes": out.stat().st_size,
        "sha256": D.sha256_file(out),
        "fork_revision_pinned": D.REVISION, "fork_tree_head": head,
        "fork_tree_at_pin": (head == D.REVISION) if head else None,
        "licence": rung["licence"],
    }
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    say(f"{out.name}: {record['bytes'] / 1e9:.2f} GB, sha256 {record['sha256'][:12]}...; the fork's tree at "
        f"{(head or 'an unreadable HEAD')[:12]} against pin {D.REVISION[:12]}; wrote {args.json}")
    return 0


def main(argv=None) -> int:
    return convert(build_parser().parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
