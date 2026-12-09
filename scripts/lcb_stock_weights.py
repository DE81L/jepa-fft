#!/usr/bin/env python3
"""The stock weights, hashed before any decode of a reading that sets the product's path against itself (the null
job's cold read of 2026-12-02, condition 3).

`lcb_v6.py` checks a GGUF's magic and size, and `--gguf-record` cites a record's sha256 without hashing the file.
The wall's page promises that the stock weights' file hashes to the committed one, so this step does it, on the
machine that decodes:

- the q8_0 the server loads, by sha256 and byte count, against `docs/log/minicpm5-gguf-convert-board.json`;
- the drafter GGUF the server loads with it, against the drafter's own convert record
  (`docs/log/minicpm5-gguf-convert-spec.json`). That record pins the drafter's safetensors source too (it is
  `scripts/minicpm_gguf.py`'s `DRAFTER_SHA256`): the source is what the convert checked, and the GGUF is the file
  loaded, so it is the GGUF that is hashed here;
- the llama-server binary's sha256, WRITTEN beside them against the agent claim's runtime fingerprint
  (`docs/log/agent-claim-runtime.json`): a fact and not a bar, since a tree built again from one pin may hash
  otherwise.

A mismatch of either weights file stops the job, exit 1, before anything decodes. The record is written either
way, so a mismatch is a number with a script and an artefact like any other.

    .venv/bin/python scripts/lcb_stock_weights.py --tools runs/dory --json docs/log/frontier/lcb-null-draw-weights.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import dory_llamacpp as D

BOARD_RECORD = "docs/log/minicpm5-gguf-convert-board.json"
SPEC_RECORD = "docs/log/minicpm5-gguf-convert-spec.json"
RUNTIME_RECORD = "docs/log/agent-claim-runtime.json"
SERVER_KEY = "runs/dory/llama.cpp-dory/build/bin/llama-server"      # as the agent claim's fingerprint names it
GGUF = "runs/minicpm5-gguf/minicpm5-2b-q8_0.gguf"
DRAFTER_GGUF = "runs/minicpm5-gguf/minicpm5-2b-dspark-f16.gguf"


def say(message: str) -> None:
    print(f"[stock-weights] {message}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    """The parser by name, so a job config's argv runs through it in a test."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--gguf", default=GGUF)
    ap.add_argument("--draft", default=DRAFTER_GGUF)
    ap.add_argument("--tools", default="runs/dory", help="the Dory fork's tools directory (its built server)")
    ap.add_argument("--board-record", default=BOARD_RECORD)
    ap.add_argument("--spec-record", default=SPEC_RECORD)
    ap.add_argument("--runtime-record", default=RUNTIME_RECORD)
    ap.add_argument("--json", required=True)
    return ap


def load_record(path: Path, what: str) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SystemExit(f"{path} is no {what}: {exc}") from exc


def check_file(path: Path, want: dict) -> dict:
    """One file against a record's sha256 and byte count. A file that is not there is a mismatch that says so, and a
    mismatch writes the sha256 it found: the record is the evidence either way."""
    got = {"path": str(path), "expected_sha256": want.get("sha256"), "expected_bytes": want.get("bytes"),
           "sha256": None, "bytes": None}
    if not path.is_file():
        return {**got, "holds": False, "why": "the file is not there"}
    got["bytes"] = path.stat().st_size
    got["sha256"] = D.sha256_file(path)
    wrong = [name for name, differs in (("sha256", got["sha256"] != want.get("sha256")),
                                        ("bytes", want.get("bytes") is not None and got["bytes"] != want.get("bytes")))
             if differs]
    return {**got, "holds": not wrong, "why": None if not wrong else "another " + " and ".join(wrong)}


def server_fingerprint(server: Path, runtime: dict | None) -> dict:
    """The llama-server binary's sha256, a fact beside the bars: written with the agent claim's own for this binary,
    and whether they are the same (None when either is not there)."""
    got = {"path": str(server), "sha256": None, "agent_claim_sha256": None, "same_as_the_agent_claim": None}
    if server.is_file():
        got["sha256"] = D.sha256_file(server)
    got["agent_claim_sha256"] = ((runtime or {}).get("runtime_sha256") or {}).get(SERVER_KEY)
    if got["sha256"] and got["agent_claim_sha256"]:
        got["same_as_the_agent_claim"] = got["sha256"] == got["agent_claim_sha256"]
    return got


def check(args) -> int:
    board = load_record(ROOT / args.board_record, "convert record")
    spec = load_record(ROOT / args.spec_record, "convert record")
    runtime_path = ROOT / args.runtime_record
    runtime = load_record(runtime_path, "runtime record") if runtime_path.exists() else None
    q8 = check_file(ROOT / args.gguf, board["files"]["q8_0"])
    drafter = check_file(ROOT / args.draft, spec["files"]["dspark"])
    server = server_fingerprint(D.paths((ROOT / args.tools).resolve())["server"], runtime)
    holds = q8["holds"] and drafter["holds"]
    out = {
        "what": "the stock weights hashed before any decode (the null job's cold read, condition 3): the q8_0 against "
                "its convert record and the drafter GGUF against its own; the server binary's sha256 beside them as a "
                "fact",
        "fork_revision_pinned": D.REVISION,
        "records": {"q8_0": args.board_record, "drafter_gguf": args.spec_record, "server": args.runtime_record},
        "q8_0": q8, "drafter_gguf": drafter, "server": server,
        "holds": holds,
        "is_a_bar": {"q8_0": True, "drafter_gguf": True, "server": False},
    }
    json_path = ROOT / args.json
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    say(f"{Path(args.gguf).name}: {'sha256 ' + q8['sha256'][:12] if q8['sha256'] else q8['why']} against "
        f"{str(q8['expected_sha256'])[:12]} ({q8['bytes']} bytes), holds {q8['holds']}; "
        f"{Path(args.draft).name}: {'sha256 ' + drafter['sha256'][:12] if drafter['sha256'] else drafter['why']} against "
        f"{str(drafter['expected_sha256'])[:12]} ({drafter['bytes']} bytes), holds {drafter['holds']}; the server "
        f"binary {'as the agent claim fingerprinted it' if server['same_as_the_agent_claim'] else 'differs from or has no agent claim fingerprint'}; "
        f"{'the stock weights are the committed ones' if holds else 'NOT THE COMMITTED ONES: nothing decodes'}; "
        f"wrote {args.json}")
    return 0 if holds else 1


def main(argv=None) -> int:
    return check(build_parser().parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
