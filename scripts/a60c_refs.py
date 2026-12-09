#!/usr/bin/env python3
"""A60c's references: GPT-2 small, SmolLM2-135M base and nanowhale-100m-base, read by the pilot's own scoring.

The contract is the pre-registration in docs/plan/endgame.md, "A60c, pre-registered 2026-10-11".
It names three references, scored on the same documents by the same scoring as the pilot:
- GPT-2 small (124M), the target: C2 asks whether the pilot is on course to reach its bits per
  byte, and `a60c_pretrain.py --stage train` reads that number from this file, so this job runs
  before the pilot;
- SmolLM2-135M base (2T tokens), the ceiling at this size;
- nanowhale-100m-base, the nearest from-scratch recipe.

The documents are A60a1's FineWeb-Edu held-out half, reproduced by `a60c_tokenizer.heldout_fineweb`
and asserted equal to A60a1's. The scoring is `a60c_pretrain.score_docs`: each document alone, its
model's end-of-text token first, then non-overlapping chunks of at most 1,024 of the model's own
tokens, bits summed over UTF-8 bytes, a 95 % interval from resampling documents.

Each model is pinned to a revision and run in fp32 (nanowhale's card says it overflows in bf16;
the others are kept in fp32 so all three references are read alike). nanowhale needs its own
modelling code: it is loaded with transformers' dynamic-module loader at the pinned revision and
then the card's manual route (state dict, strict), and its output layer is checked against the
file so a silently tied weight cannot pass. A model that will not load or score is recorded as not
scored, with the error, and the next one runs. The artefact is rewritten after each model; with
--resume a model already scored on the same documents at the same revision is kept.

Leak note, recorded per model: SmolLM2 and nanowhale were trained on FineWeb-Edu, so some held-out
documents may be in their training data. Their numbers bound the references from above; the pilot
never trains on the held-out half.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import a60c_pretrain as pilot  # noqa: E402  score_docs, make_nll_fn, reading
import a60c_tokenizer as data  # noqa: E402  the held-out half

REFS = {
    "gpt2": {"repo": "openai-community/gpt2", "revision": "607a30d783dfa663caf39e06633721c8d4cfcd7e",
             "role": "target (C2)", "prefix": "<|endoftext|>", "loader": "auto", "context": 1024,
             "leak": "unlikely: WebText (2019); some held-out pages may also be in it"},
    "smollm2-135m": {"repo": "HuggingFaceTB/SmolLM2-135M", "revision": "93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
                     "role": "ceiling at this size", "prefix": "<|endoftext|>", "loader": "auto", "context": 2048,
                     "leak": "possible: its 2T tokens include FineWeb-Edu"},
    "nanowhale-100m-base": {"repo": "HuggingFaceTB/nanowhale-100m-base",
                            "revision": "8ea74cc04bebfe7feeec74b29018884eec0265d3",
                            "role": "nearest from-scratch recipe", "prefix": "<｜end▁of▁sentence｜>",
                            "loader": "remote-code", "context": 2048,
                            "config_class": "configuration_deepseek_v4.DeepseekV4Config",
                            "model_class": "modeling_deepseek_v4.DeepseekV4ForCausalLM",
                            "leak": "possible: it streamed FineWeb-Edu's default config from its start"},
}

_T0 = time.time()


def say(msg: str) -> None:
    print(f"[a60c-refs {time.time() - _T0:6.0f}s] {msg}", flush=True)


def load_model(spec: dict, device):
    """The reference model in fp32, in eval mode, on `device`, at its pinned revision."""
    import torch

    rev = spec["revision"]
    if spec["loader"] == "auto":
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(spec["repo"], revision=rev, dtype=torch.float32)
    else:
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        cfg_cls = get_class_from_dynamic_module(spec["config_class"], spec["repo"], revision=rev, code_revision=rev)
        model_cls = get_class_from_dynamic_module(spec["model_class"], spec["repo"], revision=rev, code_revision=rev)
        config = cfg_cls.from_pretrained(spec["repo"], revision=rev)
        model = model_cls(config).float()
        sd = load_file(hf_hub_download(spec["repo"], "model.safetensors", revision=rev))
        model.load_state_dict(sd, strict=True)
        own = model.state_dict()
        for k in ("lm_head.weight", "model.embed_tokens.weight"):
            if k in sd and not torch.equal(own[k].float(), sd[k].float()):
                raise AssertionError(f"{k} differs from the file after loading: a weight was tied or overwritten")
    return model.eval().to(device)


def load_tokenizer(spec: dict):
    import tokenizers
    from huggingface_hub import hf_hub_download

    return tokenizers.Tokenizer.from_file(hf_hub_download(spec["repo"], "tokenizer.json", revision=spec["revision"]))


def score_model(name: str, spec: dict, texts: Sequence[str], nbytes: np.ndarray, *, device, batch: int, n_boot: int,
                max_len: int) -> dict:
    """Load, tokenize, score; every field the pilot reads, or the error that stopped it."""
    import torch

    out = {"repo": spec["repo"], "revision": spec["revision"], "role": spec["role"], "leak": spec["leak"],
           "scored": False, "dtype": "float32", "prefix_token": spec["prefix"], "max_chunk_tokens": max_len}
    try:
        t0 = time.time()
        tok = load_tokenizer(spec)
        prefix_id = tok.token_to_id(spec["prefix"])
        if prefix_id is None:
            raise ValueError(f"{spec['prefix']!r} is not in the tokenizer")
        ids = data.encode_ids(tok, texts)
        out["roundtrip_failures"] = sum(1 for t, x in zip(texts, ids) if tok.decode(x, skip_special_tokens=False) != t)
        model = load_model(spec, device)
        eos = getattr(model.config, "eos_token_id", None)
        eos = eos[0] if isinstance(eos, list) else eos
        if eos is not None and eos != prefix_id:
            raise ValueError(f"the prefix {spec['prefix']!r} is id {prefix_id}, the model's end-of-text is {eos}")
        out.update(prefix_id=prefix_id, params=sum(p.numel() for p in model.parameters()),
                   load_s=round(time.time() - t0, 1))
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        t1 = time.time()
        n_tok = sum(len(x) for x in ids)

        def progress(done: int, total: int) -> None:
            if done == total or done % max(1, total // 10) < batch:
                say(f"[{done}/{total} chunks] {name}")

        nll = pilot.make_nll_fn(lambda x: model(input_ids=x, use_cache=False).logits, device)
        bits = pilot.score_docs(nll, ids, prefix_id, max_len=max_len, batch_size=batch,
                                is_oom=pilot.is_oom if device.type == "cuda" else None, progress=progress)
        secs = time.time() - t1
        out.update(pilot.reading(bits, nbytes, n_boot, f"a60c-refs-{name}"))
        out.update(scored=True, n_tokens=n_tok, bytes_per_token=float(nbytes.sum() / n_tok), score_s=round(secs, 1),
                   tokens_per_s=n_tok / secs if secs > 0 else None,
                   peak_vram_mib=(round(torch.cuda.max_memory_allocated(device) / 2 ** 20) if device.type == "cuda" else None),
                   doc_bits=[round(float(b), 4) for b in bits])
        if out["roundtrip_failures"]:
            out["warning"] = "some documents do not decode back to themselves under this tokenizer"
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    except Exception as e:  # noqa: BLE001  the pre-registration: a model that will not load is recorded, not fatal
        out["error"] = f"{type(e).__name__}: {str(e)[:2000]}"
        say(f"{name}: not scored: {out['error'][:300]}")
    return out


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--json", default="docs/log/a60c-refs.json")
    ap.add_argument("--data-dir", default="data/a60")
    ap.add_argument("--a60a1-json", default="docs/log/a60a1.json")
    ap.add_argument("--only", default=",".join(REFS), help="comma-separated reference names")
    ap.add_argument("--batch", type=int, default=4, help="chunks a batch (halved on running out of memory)")
    ap.add_argument("--max-len", type=int, default=pilot.SEQ_LEN)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--resume", action="store_true", help="keep models already scored on these documents")
    ap.add_argument("--limit-docs", type=int, default=0, help="smoke runs only: the pilot refuses a partial file")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    global _T0
    _T0 = time.time()
    args = parse_args(argv)
    os.environ.setdefault("RAYON_NUM_THREADS", "4")
    import torch

    names = [n for n in args.only.split(",") if n]
    unknown = [n for n in names if n not in REFS]
    if unknown:
        raise SystemExit(f"unknown references {unknown}; known: {list(REFS)}")
    device = torch.device(args.device)
    held = data.heldout_fineweb(data.resolve(args.data_dir), data.resolve(args.a60a1_json))
    docs = held.docs[:args.limit_docs] if args.limit_docs else held.docs
    texts = [d.text for d in docs]
    nbytes = np.array([len(t.encode("utf-8")) for t in texts], dtype=np.int64)
    path = data.resolve(args.json)
    prior = json.loads(path.read_text(encoding="utf-8")) if (args.resume and path.is_file()) else {}
    same_docs = prior.get("heldout", {}).get("docs_sha256") == held.fingerprint["docs_sha256"] and \
        prior.get("limit_docs") == (args.limit_docs or None)
    models = dict(prior.get("models", {})) if same_docs else {}
    result = {
        "row": "A60c",
        "stage": "references",
        "preregistration": "docs/plan/endgame.md, 'A60c, pre-registered 2026-10-11'",
        "script": "scripts/a60c_refs.py",
        "config": "configs/a60c-refs.json",
        "heldout": {**held.fingerprint, "matches_a60a1": True},
        "limit_docs": args.limit_docs or None,
        "scoring": {"unit": "bits per UTF-8 byte, every document's bits over every document's bytes",
                    "documents": "each scored alone", "chunks": f"non-overlapping, at most {args.max_len} inputs",
                    "first_context_token": "each model's own end-of-text token", "interval": "95 %, documents resampled",
                    "n_boot": args.n_boot, "dtype": "float32", "code": "a60c_pretrain.score_docs (the pilot's own)"},
        "doc_bytes": nbytes.tolist(),
        "models": models,
        "environment": {"torch": torch.__version__,
                        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None},
    }
    for name in names:
        spec = REFS[name]
        old = models.get(name)
        if old and old.get("scored") and old.get("revision") == spec["revision"]:
            say(f"{name}: kept from the earlier run ({old['bpb']:.4f} bits/byte)")
            continue
        say(f"{name}: scoring {len(texts):,} documents ({spec['repo']} @ {spec['revision'][:12]})")
        models[name] = score_model(name, spec, texts, nbytes, device=device, batch=args.batch, n_boot=args.n_boot,
                                   max_len=args.max_len)
        r = models[name]
        if r["scored"]:
            say(f"{name}: {r['bpb']:.4f} bits/byte (95 % {r['ci95'][0]:.4f}-{r['ci95'][1]:.4f}), "
                f"{r['bytes_per_token']:.3f} bytes/token, {r['score_s']:.0f} s")
        result["written"] = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
        data.write_json(path, result)
    result["written"] = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
    data.write_json(path, result)
    say(f"wrote {args.json}")
    return 0 if models.get("gpt2", {}).get("scored") or "gpt2" not in names else 1


if __name__ == "__main__":
    sys.exit(main())
