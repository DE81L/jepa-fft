# Notice

## This repository

The code in this repository is by the FFT authors and is licensed under the Apache License, Version 2.0 (the file
`LICENSE` beside this page). It was built as a research codebase; see `README.md` for what is measured and what is not.

## Third-party work it depends on

None of the following is included here except where the last column says so.

| Component | Owner | Licence | How it is used |
|---|---|---|---|
| MiniCPM5-2B, the language model (2.6B parameters) | OpenBMB | Apache-2.0 (the card's field, read on 2026-12-10) | Fetched from Hugging Face at a pinned revision and converted to GGUF by `scripts/minicpm_gguf.py`. No weights are in this repository. |
| MiniCPM5-2B-DSpark, the speculative drafter | OpenBMB | Apache-2.0 (the card's field at the pinned revision) | The same: fetched at a pinned revision, checked by size and sha256, converted. Not included. |
| llama.cpp, at the fork `brianchmielNV/llama.cpp`, revision `98a74c97ea09ac72f6ceda1559808fc0a2f447ce` | the llama.cpp authors | MIT | Cloned and built for the card by `scripts/dory_llamacpp.py`. No source is in this repository. |
| LiveCodeBench, release_v6 | the LiveCodeBench authors | see `third_party/livecodebench/NOTICE` | A pinned fetch manifest and the notice are included; the 1,055 problems are fetched at run time. |
| EvalPlus public leaderboard results | the EvalPlus project (Gorilla team) | see `third_party/evalplus/NOTICE` | The leaderboard's results file is included verbatim, as the external reference. |

## Trained pieces in `checkpoints/`

These are small files trained by the FFT authors (readers, gates, an encoder and an adapter for the memory layer).
Several are adapters trained on open-weights bases that are not included: `Qwen/Qwen2.5-1.5B-Instruct` and
`Qwen/Qwen3-1.7B`, the product's base. Both are Apache-2.0 (each card's licence field, read on 2026-12-10), so an
adapter trained on them may be redistributed under this repository's licence.

| File | What it is |
|---|---|
| `m1-encoder.pt`, `m5-adapter.pt` | the memory layer's small encoder and its adapter |
| `mind-reader-gist3.pt`, `mind-reader-qwen3-call.pt`, `mind-reader-qwen3-text-call.pt` | readers: the heads that turn recalled latents back into words |
| `mind-worth.npz`, `mind-attr.npz`, `mind-self-route-v4.npz`, `mind-whole-turn-L1.npz`, `mind-a45-tool-head.npz` | the gate, the attribution check, the router and the tool head of the assistant |

## Benchmarks

LiveCodeBench and EvalPlus are named for attribution only. Their makers do not endorse this work, and no result here
is an official entry on any leaderboard.
