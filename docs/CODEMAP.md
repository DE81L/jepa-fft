# Code map: what is where

This repository is a product cut out of a research codebase. The entry points are the four parts below; everything
else under `scripts/` is there because an entry point imports it (the tree is built by following the imports, never by
guessing), and some of it still carries the lab's lineage in its name and docstring. The groups say which is which.

## Entry points

| Part | Start here | What it is |
|---|---|---|
| The coder | `scripts/coder_app.py` | A local web app over a folder of yours: a task box, a live transcript of the agent at work, and a patch you apply when you are happy. Every command runs in the bubblewrap sandbox. |
| The API | `scripts/coder_server.py` | An OpenAI-compatible `/v1/chat/completions` with tools, for a harness such as opencode. |
| The runtime | `scripts/minicpm_gguf.py` | Convert the model to GGUF, fetch the drafter, time and read the decode. |
| | `scripts/dory_llamacpp.py` | Build the llama.cpp fork for your card (the CUDA toolchain comes with it). |
| Benchmarks | `scripts/lcb_v6.py` | LiveCodeBench v6: fetch a pinned release, decode, score, read. |
| The cascade | `scripts/cascade_gguf.py` | Up to four replies, keep the first that passes the visible tests. |
| The agent's benchmark | `scripts/exercism.py` | The agent against aider's two tries on blind-authored exercises. |
| The assistant | `scripts/chat.py` | The memory layer behind a command line. |

## Groups under `scripts/`

- **Runtime (7):** `agent_gguf.py`, `bwrap_box.py`, `cascade_gguf.py`, `dory_llamacpp.py`, `gguf_convert.py`,
  `minicpm_gguf.py`, `thermal_probe.py`.
- **The coder (4):** `coder_app.py`, `coder_docs.py`, `coder_server.py`, `toolagent.py`.
- **Benchmarks and their reads (12):** `lcb_close.py`, `lcb_close_merge.py`, `lcb_comparand.py`,
  `lcb_comparand_gguf.py`, `lcb_cost_gate.py`, `lcb_sample_read.py`, `lcb_stock_weights.py`, `lcb_v6.py`,
  `exercism.py`, `base_search_read.py`, `rescore_records.py`, `thinking_loops.py`.
- **Decoding and scoring, shared (7):** `answer_anatomy.py`, `bench_general.py`, `bench_product.py`, `codeagent.py`,
  `codebars.py`, `codegen.py`, `evalmodel.py`. The board's loaders, prompts and scorer; the entry points import them.
- **The assistant (1):** `chat.py`.
- **The guard (1):** `a55_simple.py`, the CPU-temperature guard every server runs under.
- **With the lab's lineage (49):** imported by the modules above, mostly for the memory layer and the research
  reads around it. They work and are tested, but their names (`a38_step5.py`, `eval_routing.py`, `r4_train_data.py`)
  and docstrings speak of the lab's numbered experiments. This is the part a reader can skip, and the first thing a
  clean-up would decouple from the product.

Also `scripts/check_numbers.py`: reads the page's numbers back out of `docs/log/` and exits 1 when one differs.

## `src/jepa/`

The library. `jepa.mind` is the memory layer (the gate, the stores, sleep, the readers, the bridge to a language
model); `jepa.encoder`, `jepa.cliutil` and `jepa.stream` are shared pieces; `jepa.benchmarks` holds the loaders of
two long-context benchmarks used by the research reads.

## `tools/relay/`

Three pieces of the lab's job runner (`argspec.py`, `jobs.py`, `specs.py`) that the loaders import. They are not
needed to run the entry points by hand.

## `tests/`

The tests whose every import is in this tree and that pass in it (91 files). Eight tests, all in two helper modules
that other tests import, read files only the lab keeps; `tests/conftest.py` (generated) skips them with that reason,
so `python -m pytest tests` is green and says what it does not run. The product's own: `test_coder_app.py`,
`test_coder_server.py`, `test_toolagent_python.py`, `test_exercism*.py`, `test_harness_answer.py`, `test_lcb_*.py`,
`test_minicpm_gguf.py`, `test_cascade_gguf.py`, `test_agent_gguf.py`, `test_bwrap_box.py`, `test_dory_llamacpp.py`,
`test_chat_*.py`. The rest test the modules with the lab's lineage.

## `docs/log/`

The artefact behind every number on the `README.md`, each written by a script here, at the path it was written to
(so a script, a test and a page find it alike). `docs/RESULTS.md` maps each number to its file and key.

## `checkpoints/`, `third_party/`

The assistant's small trained pieces (`NOTICE.md` says what each is), and the benchmarks' notices and pinned
manifests. No language-model weights and no benchmark data are in this repository: both are fetched at run time.
