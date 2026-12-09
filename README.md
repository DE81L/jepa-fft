# FFT — Food For Thought

**A small, local AI stack for a 6 GB laptop GPU.** FFT runs a 2.6B open-weights model at **179 new tokens a second**,
gives it a coding agent that works inside a sandbox, an OpenAI-compatible API with tools, and a memory layer that
remembers what you tell it in plain English. Every number on this page was measured on this code, carries its
interval, and says what it cannot show.

The model is [MiniCPM5-2B](https://huggingface.co/openbmb/MiniCPM5-2B) by OpenBMB. **It is not ours.** What is ours:
the runtime that makes it fast on a small card; the harness around it (how it is prompted, decoded, selected,
sandboxed and scored); the coding agent; the memory layer; and every reading below.

## Results

| What | Measured | What travels with it | File |
|---|---|---|---|
| **Speed** — the runtime (ours) | **179 tokens/s** end to end on an RTX 3060 laptop GPU (6 GB), at Q4_K_M with the DSpark drafter, against **18.3** on the standard `transformers` path on the same 20 tasks: **9.8x**. At q8_0 without the drafter: 80 against 18.3. | 20 tasks measure a rate, not quality. | [`docs/log/minicpm5-gguf-spec.json`](docs/log/minicpm5-gguf-spec.json) |
| **LiveCodeBench v6** — thinking off | **46.0%** pass@1 (95% interval 42.9–49.0; 1,055 problems, one greedy pass, 13,824-token budget) | The stock model under our harness. Our harness reads it lower than the maker's own table (69.1, harness undisclosed). The problems may overlap the model's training data. | [`docs/log/frontier/lcb-v6-budget-no-think.json`](docs/log/frontier/lcb-v6-budget-no-think.json) |
| LiveCodeBench v6 — thinking on | **59.7%** (56.7–62.8) | 35.6% of the replies were still thinking when the budget ran out; none of those had reached code. | [`docs/log/frontier/lcb-v6-budget-read-final.json`](docs/log/frontier/lcb-v6-budget-read-final.json) |
| LiveCodeBench v6 — thinking **closed at the budget** (ours) | **73.3%** (70.6–75.9) | When the budget ends mid-thought, the harness closes the thought and asks for the answer. The 375 closed replies pass 143. One run; the answer follows a forced close. | [`docs/log/frontier/wall3-close-row.json`](docs/log/frontier/wall3-close-row.json) |
| **Selection without training** (ours) — up to four replies, keep the first that passes the problem's visible tests | **0.78** against **0.68** for a single greedy pass (HumanEval+ and MBPP+, 541 tasks; 56 wins, 0 losses) | The tasks have been public since 2021: this shows the method, not general coding skill. | [`docs/log/bestofn/minicpm5-2b-nf4/bestofn.json`](docs/log/bestofn/minicpm5-2b-nf4/bestofn.json) |
| **The coding agent** (ours) — the model with a shell, file edits and tests, in a bubblewrap sandbox | **54 of 73** fresh, blind-authored exercises passed, against **14** for aider's two tries on the same model and runtime (40 wins, 0 losses); 77 s an exercise | A 2.6B agent. It fails by running out of steps or context far more often than by writing broken code. | [`docs/log/agent-claim-read.json`](docs/log/agent-claim-read.json) |
| **The memory layer** (ours) — tell it things in English; it keeps, consolidates and answers later in other words | Answers 76% of 87 held-out told facts (95% interval 67–84%) against a bar of 70% and a gold-retrieval ceiling of 86% | A point estimate on a small set. | [`docs/log/a55-product-sealed-p5-bar-e.json`](docs/log/a55-product-sealed-p5-bar-e.json) |

How each number is made, and how to rerun it: [docs/RESULTS.md](docs/RESULTS.md) and
[docs/REPRODUCE.md](docs/REPRODUCE.md).

## How honest these numbers are

We treat our own results the way we treat everyone else's.

- **One harness, one scorer.** Every row is decoded and scored by the same code, with its interval beside it.
- **A reply is a draw.** Decoding is greedy, yet the same hardware does not always reproduce the same text: drawn
  again, 24 of 50 committed replies came back identical and 8 verdicts moved (6 down, 2 up). So every paired claim
  is read against a re-draw, and none of these rows is a ranking
  ([`docs/log/frontier/wall3-nulldraw-cells.json`](docs/log/frontier/wall3-nulldraw-cells.json)).
- **The drafter is a clause.** Speculative drafting keeps pass@1 but moves which replies pass: 13 verdicts of 120
  ([`docs/log/frontier/lcb-drafter-control.json`](docs/log/frontier/lcb-drafter-control.json)). Every row decoded with it
  is "that row, with its drafter".
- **Controls must be able to fail.** Each reading names its controls and is withheld when one fails.
- **What is the maker's is the maker's.** The model's scores are the stock model's. Nothing here is a word against a
  named model unless it was run under our harness, and those pairs carry their clauses.

## Quick start

Linux x86_64, an NVIDIA GPU with 6 GB or more, Python 3.10+, and [bubblewrap](https://github.com/containers/bubblewrap)
for the sandbox.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt -r requirements-gpu.txt

# 1. The runtime: a llama.cpp fork with the DSpark drafter, built at a pinned revision for your card.
.venv/bin/python scripts/dory_llamacpp.py --mode build

# 2. The model: OpenBMB's MiniCPM5-2B at its pinned revision, converted to GGUF, with its drafter.
.venv/bin/huggingface-cli download openbmb/MiniCPM5-2B --revision f97400052a43d642bbc6e9975e2397e3ae6a6b52
.venv/bin/python scripts/minicpm_gguf.py --mode convert --drafter   # writes runs/minicpm5-gguf/*.gguf

# 3a. The coder: a local web app over a folder of yours. The agent works on a copy and runs every command in
#     a bubblewrap sandbox; nothing touches your folder until you press Apply.
.venv/bin/python scripts/coder_app.py                          # http://127.0.0.1:8765

# 3b. Or the API: an OpenAI-compatible /v1/chat/completions with tools, for a harness such as opencode.
.venv/bin/python scripts/coder_server.py --serve \
    --gguf runs/minicpm5-gguf/minicpm5-2b-q8_0.gguf \
    --spec-type draft-dspark --draft runs/minicpm5-gguf/minicpm5-2b-dspark-f16.gguf --port 8095
```

How the pieces fit: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). What is where: [docs/CODEMAP.md](docs/CODEMAP.md).

Tests: `python -m pytest tests`. The 91 test files of this tree pass in it; eight tests that read files only the
lab keeps are skipped with that reason. `python3 scripts/check_numbers.py` reads this page's numbers back out of
their files.

## What to expect, honestly

- **It is a 2.6B model.** It solves the easier competitive-programming problems and small, well-specified tasks. On
  hard tasks it loops in its reasoning, or runs out of steps and context.
- **The biggest win so far is a harness trick.** Closing the thinking at the budget is worth 13.5 points on
  LiveCodeBench, and it is a fix for a symptom: the loops underneath are still there.
- **We have not trained a model of our own yet.** The first attempt (training on the model's own verified fixes) is
  under way in the lab. Nothing on this page uses a weight we trained, except the memory layer's small readers.
- **The code is research code being productised.** The entry points are solid and tested; some of what they import
  still carries the lab's lineage in its names and docstrings. The map in `docs/CODEMAP.md` says which is which.

## Licence

The code in this repository is under the Apache License 2.0 ([LICENSE](LICENSE)). The model weights, the drafter, the
llama.cpp fork and the benchmarks belong to their makers and are not included here; see [NOTICE.md](NOTICE.md).
