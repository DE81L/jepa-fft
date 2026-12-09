# Reproduce the results

All commands run from the repository root on a Linux machine with an NVIDIA GPU (6 GB or more). The setup steps are
in the `README.md`: the fork built (`scripts/dory_llamacpp.py --mode build`), the model and drafter converted
(`scripts/minicpm_gguf.py --mode convert --drafter`). Every script documents its arguments in its docstring; the
commands below are the shapes the committed rows were made with.

## Speed

```bash
python3 scripts/minicpm_gguf.py --mode time \
    --gguf runs/minicpm5-gguf/minicpm5-2b-q8_0.gguf --out runs/speed/q8.jsonl
python3 scripts/minicpm_gguf.py --mode time \
    --gguf runs/minicpm5-gguf/minicpm5-2b-Q4_K_M.gguf --spec draft-dspark \
    --draft runs/minicpm5-gguf/minicpm5-2b-dspark-f16.gguf --out runs/speed/q4-dspark.jsonl
python3 scripts/minicpm_gguf.py --mode read --json runs/speed/read.json
```

Twenty tasks, thinking off, batch 1, greedy, the prompt sent as token ids. The read holds the standard path's own
rate on the same tasks for the comparison.

## LiveCodeBench v6

```bash
# the release, pinned (six parts, each checked by sha256)
python3 scripts/lcb_v6.py --mode fetch --data-dir runs/lcb-v6-data

# one greedy pass, thinking on, at the 13,824-token budget
python3 scripts/lcb_v6.py --mode run --resume --data-dir runs/lcb-v6-data \
    --gguf runs/minicpm5-gguf/minicpm5-2b-q8_0.gguf \
    --tools runs/dory --spec draft-dspark --draft runs/minicpm5-gguf/minicpm5-2b-dspark-f16.gguf \
    --modes think --budget 13824 --out runs/lcb/think-13824.jsonl

# scored: pass@1 with its interval, the cells, the controls
python3 scripts/lcb_v6.py --mode read --data-dir runs/lcb-v6-data \
    --gguf runs/minicpm5-gguf/minicpm5-2b-q8_0.gguf --replies runs/lcb/think-13824.jsonl \
    --json runs/lcb/think-13824-read.json
```

`--modes no-think` gives the thinking-off row; `--budget 2048` the short-budget rows.

**The thinking close:** `scripts/lcb_close.py` re-thinks the replies that were still thinking at the budget, closes
each with a fixed phrase and answers from there; `scripts/lcb_close_merge.py` merges the closed replies into the
plain row and holds the paired comparison. Their docstrings carry the exact commands and the registered words.

## Selection without training

`scripts/cascade_gguf.py --gguf runs/minicpm5-gguf/minicpm5-2b-q8_0.gguf --out <rows.jsonl>` runs the whole
cascade live on one server and scores every reply against the task's visible tests; its summary holds, for each task,
every reply, its pick, and the seconds end to end.

## The coding agent

```bash
python3 scripts/exercism.py --mode run --protocol agent --set xpp \
    --model gguf:runs/minicpm5-gguf/minicpm5-2b-q8_0.gguf \
    --spec-type draft-dspark --draft runs/minicpm5-gguf/minicpm5-2b-dspark-f16.gguf \
    --tools runs/dory --work runs/agent/xpp --batch 1
python3 scripts/exercism.py --mode read --work runs/agent/xpp --json runs/agent/xpp-read.json
```

`--protocol aider` gives the floor (two tries per exercise). The sets `xprime` and `xpp` are blind-authored; each
submitted state is graded with the exercise's own tests put back, and with any test file the agent wrote removed.

## The memory layer

`scripts/chat.py` is the assistant. Its base flags:

```bash
.venv/bin/python scripts/chat.py \
    --checkpoint checkpoints/mind-reader-qwen3-call.pt --worth checkpoints/mind-worth.npz \
    --answerer reader --assistant --device cuda
```

The reader needs its base model in the Hugging Face cache (a Qwen3 model; the script names it). The registered
check of the memory is `scripts/a55_eval.py` (its `bar_e`).

## Rerun the checks on this page's numbers

```bash
python3 scripts/check_numbers.py     # exits 1 when a number in docs/RESULTS.md is not what its file says
python3 -m pytest tests/test_coder_app.py tests/test_coder_server.py tests/test_lcb_close_merge.py
```
