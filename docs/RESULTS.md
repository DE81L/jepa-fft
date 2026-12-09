# Results: every number, where it lives, and how it was made

Every artefact is under `docs/log/` and was written by a script in this repository, on a laptop with an RTX 3060
(6 GB). Each carries its own controls, which must be able to fail. `python3 scripts/check_numbers.py` reads this
page's numbers back out of the artefacts and exits 1 if any differs.

The model for every row is the stock MiniCPM5-2B (OpenBMB), 2.6B parameters. Nothing here uses a weight we trained.

## Speed: the runtime

| Quant | Tokens/s, end to end (median of 20 tasks) | Against the standard path | File, key |
|---|---|---|---|
| Q4_K_M + the DSpark drafter | **179.3** | 18.3 on `transformers` (nf4, batch 1): 9.78x | `docs/log/minicpm5-gguf-spec.json`, `verdict` |
| q8_0, no drafter | 80.3 | 18.3: 4.38x | the same file, `quants.q8_0` |

- **How:** the same 20 tasks (the first 10 of each EvalPlus set), thinking off, batch 1, greedy. The prompt is sent as
  token ids from the model's own tokenizer, so the input is the standard path's input token for token.
  `scripts/minicpm_gguf.py --mode time`, then `--mode read`.
- **It cannot show:** quality. Twenty tasks measure a rate. They also say nothing about batch sizes above one.

## LiveCodeBench v6

1,055 problems, May 2023 to April 2025 (`release_v6`), one greedy pass each, scored by the harness's one scorer.

| Setting | Budget | pass@1 (95% interval) | Passed | What was cut at the budget | File |
|---|---|---|---|---|---|
| thinking off | 2,048 | 41.14 (38.10–44.08) | 434 | — | `docs/log/frontier/lcb-v6-minicpm5.json` |
| thinking on | 2,048 | 36.78 (33.93–39.72) | 388 | — | the same file |
| thinking off | 13,824 | **45.97** (42.94–49.00) | 485 | 17.7% of replies | `docs/log/frontier/lcb-v6-budget-no-think.json` |
| thinking on | 13,824 | **59.72** (56.68–62.75) | 630 | 35.6%, all still thinking, none at code | `docs/log/frontier/lcb-v6-budget-read-final.json` |
| thinking on, **closed at the budget** | 13,824 + 768 | **73.27** (70.62–75.92) | 773 | the 375 still-thinking replies were closed and answered | `docs/log/frontier/wall3-close-row.json` |

- **The close (ours):** when a reply is still inside its thinking at the budget, the harness closes the thought with a
  fixed phrase and lets the model answer from what it has thought. Of the 375 closed replies, 143 pass (38.1%, 95%
  interval 33.3–42.9). Against the plain thinking row the closed row wins 143 problems and loses none (exact McNemar
  p 1.8e-43).
- **Controls:** the rows are the registered ones, whole; every prompt's token count equals the committed row's; every
  reply was scored; no scoring fault counts as a verdict.
- **It cannot show:** that the model got better. The close recovers answers that were there and would have been lost;
  the loops underneath remain (on a re-run, 15 of 60 "endless" replies simply end by themselves). The maker's own
  table says 69.1 at the same budget with an undisclosed harness: it sits beside these rows, never in them. And the
  problems may overlap the model's training data: this is the benchmark as the field measures it.

## Selection without training

HumanEval+ and MBPP+ (541 tasks), each scored on inputs its selector never saw.

| | pass@1 (95% interval) | Paired |
|---|---|---|
| one greedy pass | 0.678 (0.636–0.719) | |
| up to four replies, first that passes the visible tests | **0.782** (0.745–0.815) | 56 wins, 0 losses, exact McNemar p 2.8e-17 |

- File: `docs/log/bestofn/minicpm5-2b-nf4/bestofn.json`, `claim.cells.pooled` (HumanEval+ alone: 0.793 to 0.921).
- **It cannot show:** general coding skill. Those tasks have been public since 2021. This shows that selecting on a
  problem's own visible tests is worth a lot at this size, without any training.

## The coding agent

The model with a shell, file edits and tests (mini-swe-agent's protocol), every command in a bubblewrap sandbox,
against aider's two tries on the same model and runtime, paired by exercise.

| Set | Exercises | Agent passed | Floor passed | Paired |
|---|---|---|---|---|
| X″ (blind-authored) | 73 | **54** | 14 | 40 wins, 0 losses |
| X′ (blind-authored, earlier) | 80 | 57 | 16 | 41 wins, 0 losses |

- Files: `docs/log/agent-claim-read.json` (`A1`), `docs/log/exercism-minicpm5-2b-gguf-xpp-agent-vs-floor.json`
  (`vs_floor`). The agent takes 77 s an exercise on average.
- **How it fails:** mostly by running out of steps or context, not by writing broken code (on X′: of 80 episodes, 31
  were submitted, 18 hit the step limit, 29 the context limit: `docs/log/exercism-agent-minicpm5-claims.json`).
- **It cannot show:** how it fares on a real repository. The sets are small and fresh, written by two authors, one
  run each.

## The memory layer

Tell it things in English. It turns them into latent vectors, decides what is worth keeping, consolidates and forgets
in sleep-like cycles, and answers questions later in different words.

- **Measured:** on 87 held-out told facts, the shipped system answers 75.9% (95% interval 66.7–83.9) against a
  registered bar of 70%, with a gold-retrieval ceiling of 86.2% and a no-memory floor of 0
  (`docs/log/a55-product-sealed-p5-bar-e.json`, `E1`; `E2`, on 10 items, 0.90).
- **It cannot show:** reliability at scale. This is a point estimate on a small set.

## The honesty controls

Two readings that do not make a claim but bound every claim above.

- **A reply is a draw** (`docs/log/frontier/wall3-nulldraw-cells.json`). Fifty committed replies, drawn again on one
  stream with the same weights, prompt and settings: 24 came back with the same text, 8 verdicts moved (6 lost, 2
  gained). Of sixty replies that ran to the budget, 15 simply ended when drawn again. So a row read once is one draw,
  and every paired claim is read against a re-draw.
- **The drafter is a clause** (`docs/log/frontier/lcb-drafter-control.json`). Speculative drafting keeps pass@1 but
  changes which replies pass: 13 verdicts of 120 (7 against, 6 for), each on different code. A row decoded with the
  drafter is "that row, with its drafter".
