# Architecture: how the pieces fit

FFT has four parts. They share one rule: the model is always the same file, served the same way, and every piece can
be measured against the others.

```
            MiniCPM5-2B (q8_0 GGUF)  +  DSpark drafter
            on a llama.cpp fork, one slot per request
                          │  token ids in, greedy, prompt cache kept
      ┌───────────────────┼────────────────────┐
   the coder           the API            the cascade        the memory layer
 coder_app.py       coder_server.py      cascade_gguf.py       chat.py
 a local web app    OpenAI-compatible    up to four replies,   tell / ask in English,
 over a folder;     /v1/chat/completions keep the first that   latents, a gate, sleep
 a sandboxed agent  with tools, for       passes the visible
 (toolagent.py)     a harness such as     tests
                    opencode
                          │
              bwrap_box.py: every command in a bubblewrap sandbox (no network, no home, a scratch folder)
```

## The runtime

- **The server.** A fork of llama.cpp (`brianchmielNV/llama.cpp`, a pinned revision) is built for the card by
  `scripts/dory_llamacpp.py`, which also fetches the CUDA toolchain into `runs/dory` so nothing is installed
  system-wide. `scripts/minicpm_gguf.py` converts the model to GGUF and fetches the drafter.
- **The drafter.** OpenBMB's DSpark drafter for this model: a small model proposes tokens, the big one verifies them.
  It raises the decode rate by about 70% at the best quantisation and does not change pass@1 in the aggregate, but it
  does change *which* replies pass, so every row says when it was decoded with it.
- **One path for every request.** A prompt is rendered with the model's own chat template through its own tokenizer
  and sent as token ids. The server applies no template of its own, so a benchmark row and the app send the same
  input for id.
- **A heat guard.** `thermal_probe.py` and `a55_simple.py` watch the CPU temperature and pause the server's process
  group when a laptop runs hot; no reply changes.

## The coder

- **`scripts/coder_app.py`** is a local web app: a task box, a workspace folder, and a live transcript of the agent at
  work (its thoughts, commands, their output, the final patch). The agent is mini-swe-agent's protocol
  (`scripts/toolagent.py`). It works on a *copy* of the folder with a fresh git baseline; every command runs in the
  bubblewrap sandbox; nothing touches the real folder until the person presses Apply. With `--docs <folder>`
  (`scripts/coder_docs.py`) the task's first message also carries passages picked from the person's own documentation.
- **`scripts/coder_server.py`** is the same model behind an OpenAI-compatible `/v1/chat/completions` with tools. The
  model calls tools as XML (its chat template's format); the proxy parses those calls into `tool_calls` for a harness
  such as opencode, and streams.

## The cascade: selection without training

`scripts/cascade_gguf.py` answers a task with up to four replies, drawn in the order the model's maker found useful:
one greedy, then three at once, each checked against the problem's *visible* tests; the first that passes is
submitted. Where none passes, one thinking reply is tried. It costs a few seconds a task and needs no training.

## The memory layer (`src/jepa/mind`)

Text exists only at the two edges. A small encoder turns what you tell it into a latent vector; a gate decides what is
worth keeping; sleep-like cycles consolidate and forget; a reader turns recalled latents back into words, so an answer
can be phrased differently from the way the fact was told. `scripts/chat.py` is the assistant built on it.

## The harness

Every benchmark runs through `scripts/lcb_v6.py` (LiveCodeBench v6): it fetches a pinned release, decodes each problem
through the runtime, and scores with one scorer whose self-check runs before anything is read. The reads
(`scripts/lcb_*_read.py`, `scripts/lcb_close.py`, `scripts/lcb_comparand.py`) compute pass@1 with its interval, the
cells by difficulty and platform, and the controls, and refuse to speak when a control fails.
