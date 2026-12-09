"""What the laptop is allowed to run, and nothing else.

The whole point of this file is that the agent is not a remote shell. A hub that
someone else has taken over can only ask for one of the verbs below, with
arguments that match the patterns below, and the argument vector is handed to
execve directly, so there is no shell to inject into: no quoting, no pipes, no
semicolons, no globbing.

The rule that does the real work is that options are allowlisted rather than
denylisted. `scripts/run_m6_suite.py` has a `--python` flag; it is not in the
table, so `--python /bin/sh` is refused, and so is every other flag nobody thought
about when writing this. Adding a flag here is a deliberate act.

`ANY` exists because a research machine sometimes needs something not on the list.
It is off unless the agent was started with --allow-any, it is logged as loudly as
everything else, and the docs say plainly what it costs.
"""
from __future__ import annotations

import re
import shlex
from dataclasses import dataclass, field

# A sibling module, and it ships with the agent for the same reason this file does:
# `selfupdate.py` globs every *.py in this directory. Stdlib-only, like this file.
import argspec

# Was 24, raised 2026-09-17 when the `longmemeval` verb's own flags plus `--md` and `--json`
# came to 25 tokens. The cap is a cheap bound on a malformed submission, not a security
# boundary: every argument is matched against the verb's own pattern table, every value is at
# most MAX_ARG_LEN, and an unknown flag is rejected outright. Refusing a well-formed run
# because a flag list grew is the same failure as the allowlist not admitting a flag, which
# has now happened three times in a week.
MAX_ARGS = 32
MAX_ARG_LEN = 200
READONLY_MAX_TIMEOUT_S = 120

# The most one line of input may be, in bytes, for a verb that declares `stdin`. Far under the
# 64 KB message ceiling on purpose: this carries a sentence a person typed, not a payload, and
# the small bound is what keeps a hub that someone else controls from using a job's stdin as a
# pipe into the laptop. The hub checks it before sending and the agent checks it again.
MAX_INPUT_LEN = 4096

# How many read-only jobs may run beside the real one at once. The one-job rule
# was the only rate limit the laptop had, and read-only verbs bypass it; without a
# cap of their own, a hub that has been taken over (or a `watch` loop that queued
# all night while the laptop slept) could start hundreds of them next to a CUDA
# run and hand the OOM killer the training process. The hub sends no more than
# this many at a time and the agent refuses the excess, so neither side has to
# trust the other to count.
SIDE_MAX = 2

# An argv entry spelled "@lib/<file>" is a file that ships next to the agent
# (~/.local/lib/jepa-agent on the laptop). The agent resolves it; nothing a caller
# sends may contain it, so the only such paths are the ones written in this table.
LIB_PREFIX = "@lib/"


def files_digest(directory) -> str:
    """Twelve hex characters over every ``*.py`` in ``directory``, by name and content.

    The agent reports this for its own directory in its state message and jobctl
    computes it for the checkout, so ``jobctl status`` can say whether the laptop
    runs the relay code the repository holds, without anyone at the laptop.
    """
    import hashlib
    from pathlib import Path

    h = hashlib.sha256()
    for p in sorted(Path(directory).glob("*.py")):
        h.update(p.name.encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()[:12]


@dataclass(frozen=True)
class Verb:
    """One thing the agent can be asked to do.

    ``argv`` is the fixed prefix. ``flags`` are options taking no value, ``opts``
    map an option to the pattern its value must match, and ``positional`` is the
    pattern for bare arguments (none allowed when it is None).

    ``readonly`` marks a verb that only looks (temperatures, free space, git
    status). The agent runs one real job at a time because there is one GPU; a
    read-only verb runs alongside it instead of waiting twelve hours behind it,
    which is why it must also be quick: the agent collects its whole output in
    memory and kills it at ``timeout_s``.

    ``stdin`` marks a verb whose child reads its input: the agent gives it a pipe
    and an ``input`` message writes one line into it (``jobctl send``, and the
    conversation ``jobctl chat`` makes of it). Every other verb is started the way
    it always was, with no pipe, so nothing on the wire can reach their stdin.
    """

    argv: list[str]
    flags: set[str] = field(default_factory=set)
    opts: dict[str, str] = field(default_factory=dict)
    positional: str | None = None
    timeout_s: int = 20 * 3600
    needs_repo: bool = True
    description: str = ""
    readonly: bool = False
    stdin: bool = False
    # A migrated verb passes its script's own argument spec instead of `flags`/`opts`, and the
    # two tables below are derived from it, so the allowlist and the script's argparse cannot
    # disagree -- they are one declaration. See `argspec.py` for why that matters and what it
    # does and does not catch. `validate()` reads `flags`/`opts` exactly as before, so nothing
    # downstream of here knows which style a verb uses.
    spec: list | None = None

    def __post_init__(self) -> None:
        if self.readonly and self.timeout_s > READONLY_MAX_TIMEOUT_S:
            raise ValueError(f"a read-only verb runs beside a real job and must finish within "
                             f"{READONLY_MAX_TIMEOUT_S} s; {self.argv!r} asks for {self.timeout_s}")
        if self.readonly and self.stdin:
            # A read-only verb runs as a side job, and `start_side_job` gives its child no
            # stdin: the two mechanisms cannot be combined, and the failure would be silent --
            # every line accepted and written nowhere. Refuse the combination at import.
            raise ValueError(f"{self.argv!r} is read-only and declares stdin; a side job's child "
                             f"has no input pipe")
        if self.spec is None:
            return
        if self.flags or self.opts:
            # One style per verb. A verb with both would have two places to look and two ways to
            # drift, which is the thing being removed.
            raise ValueError(f"{self.argv!r} passes spec= and also flags=/opts=; a migrated verb "
                             f"derives both from the spec")
        flags, opts = argspec.wire_tables(self.spec)
        object.__setattr__(self, "flags", flags)
        object.__setattr__(self, "opts", opts)


# The value patterns now live in `argspec.py`, with their comments, so that `specs.py` can use
# them without importing this module -- this one imports `specs` to build the migrated verbs, and
# the cycle has to break somewhere. The wire vocabulary belongs with the wire mechanism.
# Re-exported here because `jobs.NUM` and the rest are referenced by the unmigrated verb table
# below, by the tests, and by `scripts/relay_submit.py`.
from argspec import (  # noqa: E402  (after the module docstring and the caps above, on purpose)
    COMMITISH, GATE_NAMES, MODEL_ID, NAMES, NUM, PATH_IN_REPO, RATE, UNIT_LIST)

# The migrated verbs' declarations. `specs` imports `argspec` only, so there is no cycle.
import specs  # noqa: E402

VERBS: dict[str, Verb] = {
    "pull": Verb(
        argv=["git", "fetch", "--all", "--prune"],
        description="fetch the remote; use checkout to move the working tree",
        # Was 600. A read-only verb must finish inside `READONLY_MAX_TIMEOUT_S`, and that
        # invariant is right: a side job runs beside a real one and must not linger. A
        # fetch of a few commits takes seconds. If one ever needs longer than this, the job
        # fails visibly and `scripts/relay_submit.py` refuses the submission -- which is the
        # correct outcome, and strictly better than a 600-second fetch that can only run
        # when the laptop is idle and therefore never runs when the guard needs it.
        timeout_s=110,
        # A side job, so it runs while the main slot is held. `git fetch` writes only to
        # `.git` -- new objects and remote-tracking refs, under git's own lockfiles -- and
        # never touches the working tree, so it cannot disturb a training run reading from
        # it. That is the same property `checkout` and `rebase` lack, and they stay
        # queueing verbs.
        #
        # Why it matters, measured 2026-09-16. `scripts/relay_submit.py` fetches before
        # reading the branch state, because `git status --short --branch` compares against
        # the *local* tracking ref and a laptop that has not fetched prints a clean
        # `## main...origin/main` while being behind. With a 5000-entity job holding the
        # slot, four `pull` jobs sat queued behind it while the `status` verb jumped the
        # queue and answered -- so the guard read a ref no fetch had refreshed and passed a
        # laptop that was a commit behind. That is the exact failure the guard exists to
        # catch, returning through the fix for it. A fetch that cannot run while the
        # machine is busy is a fetch that cannot run when it is needed.
        readonly=True,
    ),
    "checkout": Verb(
        argv=["git", "checkout", "--force"],
        positional=COMMITISH,
        description="move the working tree to a commit or branch",
        timeout_s=600,
    ),
    "reset-hard": Verb(
        argv=["git", "reset", "--hard"],
        positional=COMMITISH,
        description="discard local changes and match a commit",
        timeout_s=600,
    ),
    "suite": Verb(
        argv=[".venv/bin/python", "-u", "scripts/run_m6_suite.py"],
        flags={"--list", "--dry-run", "--smoke", "--force", "--summary-only"},
        opts={"--budget-hours": NUM, "--only": NAMES, "--skip": NAMES, "--from-run": NAMES,
              "--timeout-min": NUM, "--out": PATH_IN_REPO, "--queue": r"m6|relmode"},
        description="the M6 experiment queue",
    ),
    "m6": Verb(
        argv=[".venv/bin/python", "-u", "scripts/run_m6.py"],
        flags={"--quick", "--heldout-single-hop", "--keep-tokens", "--no-mech", "--no-redundancy", "--transfer-world"},
        opts={"--seeds": NAMES, "--steps": NUM, "--batch": NUM, "--slot": NUM, "--entities": NUM,
              "--towns": NUM, "--values": NUM, "--qc-entities": NUM, "--aug-per-town": NUM,
              "--mode": r"pooled|slots", "--relation": r"classifier|slot", "--hop-form": r"mlp|additive|factored",
              # `residual` added 2026-09-10: the frozen projection plus the trained head,
              # which is the arm `docs/log/quantisation.md` argues for. `--rel-weight` is
              # its mixing ratio and NUM already admits one or two decimals.
              "--rel-mode": r"trained|frozen|anchored|residual", "--rel-weight": NUM,
              # The subject slot's own view, added 2026-09-12 after slot_redundancy found
              # the slot was a near-copy of the topic slot (cosine 0.807 against a 0.082
              # floor). 0 is the default and leaves every earlier result bit-identical.
              "--w-subject": NUM,
              # The deletion test for the fourth slot, added 2026-09-13 after the
              # subject-view intervention failed: cos(topic, subject) only reached 0.725
              # from 0.807 and the slot got better at the entity, so the two carry the same
              # thing. `topic` makes the factored store key read the topic slot instead.
              "--store-slot": r"subject|topic",
              "--held-out-relations": NUM, "--held-out-relation-names": NAMES, "--preset": r"cpu|gpu|gpu-large",
              "--tokens-on": r"auto|gpu|cpu|disk", "--transfer-entities": NUM,
              # `--save-model` was in the script since it was written and was never passed,
              # which is why every cross-slot question cost a retrain: `save_model': None` in
              # all eight M6 reports, and checkpoints/ held only m1 and m5. PATH_IN_REPO
              # already admits checkpoints/.
              "--save-model": PATH_IN_REPO,
              "--md": PATH_IN_REPO, "--json": PATH_IN_REPO},
        description="one M6 run",
    ),
    "m7": Verb(
        # The depth milestone's trained chain and its multi-world loop. Both are GPU
        # work that has been running on the VPS at 1.8 steps/s for want of a verb.
        argv=[".venv/bin/python", "-u", "scripts/run_m7.py"],
        flags={"--quick", "--transfer-world"},
        opts={"--seeds": NAMES, "--steps": NUM, "--batch": NUM, "--slot": NUM,
              "--regions": NUM, "--towns-per-region": NUM, "--districts-per-town": NUM, "--values": NUM,
              "--held-out-frac": NUM, "--mode": r"pooled|slots",
              "--md": PATH_IN_REPO, "--json": PATH_IN_REPO},
        description="one M7 chain run on the depth world",
    ),
    "m7-loop": Verb(
        argv=[".venv/bin/python", "-u", "scripts/run_m7_multi.py"],
        flags={"--quick", "--no-curriculum"},
        opts={"--seeds": NAMES, "--n-worlds": NUM, "--alt-share": NUM, "--slots-steps": NUM,
              "--loop-steps": NUM, "--batch": NUM, "--slot": NUM, "--hidden": NUM,
              "--regions": NUM, "--towns-per-region": NUM, "--districts-per-town": NUM, "--values": NUM,
              "--max-steps": NUM, "--eval-max-steps": NUM, "--train-depths": NAMES, "--w-first": NUM,
              "--lambda-p": NUM, "--beta": NUM, "--lr": RATE, "--held-out-frac": NUM,
              "--md": PATH_IN_REPO, "--json": PATH_IN_REPO},
        description="the M7 latent loop trained across a pool of worlds",
    ),
    "sleep": Verb(
        argv=[".venv/bin/python", "-u", "scripts/run_m4_sleep.py"],
        flags={"--quick"},
        opts={"--seeds": NAMES, "--steps": NUM, "--worlds": NAMES, "--memories": NAMES,
              "--policies": NAMES, "--sleep-every": NAMES, "--replay-budget": NUM,
              # 0 means every core. The grid is independent per point and ran serially, so
              # 675 runs took twenty minutes of one core while eleven idled.
              "--workers": NUM,
              "--md": PATH_IN_REPO, "--json": PATH_IN_REPO},
        description="the M4 sleep-policy sweep",
    ),
    "m2": Verb(
        # Repointed 2026-09-16 (register F17): this named `scripts/run_m2.py`, which has
        # never existed, so every `jobctl run m2` died on the laptop before it started. The
        # script is run_m2lite.py, and repointing it showed the option list was fiction too:
        # `--quick`, `--stores`, `--worlds` and `--md` are not options of that script, and
        # `--json` is a switch that prints to stdout, not a path (it was allowlisted as
        # PATH_IN_REPO, so a valid `--json runs/m2.json` would have been accepted here and
        # then rejected by argparse there). What is left is what the script actually takes.
        # There is no `--md`, so this verb's output is the relay's captured stdout; giving
        # run_m2lite.py a report writer is a change to the script, with its own note.
        # `tests/test_relay_verbs.py` now opens the file, so this cannot drift again.
        #
        # What that test does *not* cover, so nobody reads a green board as more than it is:
        # it compares option names and flag-versus-value kinds, never a pattern here against
        # the script's `type=` or `choices=`. `--seeds` is NAMES, which admits letters, while
        # run_m2lite.py declares `type=csv_list(int)`, so `--seeds abc` passes this allowlist
        # and dies in argparse on the laptop -- the same shape as the `--json` mismatch above,
        # one level down. Pinned by test_the_checker_cannot_see_a_value_the_script_s_type_
        # will_reject; narrowing NAMES for numeric options would close it.
        argv=[".venv/bin/python", "-u", "scripts/run_m2lite.py"],
        flags={"--json"},
        opts={"--seeds": NAMES, "--steps": NUM},
        description="the M2 fast-memory comparison (run_m2lite.py); --json prints to stdout",
    ),
    "knowedit": Verb(
        argv=[".venv/bin/python", "-u", "scripts/run_knowedit.py"],
        flags={"--quick"},
        opts={"--subset": r"ZsRE|wiki_recent|wiki_counterfact", "--n-edits": NUM,
              "--learners": NAMES, "--probe-points": NAMES, "--probes-per-edit": NUM,
              "--seed": NUM, "--md": PATH_IN_REPO, "--json": PATH_IN_REPO},
        description="KnowEdit under sequential editing",
    ),
    "gate": Verb(
        argv=[".venv/bin/python", "-u", "scripts/run_m3_gate.py"],
        flags={"--quick", "--no-torch"},
        opts={"--seeds": NAMES, "--steps": NUM, "--gates": GATE_NAMES, "--lengths": NAMES,
              "--adapter-steps": NUM, "--sim-threshold": NUM, "--recurrence-k": NUM,
              "--probe-size": NUM, "--tolerance": NUM, "--ghost-entities": NUM,
              "--md": PATH_IN_REPO, "--json": PATH_IN_REPO},
        description="the M3 gate comparison on the stream, the hard-noise stream and BABILong",
    ),
    "gate-ceiling": Verb(
        # `.venv/bin/python`, not `python3`. The script is numpy-only and needs no torch, which
        # made bare `python3` look right; the laptop's system interpreter has no numpy either,
        # so it died on import. Every compute verb in this table uses the venv and this one is
        # not the exception it looked like.
        argv=[".venv/bin/python", "-u", "scripts/run_gate_ceiling.py"],
        opts={"--workers": NUM, "--gates": GATE_NAMES, "--worlds": NAMES, "--seeds": NAMES,
              "--sim-threshold": NUM, "--density-k": NUM, "--density-quantile": NAMES,
              "--density-warmup": NUM, "--density-ring": NUM, "--recurrence-k": NUM,
              "--recurrence-window": NUM, "--miss-rate": NUM,
              "--md": PATH_IN_REPO, "--json": PATH_IN_REPO},
        description="best precision any threshold on each gate score could reach, swept over recall",
    ),
    "longmemeval": Verb(
        argv=[".venv/bin/python", "-u", "scripts/run_longmemeval.py"],
        flags={"--quick", "--residual", "--evidence-only", "--per-question"},
        opts={"--split": r"oracle|s|m", "--granularity": r"turn|session|both", "--ks": NAMES,
              "--retrievers": NAMES, "--limit": NUM, "--seed": NUM, "--breakdown-k": NUM,
              # The encoder-era question (P6's recorded kill test for the borrowed-key line)
              # needs a second encoder in the same shape as the first, and the script has
              # taken --model since it was written; only this table stood in the way.
              "--model": MODEL_ID,
              # `encoder-trained` and `hybrid` need a training world, and the split that
              # supplies it is a separate choice from the split being scored. The default is
              # `oracle`, and on 2026-09-16 that failed on the laptop in eight seconds: the
              # laptop carries `longmemeval_s.json` and the VPS carries
              # `longmemeval_oracle.json`, each missing the other. Training from the split
              # being scored is the better experiment anyway -- the oracle split is the easy
              # subset, and honesty here rests on the question-id holdout rather than on the
              # splits differing, which is what `longmemeval.assert_no_training_leak` checks
              # before any row is computed.
              "--train-split": r"oracle|s|m",
              "--holdout-frac": NUM, "--adapter-steps": NUM, "--hybrid-weight": NUM,
              "--train-questions": NUM,
              # The adapter recipe. Three departures from what the field does, each its own
              # token so the grid that attributes the win is expressible from here.
              "--adapter-batch": NUM, "--slot-dim": NUM, "--lam": NUM, "--adapter-hidden": NUM,
              "--objective": r"mse|infonce|listkl", "--temperature": NUM,
              "--teacher-temperature": NUM, "--candidates": NUM, "--queries": NUM,
              "--adapter-placement": r"both|query", "--hard-negatives": NUM,
              "--fusion-alphas": UNIT_LIST,
              "--md": PATH_IN_REPO, "--json": PATH_IN_REPO, "--save-adapter": PATH_IN_REPO,
              "--dump-scores": PATH_IN_REPO},
        description="LongMemEval retrieval track; `--retrievers encoder` is the one that needs the GPU",
    ),
    "templama": Verb(
        argv=[".venv/bin/python", "-u", "scripts/run_templama.py"],
        flags={"--quick"},
        opts={"--split": r"train|val|test", "--years": NAMES, "--relations": NAMES,
              "--learners": NAMES, "--limit": NUM, "--threshold": NUM, "--seed": NUM,
              "--md": PATH_IN_REPO, "--json": PATH_IN_REPO},
        description="TempLAMA change points; `--learners two-stage` is the one that needs the GPU",
    ),
    # The first verb migrated to a single declaration (2026-09-18). Its flags and patterns are
    # derived from `specs.BABILONG`, which is the same list `scripts/run_babilong.py` builds its
    # argparse from, so the two cannot disagree. The history that used to live in this entry's
    # comments is on the individual `Arg`s in `specs.py`.
    "babilong": Verb(
        argv=[".venv/bin/python", "-u", "scripts/run_babilong.py"],
        spec=specs.BABILONG,
        description="BABILong qa1 at the given context lengths",
    ),
    "decoder-probe": Verb(
        # Calibrates the decoder against a known-null latent before anything is built on
        # it. `--lm` and `--encoder` are model ids, which contain `/` and `.` and so cannot
        # use NAMES; MODEL_ID is theirs.
        argv=[".venv/bin/python", "-u", "scripts/run_decoder_probe.py"],
        flags={"--quick"},
        opts={"--arms": NAMES, "--items": NUM, "--train-frac": NUM, "--steps": NUM,
              "--batch": NUM, "--score-items": NUM,
              "--mem-tokens": NUM, "--hidden": NUM, "--lr": RATE, "--seeds": NAMES,
              "--lm": MODEL_ID, "--encoder": MODEL_ID, "--device": r"auto|cpu|cuda",
              "--md": PATH_IN_REPO, "--json": PATH_IN_REPO},
        description="is decoder reconstruction the latent, or the projection's memory?",
    ),
    "job": Verb(
        # The verb that ends the allowlist tax (2026-09-18). Its one argument is the path of a
        # JSON config committed under `configs/`; the script names, their arguments and the
        # outputs all travel inside that committed file, so a new script flag needs no edit here
        # and no agent reinstall -- the thing that failed five times in production and 23 more
        # times latently (`docs/log/audit-2026-09-18.md`).
        #
        # Trust added: none. `tests`, `suite` and every compute verb already run checkout code as
        # this user, so whoever can push a config could already push a script. What a hub that
        # someone else controls can send is still only a path matching the pattern below:
        # `validate()` refuses `..` in every argument, so `configs/../x.json` cannot leave the
        # directory, and no option exists but `--dry-run`. `scripts/run_job.py` checks the path
        # again, validates the whole config before running anything, and holds the config's
        # `env` to a short fixed list so it cannot change what code runs by way of PYTHONPATH.
        argv=[".venv/bin/python", "scripts/run_job.py"],
        flags={"--dry-run"},
        positional=r"configs/[A-Za-z0-9_][A-Za-z0-9_./-]*\.json",
        description="run a committed configs/<name>.json: its steps, a manifest, optional publish",
    ),
    "chat": Verb(
        # The assistant, run on the laptop and talked to from the VPS (2026-09-20, decision 21).
        # The whole command line is here and nothing is on the wire: this verb takes no option
        # and no positional, so a hub that someone else controls can start exactly this one
        # configuration -- the checkpoint, the write gate and the memory file below -- and
        # nothing else. It is the shipped assistant's line from `README.md` ("The shipped
        # assistant", row A14, 2026-09-28: the call-enabled Qwen3 reader with the binding check)
        # with `-u` added, as every compute verb in this table names `.venv/bin/python`. Its
        # memory is a new file because a memory is bound to the encoder that wrote it.
        #
        # `stdin=True` is what is new: the agent gives this child a pipe and an `input` message
        # writes one line into it. The job ends on `/quit`, when its input closes, or at the
        # timeout; six hours because a conversation is idle most of its life, and the models are
        # loaded once at the start of it. Not read-only: it holds the GPU.
        argv=[".venv/bin/python", "-u", "scripts/chat.py",
              "--checkpoint", "checkpoints/mind-reader-qwen3-call.pt",
              "--worth", "checkpoints/mind-worth.npz",
              "--answerer", "reader", "--assistant", "--bridge-lm", "self", "--phrase", "--correct", "snap",
              "--history", "6", "--k", "4", "--max-new-tokens", "24",
              "--hops", "learned", "--hop-k", "2", "--hop-min-sim", "0.1", "--hop-when", "during",
              # Decision 49 FIRED 2026-10-23 (row A55's test, verified): shape T -- the text-trained
              # reader with its own call and fetch -- is the chat reader. C (=T) scored ahead of S, not
              # below (McNemar p 8e-5), so the verb moves to T (`docs/plan/endgame.md`, decision 49 and
              # its 2026-10-24 move; the verified line is configs/a54c-t.json step 3). T's own call tau
              # is a54a's (row A54a's dev step), not the latent reader's a31: the two readers calibrate
              # their during-call fire separately. Everything else below is S's line unchanged.
              "--hop-fire", "call:@docs/log/a54a-call-tau.json", "--hop-place", "rebuild", "--hop-max", "1",
              "--bridge-max-seconds", "1.8", "--bind-check",
              # Row A39 (2026-09-30): room to talk. A chat reply is streamed as it is decoded with
              # no clock on it (the 1.8 s above still holds for the ask route's phrasing), and the
              # chat window is whole turns within 1,536 tokens. `jobctl chat` finds the prompt by
              # "\n> " for this reason: streamed code can end a piece in "a > ".
              # Row A39 v2 (2026-10-01, passed: docs/log/a39v2-long.json): up to 2,048 tokens with
              # the loop stop; `jobctl chat`'s turn wait counts silence, so a ~62 s reply is
              # followed to its end. Row A41 v1 (decided to ship as an improvement; it fails its
              # own per-cell bars): a message carrying a task, a general question or several lines
              # goes to chat whole instead of sentence by sentence (docs/plan/endgame.md, A41).
              # Row A41 v1.1 (2026-10-02, shipped as an improvement; it fails its own 0.95 bar at 0.917):
              # v1 plus a whole-message task-request detector, so "show me how…", "walk me through…" and
              # "how would I … in Swift" reach chat; 0 A1-A3 routes change, dev and test templates.
              # Row A38 step 6 (both halves passed, 2026-10-02): the chat route thinks, and a block still
              # open after 1,536 tokens is closed with Qwen's own early-stop sentence, the 2,048 tokens
              # kept whole for the answer. Benchmarks pooled 0.772 against about 0.68 for the line before;
              # not cut 1.00, first byte 1.59 s, ask and tell turns identical. It replaces --loop-stop,
              # which chat.py refuses beside --think.
              # Row A41 v1.2 (shipped 2026-10-03 as an improvement; it fails its own 0.95 bar at 0.60): v1.1
              # plus a task continued by a cue ("Now day two, carrying on…") sent to chat whole, 0.35 of
              # held-out continuations against v1.1's 0.20, with 0 A1-A3 route changes and 0 held-out regressions.
              "--stream", "--bridge-chat-max-new-tokens", "2048", "--think", "--think-budget", "1536",
              # Row A41 v1.2 (a task continued by a cue), shipped 2026-10-03, is the shipping router.
              # A62 shipped v1.3 here on 2026-10-25 (decision 58) and it was REVERTED the same day
              # (decision 62): v1.3's recall probe reroutes memory questions chat->ask, but on exactly
              # the 60 A55-test probes it reroutes, the chat route answers better than the ask route
              # (40 vs 30 of 56 answerable, McNemar p 0.035, E1 -0.029; docs/log/a62-answers.json).
              # v1.3 stays a rule in system.py (whole_turn_plan_v13), just not the shipped default.
              # Decision 64 (2026-10-26): the ask route is decision 63's simple route (`jepa.mind.simple`: every
              # exchange kept word for word in <memory>.exchanges.jsonl, R3's dense + BM25 search, the base model
              # with thinking and the decline line), routed by v1.4 at the routing study's floor
              # (system.SIMPLE_PROBE_FLOOR; docs/log/a55-routing-{dev,test}.json). Gate (b) failed as registered,
              # P4 under R3 alone by more than the margin, and it ships because it beats the line before on A55 dev
              # judged (docs/log/a55-simple-dev-judged.json, docs/log/a55-product-dev-near.json). On its first open
              # beside this memory file the store is begun from its told archive (chat.seeded_store); tells from
              # before the archive (2026-10-04) stay in the latent memory, which the chat route still reads.
              # Decision 65 (2026-10-26, P5): a chat turn is shown the store's own words in place of the latent
              # memory's reconstructions of what was told (system.Mind._simple_notes), whenever its recall shows any.
              # Judged on A55 dev it holds NEAR_JUDGED, which P4 failed, and beats P4 paired, by a margin resting on
              # one label the judges called hard (docs/log/a55-simple-dev-p5-paired.json, cross_round.flips).
              "--whole-turn", "v1.4", "--memory-mode", "simple", "--chat-notes", "simple", "--history-tokens", "1536",
              # Row A33's self-memory (--self-memory --self-verbatim --self-bind --self-route v4) shipped
              # here on 2026-10-02 and was taken out the same day: the chat route's self slot showed a
              # past reply as a 48-token latent reconstruction (docs/plan/endgame.md, "A33 self-memory
              # rolled back"). A33 v5 (back 2026-10-03) shows the stored words instead (--self-chat
              # verbatim): A37a's held-out task resumed 0.35 against 0.075 without it and the ceiling's
              # 0.475, +0.097 s a chat turn; long answers not cut 1.00; A1-A3 guard in
              # docs/log/a33v5-guard.json.
              "--self-memory", "--self-verbatim", "--self-bind", "--self-route", "v4", "--self-chat", "verbatim",
              # Row A42 v2 (passed its held-out test 2026-10-03, docs/log/a42v2.json): `/paste`, the block's
              # lines, then `/end` keeps a block word for word, every line an entry with its words (a table row
              # with its header), and a question that recalls any of them is shown the paste's lines in order
              # ("document"). Single items 0.967 [0.95, 0.98] against the ceiling's 0.975 and the floor's
              # 0.004; abstain recall 0.73 (ceiling 0.55). A conversation with no paste runs exactly as without
              # it (A42 v2's guard: 0 differences over 2,400 A1-A3 replays).
              "--paste-mode", "document",
              # Row A43 v2 (passed its held-out test 2026-10-03, docs/log/a43v2.json): a turn whose pieces all
              # went to memory keeps its acknowledgement ("Noted.") as the opening and is then answered by the
              # chat route on the whole message with the history. Responsive 0.842 [0.775, 0.90] against
              # today's line 0.025 and the plain model with the whole conversation 0.80; "Noted." alone 0 of
              # 120. Stored memory is unchanged (0 differences over 1,200 A1-A3 replays).
              "--answer-tells", "v2",
              # Decision 38's told-text archive ("Memory continuity"; built 0e9d16a, shipped 2026-10-04): every told
              # entry also keeps the sentence its latents were encoded from, in the memory file, and no route reads
              # it -- no answer, no /why, no prompt. Its one use is to re-encode the user's memory when the reader
              # changes (scripts/memory_export.py writes it out); it goes with its entry when that is forgotten,
              # superseded, merged or evicted, and only what is told from now on is covered. Guard
              # (docs/log/told-archive-guard.json): 0 differences in routes, writes, recalls, answers, replies or
              # prompts over all 600 A1-A3 episodes, on v1.2 alone and with this line's A43 v2, A42 v2 and A33 v5;
              # all 174,998 archived sentences re-encode to their entries' latents bit for bit; 54 bytes an entry.
              # It was to ship after A45's runs, whose harness pinned this line. A45 v2 is rebuilt after A46 instead
              # (decision 39, 2026-10-04), and A46 makes a reader swap likely: that swap is when the archive is
              # what saves the user's memories.
              "--keep-told-text",
              # Row A38 step 9 (passed 2026-10-04, docs/log/a38-step9.json; shipped by decision 40): a task turn that
              # recalls nothing and is not about the user is asked with no system message, the turn and its history
              # alone, as plain Qwen3 is asked: any system message costs Qwen3-1.7B's thinking (step 8's causal
              # control, 30 of 30). A task about the user (system.about_the_user: a first-person word, or "you" before
              # a verb of remembering) keeps step 6's prompt and its honesty rule, which steps 7 and 8 found is what
              # keeps the model from inventing a user's life; every other turn is asked as before. On step 6's 1,164
              # items (mc_alt): GSM8K+HumanEval +0.061 [+0.023, +0.098] over step 6, pool 0.789 against plain Qwen3
              # thinking's 0.795; guards (a) long answers, (c) A1-A3, (d) personal and (d') impersonal requests and
              # (e) identity hold. Limits: +0.061 is a fresh-memory figure -- it acts only when recall shows nothing,
              # so once the memory holds things most task turns recall something and keep the system message. It was
              # to ship after A45's runs, whose harness pinned this line; decision 39 holds A45 back, so that reason
              # is gone (decision 40).
              "--no-system-on-impersonal-tasks",
              "--attr-check", "--attr-path", "checkpoints/mind-attr.npz",
              "--attr-tau", "@docs/log/a14-attr-tau-prime.json",
              # `--no-tools`, and it **stays**. It went on before row A17 was measured, because
              # one of the six tools deletes memory entries and the live assistant is the user's
              # own memory file. A17 then measured the loop and vindicated the pin: one call in
              # thirty turns, and it was `forget` on an id the model invented, which deleted the
              # wrong entry and reported success. Since 2026-09-21 the flag is also the script's
              # own default, so this is belt and braces rather than the only guard; it is kept
              # because this verb is the path to a real memory file and says so out loud.
              # Decision 49's shape T (see the hop-fire note above): --reader text hands the ask route
              # to the text-trained reader (T17, checkpoints/mind-reader-qwen3-text-call.pt, built on the
              # latent reader's own base weights with a read, a query and a call head), --text-reads own
              # so T17's own call decides at the answer cue and its own query fetches (the latent reader
              # only writes and reconstructs), --checks-read words so the binding check reads the entries'
              # words. The latent --checkpoint stays: T17 shares its base weights and the write gate is
              # unchanged. Flags placed exactly as the verified line configs/a54c-t.json step 3 ran them
              # (after --no-tools). Bar E still fails on this line (A55: answerable-reasonable 0.593 <
              # 0.70); T ships because it is the better of the two readers, not because the product is done.
              "--device", "cuda", "--no-tools",
              "--reader", "text", "--text-checkpoint", "checkpoints/mind-reader-qwen3-text-call.pt",
              "--text-reads", "own", "--checks-read", "words",
              # The heat guard (2026-10-25, the user: "just dont melt it"): decoding pauses while the CPU is at
              # or over 93 °C, until 85, and stops on a sustained 97 or any 99 (thermal_probe.ThermalGovernor on
              # the reader's model, which the self bridge shares). Every long laptop job ran under it; the
              # assistant was the one generator without it. It changes no reply, only when tokens come.
              "--thermal-guard",
              "--memory", "runs/chat-memory-qwen3-call.npz"],
        stdin=True,
        timeout_s=6 * 3600,
        description="talk to the one-model assistant on the laptop; lines arrive through `jobctl send`/`chat`",
    ),
    "coder-server": Verb(
        # opencode's coder (`docs/plan/opencode-scope.md`, "The stack"; the user, 2026-11-05: "can we connect
        # it to opencode? would be cool"). `scripts/coder_server.py` launches llama-server on decision 119's
        # runtime (MiniCPM5-2B q8_0 + the DSpark drafter, one 20,608-token slot) and serves an OpenAI-compatible
        # /v1/chat/completions with tools on 127.0.0.1:8095, where opencode on this laptop connects. Like `chat`,
        # nothing is on the wire: no option and no positional, so a hub can start exactly this configuration.
        # Not read-only: it holds the GPU, so it stops itself after 20 quiet minutes (--idle-minutes) and the
        # research queue gets the GPU back; six hours is the backstop.
        argv=[".venv/bin/python", "-u", "scripts/coder_server.py", "--serve", "--idle-minutes", "20"],
        timeout_s=6 * 3600,
        description="opencode's coder: an OpenAI endpoint with tools on 127.0.0.1:8095 (MiniCPM5 q8_0 + DSpark)",
    ),
    "env": Verb(
        # What the laptop has, asked before a job is written instead of learnt from its
        # traceback: package versions (read from metadata, nothing heavy is imported), whether
        # torch sees the GPU, VRAM from nvidia-smi rather than from a CUDA context of its own --
        # this runs beside a training job on a 6 GB card -- free RAM and disk, and the models in
        # the Hugging Face cache. No arguments: the script's `--json` is for the
        # `configs/smoke.json` job and is deliberately unreachable here, because a read-only
        # verb writes nothing.
        argv=[".venv/bin/python", "scripts/env_report.py"],
        timeout_s=110,
        readonly=True,
        description="python, torch and transformers versions, CUDA, VRAM, RAM, disk, cached models",
    ),
    "setup-env": Verb(
        # Installs what model code needs beyond numpy from the checkout's own
        # `requirements-gpu.txt`. No arguments, on purpose: a package name on the wire would be
        # arbitrary code at install time, while a committed requirements file is the same trust
        # as a committed script. torch is not in that file -- its wheel is chosen per CUDA
        # version, by hand, once (README) -- so with a working torch present pip leaves it alone.
        # Not read-only: it writes to the venv, so it must not run beside a job importing from it.
        argv=[".venv/bin/python", "-m", "pip", "install", "-r", "requirements-gpu.txt"],
        timeout_s=3600,
        description="pip install -r requirements-gpu.txt into the laptop's .venv",
    ),
    "tests": Verb(
        argv=[".venv/bin/python", "-m", "pytest", "-q", "-p", "no:cacheprovider"],
        flags={"-x"},
        opts={"-k": NAMES},
        timeout_s=3600,
        description="the test suite",
    ),
    "status": Verb(
        argv=["git", "status", "--short", "--branch"],
        timeout_s=60,
        readonly=True,
        description="working tree state",
    ),
    "gpu": Verb(
        argv=["nvidia-smi"],
        timeout_s=60,
        needs_repo=False,
        readonly=True,
        description="GPU state",
    ),
    "temps": Verb(
        # The one thing worth watching from the VPS during a twelve-hour run. It is a
        # script next to the agent rather than in the repo so it reads even when the
        # repository's drive is not mounted, and it needs no root: sysfs, nvidia-smi
        # and the status file the root fan service leaves behind are all readable.
        argv=["python3", f"{LIB_PREFIX}temps.py"],
        timeout_s=30,
        needs_repo=False,
        readonly=True,
        description="CPU and GPU temperatures, fan state and load, from sysfs, nvidia-smi and the jepa-fan status file",
    ),
    "notify": Verb(
        # A desktop notification on the laptop's screen ("pause lifts in 30 minutes"), the user's idea
        # (2026-10-30). This user unit already reaches the owner's session bus, so it is one busctl call
        # with the text as a single argv element: no shell, nothing installed, nothing privileged.
        # Read-only in the relay's sense (quick, touches neither the GPU nor the repo), so it goes during a
        # pause and beside a running job, which is when a heads-up is wanted.
        argv=["python3", f"{LIB_PREFIX}notify.py"],
        flags={"--check"},
        positional=r"[A-Za-z0-9 .,:;!?'()%+=/\-]{1,160}",
        timeout_s=30,
        needs_repo=False,
        readonly=True,
        description="show a desktop notification on the laptop (KDE on Wayland, through the session bus); --check shows nothing",
    ),
    "agent-version": Verb(
        argv=["python3", f"{LIB_PREFIX}selfupdate.py", "--check"],
        timeout_s=60,
        needs_repo=True,
        readonly=True,
        description="which of the installed agent files differ from the checkout",
    ),
    "rebase": Verb(
        # `pull` only fetches and `reset-hard` throws local commits away, so when the
        # laptop has committed its own reports and the VPS has pushed since, there was
        # no way to reconcile them without a person. Autostash so an unrelated dirty
        # file cannot stop it; if it conflicts it stops mid-rebase and `rebase-abort`
        # puts it back, which is why that verb exists beside this one. A rebase onto the
        # fetched ref and not `git pull --rebase`: on this laptop the pull form died with
        # "Cannot rebase onto multiple branches" on every call from 2026-09-19 14:10, with a
        # single `main -> FETCH_HEAD` line in its own output, and a plain rebase never reads
        # FETCH_HEAD's merge heads. It needs `pull` (a fetch) to have run first, which is the
        # order `scripts/relay_submit.py --sync` already keeps.
        argv=["git", "-c", "rebase.autoStash=true", "rebase", "origin/main"],
        timeout_s=600,
        description="replay the laptop's own commits on top of the fetched origin/main (run pull first)",
    ),
    "rebase-abort": Verb(
        argv=["git", "rebase", "--abort"],
        timeout_s=120,
        description="undo a rebase that stopped on a conflict, back to where it started",
    ),
    "restart-agent": Verb(
        # --no-block for the reason in selfupdate.py: this runs inside the unit it is
        # restarting. Separate from update-agent so an install and a restart can be two
        # steps, which is what an agent whose own updater is the thing being replaced
        # needs; also the way to clear a wedged slot without anyone at the keyboard.
        argv=["systemctl", "--user", "--no-block", "restart", "jepa-agent"],
        timeout_s=60,
        needs_repo=False,
        description="restart the agent (non-blocking; the running job survives, KillMode=process)",
    ),
    "update-agent": Verb(
        # Runs from the installed copy, validates the checkout's copies (byte-compile,
        # then the checkout's own agent.py --print-verbs), installs them with .bak
        # files kept, and restarts the user service. The restart kills only the agent
        # (KillMode=process); this job survives and the new agent adopts it. Trust
        # added: none beyond tests/suite, which already run checkout code as this user.
        argv=["python3", f"{LIB_PREFIX}selfupdate.py"],
        # --no-restart installs and stops. Needed whenever the updater itself is what
        # changed: the copy that runs the restart is the OLD one, so the fix does not
        # apply to its own run. Install, then `restart-agent`, and the new updater is in
        # place for every later time.
        flags={"--no-restart"},
        timeout_s=900,
        needs_repo=True,
        description="install tools/relay/*.py from the checkout over the agent, after validating them, and restart it",
    ),
    "fan": Verb(
        # Read-only on purpose. The curve is written by the root jepa-fan service
        # (tools/relay/fan/), which this agent, running with NoNewPrivileges, could not
        # do even if asked. This prints the status file that service leaves behind.
        argv=["cat", "/run/jepa-fan/status.json"],
        timeout_s=60,
        needs_repo=False,
        readonly=True,
        description="fan curve status and current temperatures (written by the root jepa-fan service)",
    ),
    "fan-apply": Verb(
        # Apply a curve pushed to tools/relay/fan/curve.json (which install.sh symlinks to
        # /var/lib/jepa-fan/curve.json) at once, instead of waiting for the 30-min timer. This
        # starts the root oneshot jepa-fan.service over D-Bus; it is authorised for this user and
        # this one unit by the polkit rule fan/install.sh writes -- NOT sudo, which the agent's
        # NoNewPrivileges would block (the same pattern as the doctor's mount units). Type=oneshot,
        # so start blocks until apply has written and verified the EC. Unauthorised where the rule
        # was not installed; the timer still applies the change within 30 minutes.
        argv=["systemctl", "start", "jepa-fan.service"],
        timeout_s=120,
        needs_repo=False,
        description="re-apply the fan curve now from curve.json (root jepa-fan.service, via polkit)",
    ),
    "health": Verb(
        # jepa-doctor's read-only health check (tools/relay/doctorctl.py). Ships beside the
        # agent like temps.py, so it answers when the repo's drive is the thing that is gone,
        # and it runs as the agent's user -- nothing here is privileged.
        argv=["python3", f"{LIB_PREFIX}doctorctl.py", "health"],
        flags={"--logs"},
        timeout_s=120,
        needs_repo=False,
        readonly=True,
        description="the laptop's health: repo drive, kernel errors, agent, failed units, sleep, network, SMART",
    ),
    "fix": Verb(
        # Nudge the repo drive's mount. The helper runs as the agent's user and escalates only
        # through the fixed sudoers allowlist install.sh writes (systemctl/e2fsck on this one
        # drive). A slot-taking verb, not read-only: it mounts. If a job is wedged on the dead
        # drive, cancel it first. ext4 + systemd fstab handle the ordinary case without this.
        argv=["python3", f"{LIB_PREFIX}doctorctl.py", "fix"],
        positional=r"mount-repo",
        timeout_s=600,
        needs_repo=False,
        description="nudge the repo drive's mount (sudo: re-arm the automount, else e2fsck + mount)",
    ),
    "disk": Verb(
        argv=["df", "-h", "."],
        timeout_s=60,
        readonly=True,
        description="free space where the repo lives",
    ),
    "add-checkpoints": Verb(
        argv=["git", "add", "checkpoints"],
        description="stage checkpoints/ so a trained adapter can be brought back from the laptop",
    ),
    "commit-checkpoints": Verb(
        # Deliberately a second pathspec-scoped verb rather than widening `commit-logs`. The
        # safety property of this pair is that the agent can commit exactly two named directories
        # and nothing else, and `--only <path>` is what enforces it: a wider `commit -a` would let
        # any working-tree change on the laptop ride along unseen.
        #
        # Added 2026-09-18 because `--save-adapter` writes to `checkpoints/` and nothing could
        # bring the file back, so G1 -- the off-benchmark transfer test, which needs a trained
        # adapter in hand -- was blocked on transport rather than on science.
        argv=["git", "-c", "user.name=jepa-agent", "-c", "user.email=agent@localhost",
              "commit", "--only", "checkpoints", "-m"],
        positional=r"[A-Za-z0-9 ,.:()/_\-]{1,120}",
        description="commit staged checkpoints; a trained adapter is about 6 MB at 384-d",
    ),
    "commit-logs": Verb(
        # Narrow on purpose: it stages docs/log/ and nothing else, so the worst a hub
        # that someone else controls can do with it is publish run reports. Results
        # otherwise live only on the laptop, which is how a whole evening's numbers came
        # to be read aloud from a terminal on 2026-09-07.
        argv=["git", "-c", "user.name=jepa-agent", "-c", "user.email=agent@localhost",
              "commit", "--only", "docs/log", "-m"],
        positional=r"[A-Za-z0-9 ,.:()/_\-]{1,120}",
        timeout_s=600,
        description="commit whatever is new under docs/log with the given message",
    ),
    "add-logs": Verb(
        argv=["git", "add", "docs/log"],
        timeout_s=300,
        description="stage new run reports, before commit-logs",
    ),
    "push": Verb(
        argv=["git", "push", "origin", "HEAD"],
        timeout_s=600,
        description="publish the committed reports",
    ),
    "show": Verb(
        # tail rather than cat: a report is a few kilobytes and gets printed whole, while
        # a run log can be hundreds of megabytes and would otherwise flood the link.
        argv=["tail", "-c", "40000"],
        positional=r"docs/log/[A-Za-z0-9_./\-]{1,120}",
        timeout_s=60,
        readonly=True,
        description="print the last 40 kB of a file under docs/log/",
    ),
}


def is_readonly(verb: str) -> bool:
    """True when ``verb`` only looks, so it may run beside the one real job.

    Unknown verbs, and ``any``, are not read-only: whatever they turn out to be
    gets the single slot and the full checks.
    """
    spec = VERBS.get(verb)
    return bool(spec and spec.readonly)


ANY = "any"  # only reachable when the agent runs with --allow-any


class Rejected(Exception):
    """The job is not allowed. The message is shown to whoever submitted it."""


def validate(verb: str, args: list[str], allow_any: bool = False) -> list[str]:
    """Return the argv to execute, or raise ``Rejected``.

    Nothing from ``args`` reaches a shell, and nothing reaches argv unless it
    matched a pattern in the table above.
    """
    if verb == ANY:
        if not allow_any:
            raise Rejected("the 'any' verb needs an agent started with --allow-any")
        if not args:
            raise Rejected("nothing to run")
        return list(args)
    if verb not in VERBS:
        raise Rejected(f"unknown verb {verb!r}; known: {', '.join(sorted(VERBS))}")
    spec = VERBS[verb]
    if len(args) > MAX_ARGS:
        raise Rejected(f"at most {MAX_ARGS} arguments")
    out = list(spec.argv)
    i = 0
    while i < len(args):
        a = args[i]
        if not isinstance(a, str) or len(a) > MAX_ARG_LEN:
            raise Rejected("argument too long")
        if "\x00" in a or "\n" in a:
            raise Rejected("argument contains a control character")
        if ".." in a:
            # The path patterns allow dots, so without this "docs/log/../../etc/shadow"
            # would match the `show` verb's positional and be handed to tail.
            raise Rejected("argument contains '..'")
        if "@lib" in a:
            # "@lib/x" is the table's way of naming a file beside the agent, and the
            # agent rewrites it to a path in its own directory. That spelling must
            # never arrive from a caller, or a positional could be steered there.
            raise Rejected("argument contains '@lib'")
        if a in spec.flags:
            out.append(a)
            i += 1
            continue
        if a in spec.opts:
            if i + 1 >= len(args):
                raise Rejected(f"{a} needs a value")
            value = args[i + 1]
            if not re.fullmatch(spec.opts[a], value):
                raise Rejected(f"value {value!r} is not allowed for {a}")
            out += [a, value]
            i += 2
            continue
        if a.startswith("-"):
            allowed = sorted(spec.flags | set(spec.opts))
            raise Rejected(f"option {a!r} is not allowed for {verb}; allowed: {', '.join(allowed) or 'none'}")
        if spec.positional is None:
            raise Rejected(f"{verb} takes no positional arguments")
        if not re.fullmatch(spec.positional, a):
            raise Rejected(f"positional argument {a!r} is not allowed")
        out.append(a)
        i += 1
    return out


def describe() -> str:
    lines = ["verb        args                                        what it does"]
    for name, v in sorted(VERBS.items()):
        allowed = " ".join(sorted(v.flags | set(v.opts))) or ("<commit>" if v.positional else "")
        tag = " [read-only, runs alongside a job]" if v.readonly else ""
        # Which verbs take input, so `jobctl verbs` says where `send` can be aimed without
        # anyone reading this file.
        tag += " [reads input: jobctl send / jobctl chat]" if v.stdin else ""
        lines.append(f"{name:<11} {allowed[:43]:<43} {v.description}{tag}")
    return "\n".join(lines)


def quote(argv: list[str]) -> str:
    """For the audit log only. Never fed back into a shell."""
    return " ".join(shlex.quote(a) for a in argv)


__all__ = ["ANY", "LIB_PREFIX", "MAX_ARGS", "MAX_INPUT_LEN", "READONLY_MAX_TIMEOUT_S", "SIDE_MAX",
           "Rejected", "VERBS", "Verb", "describe", "is_readonly", "quote", "validate"]
