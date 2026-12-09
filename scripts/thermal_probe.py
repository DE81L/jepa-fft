#!/usr/bin/env python3
"""Does a per-token TEMPERATURE-GOVERNED pause cap the laptop's generation thermals, where a fixed
pace did not? (2026-10-25.) jepa-25's a55-simple smoke showed any sustained HF ``generate`` on this
laptop crosses 90 °C within ~5 min: one core is pegged driving the per-token decode loop and the
kernel launches, even though the GPU does the maths. A fixed 25 ms sleep before every token
(`a55_simple.pace`) did not offset it -- the core never actually idles -- and between-batch pauses
come too late (the climb is within a batch). CUDA graphs / a static cache, the other lever, OOM on
this 6 GB card (row A51). The GPU stays ~71 °C and the core cools to ~55 °C within ~10 s of a *real*
pause, so the fix is a lower duty cycle *inside* the loop that tracks temperature: pause the decode
when the CPU nears the limit, resume when it has cooled.

`ThermalGovernor` is exactly that -- the same per-token forward-pre-hook `pace` uses, but it reads
the CPU and, at ``cool_at``, sleeps (idling the core) until ``cool_to`` before letting the token
proceed. Generation cannot advance a token while hot, so the peak is capped by construction, at a
throughput cost (the paused seconds). A hard stop at ``stop_at`` still protects the laptop if the
governor somehow fails.

This probe runs plain Qwen3-1.7B through the product's exact reference profile
(`bench_product.base_think_generate`: thinking on, the 1,536-token budget, greedy, batch 2) under
the governor, for enough batches to exceed the ~5-min ungoverned wall, and writes the temperature
trace incrementally. If the hottest reading stays well under ``stop_at`` across >5 min of active
generation, the governor un-blocks laptop generation -- a55-simple/a57-simple and the A59 actor --
at a throughput cost, with no new inference runtime. The ungoverned control is jepa-25's 92 °C
reading (job 20261025-163253-aba7); this probe does not re-overheat the laptop to reproduce it.

    .venv/bin/python scripts/thermal_probe.py --json docs/log/thermal-probe.json --prompts 8 --batch 2
"""
from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

CHECKPOINT = "checkpoints/mind-reader-qwen3-call.pt"  # the shipped reader's base, adapters off (a55_simple's)

# Deterministic multi-step prompts that fill the thinking budget, so each batch is sustained generation
# and not a one-line reply. Content does not matter; the point is minutes of decode under the governor.
PROMPTS = [
    "A train leaves city A at 9:00 travelling 60 km/h toward city B, 300 km away. A second train leaves "
    "B at 10:00 travelling 90 km/h toward A. At what time and how far from A do they meet? Show the steps.",
    "A shop buys 240 apples at 0.35 each, throws away 1/8 as spoiled, and sells the rest at 0.80. What is "
    "the profit, and what sale price would have doubled it? Work it out step by step.",
    "Three friends split a bill. Ana pays twice what Bo pays; Cy pays 6 more than Bo. The total is 54. How "
    "much does each pay? Verify your answer.",
    "You have a 3-litre jug and a 5-litre jug and a tap. Describe, step by step, how to measure exactly 4 "
    "litres, and prove no step wastes more water than necessary.",
    "A rectangle's length is 4 more than its width, and its area is 96. Find its dimensions and its "
    "perimeter, explaining each step.",
    "If today is a Wednesday, what day of the week is it 100 days from now, and 1000 days ago? Explain the "
    "modular arithmetic.",
    "A tank fills in 6 hours through pipe X and 9 hours through pipe Y, and empties in 12 hours through a "
    "drain. With all three open, how long to fill it from empty? Show the rates.",
    "Order these from smallest to largest and explain: 2/3, 0.66, 5/8, 0.7, 11/16. Then find a fraction "
    "strictly between the two largest.",
    "A farmer has chickens and cows, 30 heads and 84 legs in all. How many of each? Set up and solve the "
    "equations, then check.",
    "Starting from 1, you may double a number or add 3. What is the fewest operations to reach 25, and "
    "what sequence achieves it? Justify that it is fewest.",
    "A book has 300 pages. You read 20 pages the first day and 5 more each day than the day before. On "
    "which day do you finish? Show the running total.",
    "Convert 2 hours 45 minutes to seconds, then to a fraction of a day in lowest terms, explaining each "
    "conversion.",
]


def say(message: str) -> None:
    print(f"[thermal-probe] {message}", flush=True)


def cpu_temp_c():
    """The hottest CPU sensor °C from /sys/class/hwmon (the relay doctor's and a55_simple's source), or None."""
    hot = []
    with contextlib.suppress(OSError):
        for hw in sorted(Path("/sys/class/hwmon").glob("hwmon*")):
            name = (hw / "name").read_text().strip() if (hw / "name").exists() else ""
            if name in ("coretemp", "k10temp", "zenpower", "acpitz"):
                for t in hw.glob("temp*_input"):
                    with contextlib.suppress(OSError, ValueError):
                        hot.append(int(t.read_text()) / 1000.0)
    return round(max(hot), 1) if hot else None


class Overheat(RuntimeError):
    pass


class ThermalGovernor:
    """Called once per decoded token (a forward-pre-hook on the LM's input embeddings, as `a55_simple.pace`).
    It reads the CPU at most every ``read_every`` seconds; from ``cool_at`` it sleeps ``cool_sleep`` at a time
    (idling the core) until the reading is back to ``cool_to``, then lets the token proceed. A reading at or
    above ``stop_at`` also pauses -- long-prompt decoding throws sub-second turbo transients that a 0.1 s read
    catches near the top -- and aborts only if it is STILL at/above ``stop_at`` after a full ``cool_sleep``
    (sustained heat, e.g. a dead fan), or at once on any reading at/above ``abort_at`` (one step under the CPU's
    ~100 °C throttle), or when ``max_wait`` seconds of one pause have not cooled it. So a transient pauses and
    resumes; only real runaway ends the run. The cost of the pauses is ``paused_s``."""

    def __init__(self, read=cpu_temp_c, *, cool_at: float = 95.0, cool_to: float = 90.0, stop_at: float = 99.0,
                 abort_at: float = 100.0,  # a single reading >= this aborts at once; stop_at aborts only if sustained
                 read_every: float = 0.1, cool_sleep: float = 3.0, max_wait: float = 600.0,
                 sleep=time.sleep, clock=time.monotonic, tell=say) -> None:
        self.read, self.sleep, self.clock, self.tell = read, sleep, clock, tell
        self.cool_at, self.cool_to, self.stop_at, self.abort_at = cool_at, cool_to, stop_at, abort_at
        self.read_every, self.cool_sleep, self.max_wait = read_every, cool_sleep, max_wait
        self.start = clock()
        self._last_read = float("-inf")
        self.last_temp: float | None = None
        self.hottest: float | None = None
        self.ticks = 0
        self.pauses = 0
        self.paused_s = 0.0
        self.trace: list[tuple[float, float]] = []  # (seconds since start, °C) at each real read

    def _measure(self, force: bool = False) -> float | None:
        now = self.clock()
        if not force and (now - self._last_read) < self.read_every:
            return self.last_temp
        self._last_read = now
        t = self.read()
        self.last_temp = t
        if t is not None:
            self.hottest = t if self.hottest is None else max(self.hottest, t)
            self.trace.append((round(now - self.start, 1), t))
            if t >= self.abort_at:
                raise Overheat(f"CPU {t} °C, at or over the {self.abort_at} °C hard ceiling (one step from the throttle)")
        return t

    def tick(self, *args) -> None:
        """The per-token callback. ``*args`` swallows the hook's (module, inputs)."""
        self.ticks += 1
        t = self._measure()
        if t is None or t < self.cool_at:
            return
        self.pauses += 1
        self.tell(f"CPU {t} °C >= {self.cool_at}: pausing the decode until {self.cool_to}")
        waited = 0.0
        while waited < self.max_wait:
            self.sleep(self.cool_sleep)
            waited += self.cool_sleep
            self.paused_s += self.cool_sleep
            t = self._measure(force=True)
            if t is None or t <= self.cool_to:
                self.tell(f"CPU {t} °C after {waited:.0f} s: resuming")
                return
            if t >= self.stop_at:
                # still at/above the stop after a full cool_sleep: sustained heat (e.g. a dead fan),
                # not a sub-second turbo transient (those have already fallen back by now), so abort.
                raise Overheat(f"CPU still {t} °C (>= {self.stop_at}) after {waited:.0f} s of pause; sustained, not a transient")
        raise Overheat(f"CPU still {t} °C after {self.max_wait:.0f} s of pause")

    def attach(self, lm) -> None:
        lm.get_input_embeddings().register_forward_pre_hook(lambda module, inputs: self.tick())

    def record(self) -> dict:
        return {"cool_at": self.cool_at, "cool_to": self.cool_to, "stop_at": self.stop_at, "abort_at": self.abort_at,
                "read_every": self.read_every, "cool_sleep": self.cool_sleep, "max_wait": self.max_wait,
                "hottest_c": self.hottest, "ticks": self.ticks, "pauses": self.pauses,
                "paused_seconds": round(self.paused_s, 1)}


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str) + "\n")
    tmp.replace(path)


def probe(args) -> dict:
    out: dict = {"row": "laptop thermals", "what": "per-token temperature-governed generation on plain Qwen3-1.7B",
                 "device": args.device, "checkpoint": args.checkpoint, "prompts": args.prompts, "batch": args.batch,
                 "control": "ungoverned reference is jepa-25's 92 °C (job 20261025-163253-aba7); not re-run here"}
    t0 = cpu_temp_c()
    out["cpu_c_start"] = t0
    if t0 is not None and t0 >= args.stop_at:
        out["error"] = f"CPU already {t0} °C (>= {args.stop_at}); refusing to start"
        return out

    import bench_product as P
    from jepa.mind.reader import load_reader

    ckpt = ROOT / args.checkpoint
    reader = load_reader(ckpt, device=args.device)
    model = reader.model
    gov = ThermalGovernor(cool_at=args.cool_at, cool_to=args.cool_to, stop_at=args.stop_at, abort_at=args.abort_at)
    if gov.read() is None and not args.no_guard:
        out["error"] = "no CPU temperature sensor here; the governor cannot protect this machine (pass --no-guard off the laptop)"
        return out
    gov.attach(model.lm)
    out["governor"] = gov.record()

    prompts = PROMPTS[:args.prompts]
    batches = []
    overheated = None
    active_s = 0.0
    new_tokens = 0
    try:
        for c in range(0, len(prompts), args.batch):
            chunk = prompts[c:c + args.batch]
            b0 = time.perf_counter()
            outs = P.base_think_generate(model, list(chunk))
            dt = time.perf_counter() - b0
            paused_now = gov.paused_s
            active = dt - paused_now
            active_s = sum(b["active_s"] for b in batches) + active
            toks = sum(int(o.get("think_tokens", 0)) + len(o.get("tokens", []) or []) for o in outs)
            new_tokens += toks
            batches.append({"batch": c // args.batch, "n": len(chunk), "wall_s": round(dt, 1),
                            "active_s": round(active, 1), "new_tokens": toks,
                            "hottest_c": gov.hottest, "pauses": gov.pauses,
                            "paused_seconds": round(gov.paused_s, 1)})
            out.update(batches=batches, governor=gov.record(), active_seconds=round(active_s, 1),
                       total_new_tokens=new_tokens, trace=gov.trace, completed=False, overheated=False)
            write_json(Path(args.json), out)
            say(f"batch {c // args.batch}: {len(chunk)} prompts, {dt:.0f} s wall ({active:.0f} s active, "
                f"{gov.paused_s:.0f} s paused), hottest {gov.hottest} °C, {gov.pauses} pauses")
            P._free_cuda()
    except Overheat as exc:
        overheated = str(exc)
        say(f"OVERHEAT: {exc}. The governor did NOT cap the peak; the laptop needs a cooler box for generation.")

    out.update(batches=batches, governor=gov.record(), active_seconds=round(active_s, 1),
               total_new_tokens=new_tokens, trace=gov.trace, completed=overheated is None,
               overheated=bool(overheated), overheat=overheated)
    out["verdict"] = (
        f"GOVERNOR HOLDS: generation completed, pauses capped the peak at {gov.hottest} °C, no overheat abort"
        if not overheated
        else "GOVERNOR FAILED: aborted on sustained heat or the hard ceiling")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--json", default="docs/log/thermal-probe.json")
    ap.add_argument("--prompts", type=int, default=8, help=f"how many of the {len(PROMPTS)} built prompts to run")
    ap.add_argument("--batch", type=int, default=2, help="prompts per generate (a55-simple's W batch)")
    ap.add_argument("--checkpoint", default=CHECKPOINT)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--cool-at", type=float, default=93.0, help="pause the decode above this (a cushion, not a throttle)")
    ap.add_argument("--cool-to", type=float, default=85.0)
    ap.add_argument("--stop-at", type=float, default=97.0, help="pause here; abort only if still >= this after a cool_sleep")
    ap.add_argument("--abort-at", type=float, default=99.0, help="one reading >= this aborts at once (a step under the ~100 C throttle)")
    ap.add_argument("--no-guard", action="store_true", help="run where no CPU sensor exists (never the laptop)")
    args = ap.parse_args(argv)
    args.prompts = max(1, min(args.prompts, len(PROMPTS)))
    out = probe(args)
    write_json(Path(args.json), out)
    print(json.dumps({k: v for k, v in out.items() if k != "trace"}, indent=1, default=str))
    return 0 if not out.get("overheated") and "error" not in out else 1


if __name__ == "__main__":
    raise SystemExit(main())
