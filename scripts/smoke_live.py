#!/usr/bin/env python3
"""Staged live smoke test against a real 1.8 client. WINDOWS ONLY.

Run the stages in order. Each one isolates a single failure mode, so a problem
points at one component instead of "the pipeline is broken":

    --capture-only   Is bettercam producing frames, and how fast?
    --calibrate      How many degrees does the camera turn per pixel of mouse
                     delta? Aim geometry is wrong without this number.
    --inject-only    Does the game actually respond to synthetic input?
                     THE decisive unknown for this project (see README).
    --audio-only     Does the loopback hear the game, and does the hit ding
                     detector fire on a real hit?
    (no flag)        Full random-agent loop with round reset.

Safety: every stage releases all held keys on exit, including on Ctrl-C.
Without that, an exception mid-run leaves W and right-click physically held
down in your session.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from mcaim.config import load_config  # noqa: E402


def _countdown(msg: str, seconds: int = 5) -> None:
    print(f"\n{msg}")
    for i in range(seconds, 0, -1):
        print(f"  starting in {i}...", end="\r", flush=True)
        time.sleep(1)
    print(" " * 40, end="\r")


def stage_capture(cfg, seconds: float) -> int:
    """Measure real capture throughput and latency."""
    from mcaim.capture.windows import BettercamCapture

    print(f"capturing for {seconds:.0f}s from monitor {cfg.capture.monitor}...")
    cam = BettercamCapture(cfg.capture)
    cam.start()
    try:
        times, shapes, t_end = [], set(), time.perf_counter() + seconds
        while time.perf_counter() < t_end:
            t0 = time.perf_counter()
            frame = cam.grab()
            times.append((time.perf_counter() - t0) * 1000)
            if frame is not None:
                shapes.add(frame.image.shape)
    finally:
        cam.stop()

    arr = np.asarray(times)
    print(f"  grabs         {len(arr)}  ({len(arr) / seconds:.0f}/s)")
    print(f"  grab latency  p50 {np.percentile(arr, 50):.2f}ms  "
          f"p95 {np.percentile(arr, 95):.2f}ms  max {arr.max():.2f}ms")
    print(f"  frame shapes  {shapes or 'NONE -- capture produced no frames'}")

    if not shapes:
        print("\nFAIL: no frames. Check monitor index and that the game is visible.")
        return 1
    budget = 1000.0 / cfg.env.decision_hz
    if np.percentile(arr, 95) > budget * 0.5:
        print(f"\nWARN: p95 grab uses >50% of the {budget:.0f}ms tick budget.")
    print("\nPASS")
    return 0


def stage_calibrate(cfg) -> int:
    """Measure degrees-of-camera-turn per pixel of mouse delta.

    Aim geometry converts pixel offsets to angles using this constant, and
    camera-motion compensation subtracts commanded deltas in these units. A
    wrong value corrupts target-velocity estimates, so it is worth measuring
    rather than guessing.
    """
    from mcaim.action.space import AgentAction
    from mcaim.action.windows_input import WindowsInput

    print("Point the crosshair at a distinctive landmark and do not touch the mouse.")
    _countdown("Focus the Minecraft window now.")

    inp = WindowsInput()
    try:
        total_px = 2000
        print(f"  injecting +{total_px}px horizontal in 20 steps...")
        for _ in range(20):
            inp.apply(AgentAction(dx=total_px / 20))
            time.sleep(0.05)
            inp.apply(AgentAction())
    finally:
        inp.release_all()

    print(f"\n  Injected {total_px}px total.")
    print("  Read the yaw change off F3 (or estimate full turns) and compute:")
    print(f"      deg_per_px = observed_degrees / {total_px}")
    print("  Then set action.deg_per_px in your config.")
    print("\n  If the camera did NOT move at all, injection is being filtered ->")
    print("  fall back to the Interception driver (see README).")
    return 0


def stage_inject(cfg) -> int:
    """The decisive test: does MC 1.8 honour SendInput at all?"""
    from mcaim.action.space import AgentAction
    from mcaim.action.windows_input import WindowsInput

    _countdown("Focus the Minecraft window. Watch whether the view moves.")

    inp = WindowsInput()
    try:
        print("  1/4 look right...")
        for _ in range(20):
            inp.apply(AgentAction(dx=15)); time.sleep(0.02)
        inp.apply(AgentAction()); time.sleep(0.4)

        print("  2/4 look left...")
        for _ in range(20):
            inp.apply(AgentAction(dx=-15)); time.sleep(0.02)
        inp.apply(AgentAction()); time.sleep(0.4)

        print("  3/4 walk forward 0.5s...")
        inp.apply(AgentAction(forward=True)); time.sleep(0.5)
        inp.apply(AgentAction()); time.sleep(0.4)

        print("  4/4 charge the bow 1s, then release...")
        inp.apply(AgentAction(use=True)); time.sleep(1.0)
        inp.apply(AgentAction())
    finally:
        inp.release_all()

    print("\n  Did the view turn, the player walk, and an arrow fire?")
    print("  If YES -> pydirectinput-style SendInput works; keep this backend.")
    print("  If NO  -> the game is filtering synthetic input; install the")
    print("            Interception driver and swap WindowsInput._send.")
    return 0


def stage_audio(cfg, seconds: float) -> int:
    """Check loopback is hearing the game and the ding detector fires."""
    from mcaim.capture.windows import WasapiLoopbackAudio
    from mcaim.preprocess.audio_events import BandEnergyDetector

    print(f"listening for {seconds:.0f}s -- shoot something to trigger a hit ding.")
    audio = WasapiLoopbackAudio(cfg.audio)
    detector = BandEnergyDetector(cfg.audio)
    audio.start()
    try:
        peak, events, t_end = 0.0, [], time.perf_counter() + seconds
        while time.perf_counter() < t_end:
            chunks = audio.poll()
            for c in chunks:
                peak = max(peak, float(np.abs(c.samples).max()))
            events.extend(detector.process(chunks))
            time.sleep(0.02)
    finally:
        audio.stop()

    print(f"  peak amplitude {peak:.4f}")
    print(f"  events fired   {len(events)}")
    for ev in events[:10]:
        print(f"    {ev.kind.value} conf={ev.confidence:.2f}")

    if peak < 1e-4:
        print("\nFAIL: silence. Loopback is not capturing the game's output device.")
        return 1
    print("\nPASS (verify the events line up with what you actually heard)")
    return 0


def stage_full(cfg, steps: int) -> int:
    from mcaim.env.bow_env import BowPvPEnv
    from mcaim.training.random_agent import run_random_agent

    _countdown("Focus the Minecraft window. The agent will act randomly.")
    env = BowPvPEnv(cfg)
    try:
        result = run_random_agent(cfg, steps=steps, env=env)
    finally:
        env.close()  # always release held keys

    ok = result.achieved_hz >= cfg.env.decision_hz * 0.9
    print("\nPASS" if ok else "\nFAIL: could not hold the target tick rate")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/live.yaml")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--capture-only", action="store_true")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--inject-only", action="store_true")
    ap.add_argument("--audio-only", action="store_true")
    args = ap.parse_args()

    if sys.platform != "win32":
        print(f"ERROR: this script requires Windows (running on {sys.platform}).")
        print("On macOS use: python scripts/smoke_synthetic.py")
        return 2

    path = Path(args.config)
    cfg = load_config(path if path.exists() else None)

    try:
        if args.capture_only:
            return stage_capture(cfg, args.seconds)
        if args.calibrate:
            return stage_calibrate(cfg)
        if args.inject_only:
            return stage_inject(cfg)
        if args.audio_only:
            return stage_audio(cfg, args.seconds)
        return stage_full(cfg, args.steps)
    except KeyboardInterrupt:
        print("\ninterrupted -- releasing all inputs")
        try:
            from mcaim.action.windows_input import WindowsInput

            WindowsInput().release_all()
        except Exception:
            pass
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
