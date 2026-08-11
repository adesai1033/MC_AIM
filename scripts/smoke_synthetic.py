#!/usr/bin/env python3
"""Full-loop smoke test against synthetic backends. Runs anywhere, no game.

This is the gate for deliverable 1 on the dev machine. It exercises every
module except the three Windows adapters:

    capture -> sync -> preprocess -> HUD -> detector -> geometry
            -> observation -> action decode -> injection -> reward attribution

Usage:
    python scripts/smoke_synthetic.py --steps 400
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mcaim.config import load_config  # noqa: E402
from mcaim.training.random_agent import run_random_agent  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--config", type=str, default="configs/smoke.yaml")
    ap.add_argument("--hz", type=float, default=None, help="override decision rate")
    args = ap.parse_args()

    cfg_path = Path(args.config)
    cfg = load_config(cfg_path if cfg_path.exists() else None)
    if args.hz is not None:
        cfg.env.decision_hz = args.hz

    print(f"backends: capture={cfg.capture.backend} audio={cfg.audio.backend} "
          f"input={cfg.env.input_backend} detector={cfg.env.detector}")
    print(f"target rate: {cfg.env.decision_hz:.0f} Hz "
          f"({cfg.tick_ns / 1e6:.0f}ms tick)\n")

    result = run_random_agent(cfg, steps=args.steps, seed=args.seed)

    print()
    ok = True
    target = cfg.env.decision_hz
    if result.achieved_hz < target * 0.9:
        print(f"FAIL: achieved {result.achieved_hz:.1f} Hz, want >= {target * 0.9:.1f} Hz")
        ok = False
    if result.releases == 0:
        print("FAIL: no bow releases -- charge/release path untested")
        ok = False
    if result.credits_dropped > 0:
        print(f"FAIL: {result.credits_dropped} credits fell outside the buffer")
        ok = False
    if result.tick_ms["p95"] > (1000.0 / target) * 1.5:
        print(f"WARN: p95 tick {result.tick_ms['p95']:.1f}ms exceeds 1.5x budget")

    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
