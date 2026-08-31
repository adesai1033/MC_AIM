#!/usr/bin/env python3
"""Stage A: train bow aiming in simulation.

No Minecraft, no rendering, no detector -- just the ballistic control problem.
The resulting policy consumes the same 18-element scalar vector and emits the
same factored action as the live environment, so it transfers unchanged.

    python scripts/train_aim.py --timesteps 2000000
    python scripts/train_aim.py --smoke              # 30s sanity run
    python scripts/train_aim.py --no-gru --clean     # ablations

IMPORTANT: the policy this produces is only as correct as the simulated
physics. Verify `mcaim/ballistics.py` against the real game before trusting a
trained agent in Minecraft -- the constants are from the 1.8 source, not from
measurement.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mcaim.perception.noise import NoiseConfig  # noqa: E402
from mcaim.training.ppo_aim import PPOAimConfig, save_checkpoint, train  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--timesteps", type=int, default=2_000_000)
    ap.add_argument("--envs", type=int, default=16)
    ap.add_argument("--steps", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--stage", type=int, default=0)
    ap.add_argument("--no-gru", action="store_true", help="ablate recurrence")
    ap.add_argument("--no-curriculum", action="store_true")
    ap.add_argument("--clean", action="store_true", help="disable detector noise")
    ap.add_argument("--harsh", action="store_true", help="pessimistic detector noise")
    ap.add_argument("--smoke", action="store_true", help="tiny run to verify the loop")
    ap.add_argument("--resume", nargs="?", const="auto", default=None, metavar="CKPT",
                    help="warm-start weights + curriculum stage from a checkpoint "
                         "(bare --resume uses <out>/latest.pt); --timesteps is the "
                         "additional budget")
    # Smoke runs get their own directory so a quick sanity check can never
    # clobber the checkpoint of a real multi-hour run.
    ap.add_argument("--out", default=None,
                    help="output dir (default: checkpoints/aim, or "
                         "checkpoints/aim_smoke with --smoke)")
    ap.add_argument("--tensorboard", action="store_true")
    args = ap.parse_args()

    out = Path(args.out if args.out
               else "checkpoints/aim_smoke" if args.smoke
               else "checkpoints/aim")

    cfg = PPOAimConfig(
        total_timesteps=60_000 if args.smoke else args.timesteps,
        num_envs=8 if args.smoke else args.envs,
        num_steps=128 if args.smoke else args.steps,
        learning_rate=args.lr,
        seed=args.seed,
        device=args.device,
        use_gru=not args.no_gru,
        curriculum=not args.no_curriculum,
        start_stage=args.stage,
        log_every=2 if args.smoke else 10,
        checkpoint_dir=str(out),
        resume_from=(None if args.resume is None
                     else str(out / "latest.pt") if args.resume == "auto"
                     else args.resume),
    )
    noise = (
        NoiseConfig.clean() if args.clean
        else NoiseConfig.harsh() if args.harsh
        else NoiseConfig()
    )

    writer = None
    if args.tensorboard:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(f"runs/aim_seed{args.seed}")

    print(f"device={cfg.device} gru={cfg.use_gru} noise="
          f"{'clean' if args.clean else 'harsh' if args.harsh else 'normal'} "
          f"envs={cfg.num_envs} steps={cfg.num_steps}")
    print(f"budget: {cfg.total_timesteps:,} timesteps\n")

    agent, stats = train(cfg, noise=noise)

    save_checkpoint(out / f"policy_seed{args.seed}.pt", agent, cfg.use_gru, stats)
    (out / f"history_seed{args.seed}.json").write_text(json.dumps(stats.history, indent=2))

    print(f"\nfinal stage : {stats.stage} ({stats.history[-1]['stage_name']})")
    print(f"hit rate    : {stats.hit_rate * 100:.1f}%")
    print(f"credits     : {stats.credits_applied:,} applied, {stats.credits_dropped:,} dropped")
    print(f"saved       : {out}/policy_seed{args.seed}.pt")
    if writer:
        writer.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
