"""Run the five available Figure 1 Gym benchmarks sequentially."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from experiment_config import ENV_CONFIGS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--hours-per-env", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("smart", "auto", "cuda", "cpu"), default="smart")
    parser.add_argument("--eval-interval", type=int, default=1_000)
    parser.add_argument("--output-root", type=Path, default=Path("runs") / "paper_sac_v1")
    parser.add_argument("--envs", nargs="+", choices=ENV_CONFIGS, default=list(ENV_CONFIGS))
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for env_name in args.envs:
        if args.device == "smart":
            device = "cpu" if env_name in {"Hopper-v5", "Walker2d-v5", "HalfCheetah-v5"} else "cuda"
        else:
            device = args.device
        command = [
            sys.executable,
            "train.py",
            "--env", env_name,
            "--steps", str(args.steps),
            "--seed", str(args.seed),
            "--device", device,
            "--time-limit-hours", str(args.hours_per_env),
            "--eval-interval", str(args.eval_interval),
            "--output-root", str(args.output_root),
        ]
        if device == "cpu":
            command.extend(["--torch-threads", "4"])
        if args.overwrite:
            command.append("--overwrite")
        print(f"[suite] starting {env_name}", flush=True)
        subprocess.run(command, check=True)

    subprocess.run(
        [
            sys.executable,
            "plot_results.py",
            "--run-root", str(args.output_root),
            "--max-steps", str(args.steps),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
