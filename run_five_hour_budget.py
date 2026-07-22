"""Use roughly five wall-clock hours across all available Figure 1 tasks.

One CPU queue handles the three smaller networks while one CUDA queue handles
Ant and Humanoid. This division follows local throughput measurements on this
machine and lets the two queues run concurrently without sharing the GPU.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterable


CPU_ENVS = ("Hopper-v5", "Walker2d-v5", "HalfCheetah-v5")
GPU_ENVS = ("Ant-v5", "Humanoid-v5")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--total-hours", type=float, default=5.0)
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-interval", type=int, default=1_000)
    parser.add_argument("--output-root", type=Path, default=Path("runs") / "five_hour_reproduction")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def run_queue(
    envs: Iterable[str],
    device: str,
    hours_per_env: float,
    args: argparse.Namespace,
) -> None:
    for env_name in envs:
        command = [
            sys.executable,
            "train.py",
            "--env", env_name,
            "--steps", str(args.steps),
            "--seed", str(args.seed),
            "--device", device,
            "--time-limit-hours", str(hours_per_env),
            "--eval-interval", str(args.eval_interval),
            "--checkpoint-interval", "100000",
            "--output-root", str(args.output_root),
        ]
        if device == "cpu":
            command.extend(["--torch-threads", "4"])
        if args.overwrite:
            command.append("--overwrite")
        print(
            f"[budget:{device}] {env_name}: max={args.steps:,} "
            f"budget={hours_per_env:.2f} h",
            flush=True,
        )
        subprocess.run(command, check=True)


def main() -> None:
    args = parse_args()
    if args.total_hours <= 0:
        raise ValueError("--total-hours must be positive")
    args.output_root.mkdir(parents=True, exist_ok=True)
    allocation = {
        "total_wall_clock_hours": args.total_hours,
        "step_cap_per_environment": args.steps,
        "cpu_queue": {
            "environments": CPU_ENVS,
            "device": "cpu (4 PyTorch threads)",
            "hours_per_environment": args.total_hours / len(CPU_ENVS),
        },
        "gpu_queue": {
            "environments": GPU_ENVS,
            "device": "cuda",
            "hours_per_environment": args.total_hours / len(GPU_ENVS),
        },
        "note": "Queues run concurrently; each queue consumes about total-hours.",
    }
    (args.output_root / "budget_allocation.json").write_text(
        json.dumps(allocation, indent=2), encoding="utf-8"
    )

    with ThreadPoolExecutor(max_workers=2) as executor:
        cpu_future = executor.submit(
            run_queue, CPU_ENVS, "cpu", args.total_hours / len(CPU_ENVS), args
        )
        gpu_future = executor.submit(
            run_queue, GPU_ENVS, "cuda", args.total_hours / len(GPU_ENVS), args
        )
        cpu_future.result()
        gpu_future.result()

    subprocess.run(
        [
            sys.executable,
            "plot_results.py",
            "--run-root", str(args.output_root),
            "--max-steps", str(args.steps),
        ],
        check=True,
    )
    print(f"[budget] complete: {args.output_root.resolve()}", flush=True)


if __name__ == "__main__":
    main()
