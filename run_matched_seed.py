"""Train one new seed to exactly match each existing seed's completed steps.

The CPU queue (Hopper, Walker2d, HalfCheetah) and CUDA queue (Ant, Humanoid)
run concurrently. Environments inside each queue run sequentially so the new
seed uses the same local resource split as the original five-hour experiment.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Iterable


CPU_ENVS = ("Hopper-v5", "Walker2d-v5", "HalfCheetah-v5")
GPU_ENVS = ("Ant-v5", "Humanoid-v5")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--match-seed", type=int, default=0)
    parser.add_argument("--eval-interval", type=int, default=1_000)
    parser.add_argument("--checkpoint-interval", type=int, default=100_000)
    parser.add_argument(
        "--record-videos",
        action="store_true",
        help="After training and plotting, record every checkpoint for the new seed.",
    )
    parser.add_argument("--video-workers", type=int, default=2)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("runs") / "five_hour_reproduction",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_targets(output_root: Path, match_seed: int) -> Dict[str, int]:
    targets: Dict[str, int] = {}
    for env_name in (*CPU_ENVS, *GPU_ENVS):
        summary_path = output_root / env_name / f"seed_{match_seed}" / "summary.json"
        if not summary_path.exists():
            raise FileNotFoundError(f"Reference summary is missing: {summary_path}")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        targets[env_name] = int(summary["completed_steps"])
    return targets


def run_queue(
    envs: Iterable[str],
    device: str,
    targets: Dict[str, int],
    args: argparse.Namespace,
) -> None:
    for env_name in envs:
        command = [
            sys.executable,
            "train.py",
            "--env",
            env_name,
            "--steps",
            str(targets[env_name]),
            "--seed",
            str(args.seed),
            "--device",
            device,
            "--eval-interval",
            str(args.eval_interval),
            "--checkpoint-interval",
            str(args.checkpoint_interval),
            "--output-root",
            str(args.output_root),
        ]
        if device == "cpu":
            command.extend(("--torch-threads", "4"))
        if args.overwrite:
            command.append("--overwrite")
        print(
            f"[matched:{device}] {env_name}: seed={args.seed}, "
            f"target={targets[env_name]:,}",
            flush=True,
        )
        subprocess.run(command, check=True)


def make_plots(output_root: Path) -> None:
    common = [
        sys.executable,
        "plot_results.py",
        "--run-root",
        str(output_root),
        "--max-steps",
        "1000000",
        "--smooth-window",
        "21",
    ]
    subprocess.run([*common, "--reference", "paper-vector"], check=True)
    subprocess.run(
        [
            *common,
            "--reference",
            "official-gym-v2",
            "--output-dir",
            str(output_root / "comparison_official_gym_v2"),
        ],
        check=True,
    )


def make_videos(output_root: Path, seed: int, workers: int) -> None:
    subprocess.run(
        [
            sys.executable,
            "record_seed_videos.py",
            "--run-root",
            str(output_root),
            "--seed",
            str(seed),
            "--episodes",
            "1",
            "--workers",
            str(workers),
            "--device",
            "cpu",
        ],
        check=True,
    )


def main() -> None:
    args = parse_args()
    if args.seed == args.match_seed:
        raise ValueError("--seed must differ from --match-seed")
    if args.video_workers < 1:
        raise ValueError("--video-workers must be positive")
    targets = load_targets(args.output_root, args.match_seed)
    for env_name in targets:
        destination = args.output_root / env_name / f"seed_{args.seed}"
        if destination.exists() and not args.overwrite:
            raise FileExistsError(
                f"Destination already exists: {destination}. Use --overwrite only if intentional."
            )

    plan = {
        "new_seed": args.seed,
        "matched_seed": args.match_seed,
        "targets": targets,
        "evaluation_interval": args.eval_interval,
        "smoothing": (
            "Each seed is smoothed over 21 evaluation points (~21k environment steps); "
            "the plot shows their mean and min-max only."
        ),
        "record_all_checkpoint_videos": args.record_videos,
    }
    plan_path = args.output_root / f"matched_seed_{args.seed}_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    print(f"[matched] plan -> {plan_path.resolve()}", flush=True)

    with ThreadPoolExecutor(max_workers=2) as executor:
        cpu_future = executor.submit(run_queue, CPU_ENVS, "cpu", targets, args)
        gpu_future = executor.submit(run_queue, GPU_ENVS, "cuda", targets, args)
        cpu_future.result()
        gpu_future.result()

    make_plots(args.output_root)
    print(f"[matched] seed {args.seed} complete; plots regenerated", flush=True)
    if args.record_videos:
        make_videos(args.output_root, args.seed, args.video_workers)
        print(f"[matched] seed {args.seed} checkpoint videos generated", flush=True)


if __name__ == "__main__":
    main()
