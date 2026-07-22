"""Record one deterministic MP4 rollout for every checkpoint in a run."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path,
                        help="For example: runs/five_hour_reproduction/Hopper-v5/seed_0")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    checkpoints = sorted((run_dir / "checkpoints").glob("step_*.pt"))
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoints found under {run_dir / 'checkpoints'}")

    env_name = run_dir.parent.name
    video_dir = run_dir / "videos"
    video_dir.mkdir(parents=True, exist_ok=True)
    evaluate_script = Path(__file__).resolve().with_name("evaluate.py")

    for checkpoint in checkpoints:
        step_token = checkpoint.stem.removeprefix("step_")
        expected = video_dir / f"{env_name}_step_{step_token}-episode-0.mp4"
        if expected.exists() and not args.overwrite:
            print(f"[skip] already exists: {expected.name}", flush=True)
            continue
        print(f"[record] {checkpoint.name}", flush=True)
        subprocess.run(
            [
                sys.executable,
                str(evaluate_script),
                str(checkpoint),
                "--episodes", str(args.episodes),
                "--device", args.device,
                "--video",
                "--video-dir", str(video_dir),
            ],
            check=True,
        )

    print(f"[done] {video_dir}", flush=True)


if __name__ == "__main__":
    main()
