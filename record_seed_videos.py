"""Record and validate every saved checkpoint video for one seed."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List

import imageio.v2 as imageio

from experiment_config import ENV_CONFIGS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-root",
        type=Path,
        default=Path("runs") / "five_hour_reproduction",
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def record_environment(env_name: str, args: argparse.Namespace) -> None:
    run_dir = args.run_root / env_name / f"seed_{args.seed}"
    summary = run_dir / "summary.json"
    if not summary.exists():
        raise FileNotFoundError(f"Completed run is missing: {summary}")
    command = [
        sys.executable,
        str(Path(__file__).resolve().with_name("record_checkpoints.py")),
        str(run_dir),
        "--episodes",
        str(args.episodes),
        "--device",
        args.device,
    ]
    if args.overwrite:
        command.append("--overwrite")
    print(f"[seed-video] {env_name} seed={args.seed}", flush=True)
    subprocess.run(command, check=True)


def validate_videos(args: argparse.Namespace) -> List[Dict[str, object]]:
    manifest: List[Dict[str, object]] = []
    for env_name in ENV_CONFIGS:
        run_dir = args.run_root / env_name / f"seed_{args.seed}"
        checkpoints = sorted((run_dir / "checkpoints").glob("step_*.pt"))
        for checkpoint in checkpoints:
            step_token = checkpoint.stem.removeprefix("step_")
            for episode in range(args.episodes):
                video = run_dir / "videos" / (
                    f"{env_name}_step_{step_token}-episode-{episode}.mp4"
                )
                if not video.exists() or video.stat().st_size == 0:
                    raise FileNotFoundError(f"Expected video is missing or empty: {video}")
                reader = imageio.get_reader(video)
                try:
                    first_frame = reader.get_data(0)
                    metadata = reader.get_meta_data()
                finally:
                    reader.close()
                manifest.append(
                    {
                        "environment": env_name,
                        "seed": args.seed,
                        "step": int(step_token),
                        "episode": episode,
                        "checkpoint": str(checkpoint.resolve()),
                        "video": str(video.resolve()),
                        "bytes": video.stat().st_size,
                        "first_frame_shape": list(first_frame.shape),
                        "fps": metadata.get("fps"),
                        "duration_seconds": metadata.get("duration"),
                    }
                )
    return manifest


def main() -> None:
    args = parse_args()
    if args.episodes < 1:
        raise ValueError("--episodes must be positive")
    if args.workers < 1:
        raise ValueError("--workers must be positive")
    args.run_root = args.run_root.resolve()

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(record_environment, env_name, args) for env_name in ENV_CONFIGS]
        for future in futures:
            future.result()

    manifest = validate_videos(args)
    manifest_path = args.run_root / f"seed_{args.seed}_video_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "seed": args.seed,
                "episodes_per_checkpoint": args.episodes,
                "video_count": len(manifest),
                "videos": manifest,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"[seed-video] validated {len(manifest)} videos", flush=True)
    print(f"[seed-video] manifest -> {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
