"""Evaluate a saved SAC-v1 checkpoint and optionally record MP4 video."""

from __future__ import annotations

import argparse
from pathlib import Path

import gymnasium as gym
import imageio.v2 as imageio
import numpy as np

from experiment_utils import choose_device, load_agent_from_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20_000)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--video-dir", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = choose_device(args.device)
    agent, payload = load_agent_from_checkpoint(args.checkpoint, device)
    env_name = str(payload["env_name"])
    step = int(payload["step"])

    render_mode = "rgb_array" if args.video else None
    env = gym.make(env_name, render_mode=render_mode)
    if args.video:
        video_dir = args.video_dir or args.checkpoint.parent.parent / "videos"
        video_dir.mkdir(parents=True, exist_ok=True)

    returns = []
    try:
        for episode in range(args.episodes):
            state, _ = env.reset(seed=args.seed + episode)
            writer = None
            if args.video:
                video_path = video_dir / (
                    f"{env_name}_step_{step:010d}-episode-{episode}.mp4"
                )
                writer = imageio.get_writer(
                    video_path,
                    fps=int(env.metadata.get("render_fps", 30)),
                    codec="libx264",
                    macro_block_size=None,
                )
                writer.append_data(env.render())
            episode_return = 0.0
            terminated = truncated = False
            try:
                while not (terminated or truncated):
                    action = agent.select_action(state, deterministic=True)
                    state, reward, terminated, truncated, _ = env.step(action)
                    episode_return += float(reward)
                    if writer is not None:
                        writer.append_data(env.render())
            finally:
                if writer is not None:
                    writer.close()
            returns.append(episode_return)
            print(f"episode={episode + 1} return={episode_return:.2f}")
    finally:
        env.close()

    print(
        f"env={env_name} checkpoint_step={step:,} "
        f"mean={np.mean(returns):.2f} std={np.std(returns):.2f}"
    )
    if args.video:
        print(f"videos={video_dir.resolve()}")


if __name__ == "__main__":
    main()
