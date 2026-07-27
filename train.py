"""Train paper-style SAC-v1 on a Gymnasium MuJoCo benchmark.

Example:
    python train.py --env Hopper-v5 --steps 1000000 --seed 0
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import time
from pathlib import Path
from typing import Dict, List

import gymnasium as gym
import numpy as np
import torch

from experiment_config import COMMON_HYPERPARAMETERS, ENV_CONFIGS, get_env_config
from experiment_utils import (
    atomic_torch_save,
    build_agent,
    checkpoint_payload,
    choose_device,
    evaluate_agent,
    make_environment,
    set_seed,
)
from replay_buffer import ReplayBuffer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", choices=ENV_CONFIGS, default="Hopper-v5")
    parser.add_argument("--steps", type=int, default=None,
                        help="Training steps; defaults to the paper horizon")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--torch-threads", type=int, default=0,
                        help="CPU intra-op threads; 0 keeps the PyTorch default")
    parser.add_argument("--time-limit-hours", type=float, default=0.0,
                        help="Gracefully stop after this wall-clock budget; 0 disables")
    parser.add_argument("--random-steps", type=int, default=None)
    parser.add_argument("--learning-starts", type=int, default=None)
    parser.add_argument("--eval-interval", type=int, default=1_000,
                        help="Paper protocol is 1000; 0 disables periodic evaluation")
    parser.add_argument("--eval-episodes", type=int, default=1,
                        help="Paper protocol uses one rollout per evaluation point")
    parser.add_argument("--checkpoint-interval", type=int, default=100_000)
    parser.add_argument("--log-interval", type=int, default=1_000)
    parser.add_argument("--output-root", type=Path, default=Path("runs") / "paper_sac_v1")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def write_csv(path: Path, rows: List[Dict[str, object]], fieldnames: List[str]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def main() -> None:
    args = parse_args()
    env_config = get_env_config(args.env)
    total_steps = args.steps if args.steps is not None else env_config.paper_steps
    random_steps = (
        args.random_steps if args.random_steps is not None else env_config.random_steps
    )
    learning_starts = (
        args.learning_starts if args.learning_starts is not None else 1_000
    )
    if total_steps < 0 or random_steps < 0 or learning_starts < 0:
        raise ValueError("Step counts must be non-negative")
    if args.eval_episodes < 1:
        raise ValueError("--eval-episodes must be positive")

    run_dir = args.output_root / args.env / f"seed_{args.seed}"
    marker = run_dir / "config.json"
    if marker.exists() and not args.overwrite:
        raise FileExistsError(
            f"Run already exists at {run_dir}. Use a new --output-root or --overwrite."
        )
    run_dir.mkdir(parents=True, exist_ok=True)

    set_seed(args.seed)
    if args.torch_threads > 0:
        torch.set_num_threads(args.torch_threads)
    device = choose_device(args.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    env = make_environment(args.env)
    env.action_space.seed(args.seed)
    agent = build_agent(env, args.env, device)
    replay = ReplayBuffer(
        capacity=int(COMMON_HYPERPARAMETERS["replay_capacity"]),
        state_dim=int(env.observation_space.shape[0]),
        action_dim=int(env.action_space.shape[0]),
        device=device,
    )

    config = {
        "algorithm": "SAC-v1 (arXiv:1801.01290v2)",
        "environment": env_config.to_dict(),
        "common_hyperparameters": COMMON_HYPERPARAMETERS,
        "run": {
            "seed": args.seed,
            "requested_steps": total_steps,
            "random_steps": random_steps,
            "learning_starts": learning_starts,
            "evaluation_interval": args.eval_interval,
            "evaluation_episodes": args.eval_episodes,
            "checkpoint_interval": args.checkpoint_interval,
            "time_limit_hours": args.time_limit_hours,
            "device": str(device),
        },
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "gymnasium": gym.__version__,
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        },
        "comparability_note": (
            "Gymnasium-v5 is not score-identical to the paper's Gym-v1/MuJoCo-1.31. "
            "The algorithm and listed hyperparameters are reproduced; environment physics are not."
        ),
    }
    marker.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    evaluations: List[Dict[str, object]] = []
    train_metrics: List[Dict[str, object]] = []
    start_time = time.perf_counter()
    deadline = (
        start_time + args.time_limit_hours * 3600.0
        if args.time_limit_hours > 0
        else float("inf")
    )

    def elapsed() -> float:
        return time.perf_counter() - start_time

    def save_checkpoint(step: int) -> Path:
        payload = checkpoint_payload(agent, args.env, step, args.seed, elapsed())
        path = run_dir / "checkpoints" / f"step_{step:010d}.pt"
        atomic_torch_save(payload, path)
        atomic_torch_save(payload, run_dir / "latest_checkpoint.pt")
        return path

    def run_evaluation(step: int) -> None:
        mean_return, std_return = evaluate_agent(
            agent, args.env, seed=10_000 + args.seed * 100, episodes=args.eval_episodes
        )
        row = {
            "step": step,
            "mean_return": mean_return,
            "std_return": std_return,
            "episodes": args.eval_episodes,
            "elapsed_seconds": elapsed(),
        }
        evaluations.append(row)
        write_csv(
            run_dir / "evaluations.csv",
            evaluations,
            ["step", "mean_return", "std_return", "episodes", "elapsed_seconds"],
        )
        np.save(run_dir / "evaluation_steps.npy", np.asarray(
            [r["step"] for r in evaluations], dtype=np.int64))
        np.save(run_dir / "evaluation_returns.npy", np.asarray(
            [r["mean_return"] for r in evaluations], dtype=np.float32))
        print(
            f"[eval] step={step:>8,d} return={mean_return:>9.2f} "
            f"std={std_return:>8.2f} elapsed={elapsed()/60:>7.1f} min",
            flush=True,
        )

    print(
        f"SAC-v1 | env={args.env} (paper: {env_config.paper_env_name}) | "
        f"seed={args.seed} | device={device} | target={total_steps:,}",
        flush=True,
    )
    save_checkpoint(0)
    run_evaluation(0)

    state, _ = env.reset(seed=args.seed)
    episode_return = 0.0
    episode_count = 0
    last_metrics: Dict[str, float] = {}
    final_step = 0

    try:
        for step in range(1, total_steps + 1):
            if step <= random_steps:
                action = env.action_space.sample()
            else:
                action = agent.select_action(state, deterministic=False)

            next_state, reward, terminated, truncated, _ = env.step(action)
            replay.add(state, action, reward, next_state, terminated)
            state = next_state
            episode_return += float(reward)

            if step >= learning_starts and len(replay) >= int(
                COMMON_HYPERPARAMETERS["batch_size"]
            ):
                batch = replay.sample(int(COMMON_HYPERPARAMETERS["batch_size"]))
                last_metrics = agent.update(batch)
                if not all(np.isfinite(value) for value in last_metrics.values()):
                    raise RuntimeError(f"Non-finite training metric at step {step}: {last_metrics}")

            if terminated or truncated:
                episode_count += 1
                episode_return = 0.0
                state, _ = env.reset()

            final_step = step
            if args.eval_interval > 0 and step % args.eval_interval == 0:
                run_evaluation(step)

            if args.checkpoint_interval > 0 and step % args.checkpoint_interval == 0:
                path = save_checkpoint(step)
                print(f"[checkpoint] {path}", flush=True)

            if args.log_interval > 0 and step % args.log_interval == 0:
                row: Dict[str, object] = {
                    "step": step,
                    "episodes": episode_count,
                    "elapsed_seconds": elapsed(),
                    "steps_per_second": step / max(elapsed(), 1e-9),
                }
                row.update(last_metrics)
                train_metrics.append(row)
                metric_fields = [
                    "step", "episodes", "elapsed_seconds", "steps_per_second",
                    "q1_loss", "q2_loss", "value_loss", "policy_loss",
                    "q_target_mean", "value_mean", "log_prob_mean",
                ]
                write_csv(run_dir / "training_metrics.csv", train_metrics, metric_fields)
                print(
                    f"[train] step={step:>8,d} episodes={episode_count:>5,d} "
                    f"speed={step/max(elapsed(), 1e-9):>7.1f} steps/s",
                    flush=True,
                )

            if time.perf_counter() >= deadline:
                print("[time-limit] wall-clock budget reached; stopping cleanly", flush=True)
                break
    finally:
        env.close()

    if not evaluations or int(evaluations[-1]["step"]) != final_step:
        run_evaluation(final_step)
    final_path = save_checkpoint(final_step)
    summary = {
        "completed_steps": final_step,
        "requested_steps": total_steps,
        "elapsed_seconds": elapsed(),
        "average_training_steps_per_second": final_step / max(elapsed(), 1e-9),
        "final_evaluation_return": evaluations[-1]["mean_return"],
        "final_checkpoint": str(final_path.resolve()),
        "stopped_by_time_limit": final_step < total_steps,
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
