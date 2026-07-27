"""Shared construction, evaluation, and checkpoint helpers."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Dict, Tuple

import gymnasium as gym
import numpy as np
import torch

from experiment_config import COMMON_HYPERPARAMETERS, get_env_config
from sac import SACAgent


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False")
    return torch.device(requested)


def make_environment(env_name: str, **kwargs) -> gym.Env:
    if env_name == "Humanoid-rllab":
        from rllab_humanoid import make_rllab_humanoid

        return make_rllab_humanoid(**kwargs)
    return gym.make(env_name, **kwargs)


def build_agent(env: gym.Env, env_name: str, device: torch.device) -> SACAgent:
    config = get_env_config(env_name)
    return SACAgent(
        state_dim=int(env.observation_space.shape[0]),
        action_dim=int(env.action_space.shape[0]),
        action_low=env.action_space.low,
        action_high=env.action_space.high,
        device=device,
        hidden_dim=int(COMMON_HYPERPARAMETERS["hidden_dim"]),
        learning_rate=float(COMMON_HYPERPARAMETERS["learning_rate"]),
        gamma=float(COMMON_HYPERPARAMETERS["gamma"]),
        tau=float(COMMON_HYPERPARAMETERS["tau"]),
        reward_scale=config.reward_scale,
    )


def evaluate_agent(
    agent: SACAgent,
    env_name: str,
    seed: int,
    episodes: int,
) -> Tuple[float, float]:
    env = make_environment(env_name)
    returns = []
    try:
        for episode in range(episodes):
            state, _ = env.reset(seed=seed + episode)
            episode_return = 0.0
            terminated = truncated = False
            while not (terminated or truncated):
                action = agent.select_action(state, deterministic=True)
                state, reward, terminated, truncated, _ = env.step(action)
                episode_return += float(reward)
            returns.append(episode_return)
    finally:
        env.close()
    return float(np.mean(returns)), float(np.std(returns))


def checkpoint_payload(
    agent: SACAgent,
    env_name: str,
    step: int,
    seed: int,
    elapsed_seconds: float,
) -> Dict[str, object]:
    return {
        "format_version": 1,
        "algorithm": "SAC-v1 (arXiv:1801.01290v2)",
        "env_name": env_name,
        "paper_env_name": get_env_config(env_name).paper_env_name,
        "step": int(step),
        "seed": int(seed),
        "elapsed_seconds": float(elapsed_seconds),
        "agent": agent.training_state_dict(),
    }


def atomic_torch_save(payload: Dict[str, object], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, destination)


def load_agent_from_checkpoint(
    checkpoint_path: Path,
    device: torch.device,
) -> Tuple[SACAgent, Dict[str, object]]:
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    env_name = str(payload["env_name"])
    env = make_environment(env_name)
    try:
        agent = build_agent(env, env_name, device)
    finally:
        env.close()
    agent.load_training_state_dict(payload["agent"])
    agent.policy.eval()
    return agent, payload
