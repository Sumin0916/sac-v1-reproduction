"""Paper settings and their available Gymnasium-v5 counterparts."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict


@dataclass(frozen=True)
class EnvironmentConfig:
    env_name: str
    paper_env_name: str
    paper_steps: int
    reward_scale: float
    random_steps: int
    paper_final_return: float

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


# paper_final_return is the last point extracted from the yellow SAC vector path
# in the official arXiv v2 Figure 1 panel. It remains a diagnostic reference,
# not a pass/fail threshold for the different Gymnasium-v5 environments.
ENV_CONFIGS: Dict[str, EnvironmentConfig] = {
    "Hopper-v5": EnvironmentConfig(
        "Hopper-v5", "Hopper-v1", 1_000_000, 5.0, 1_000, 3_313.064701
    ),
    "Walker2d-v5": EnvironmentConfig(
        "Walker2d-v5", "Walker2d-v1", 1_000_000, 5.0, 1_000, 3_722.950747
    ),
    "HalfCheetah-v5": EnvironmentConfig(
        "HalfCheetah-v5", "HalfCheetah-v1", 3_000_000, 5.0, 10_000, 15_073.415564
    ),
    "Ant-v5": EnvironmentConfig(
        "Ant-v5", "Ant-v1", 3_000_000, 5.0, 10_000, 5_771.946426
    ),
    "Humanoid-v5": EnvironmentConfig(
        "Humanoid-v5", "Humanoid-v1", 10_000_000, 20.0, 1_000, 6_734.345221
    ),
    "Humanoid-rllab": EnvironmentConfig(
        "Humanoid-rllab",
        "Humanoid (rllab)",
        10_000_000,
        10.0,
        1_000,
        5_328.624652,
    ),
}

COMMON_HYPERPARAMETERS = {
    "learning_rate": 3e-4,
    "gamma": 0.99,
    "tau": 0.005,
    "replay_capacity": 1_000_000,
    "hidden_layers": 2,
    "hidden_dim": 256,
    "batch_size": 256,
    "gradient_steps_per_env_step": 1,
    "activation": "ReLU",
}


def get_env_config(env_name: str) -> EnvironmentConfig:
    try:
        return ENV_CONFIGS[env_name]
    except KeyError as exc:
        choices = ", ".join(ENV_CONFIGS)
        raise ValueError(f"Unsupported environment {env_name!r}; choose {choices}") from exc
