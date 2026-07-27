"""Gymnasium port of the 21-DoF Humanoid used in the SAC rllab benchmark."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces
from gymnasium.envs.mujoco import MujocoEnv
from gymnasium.utils import EzPickle


MODEL_PATH = Path(__file__).resolve().parent / "assets" / "rllab_humanoid.xml"
DEFAULT_CAMERA_CONFIG = {
    "trackbodyid": 1,
    "distance": 3.0,
    "lookat": np.array((0.0, 0.0, 1.2)),
    "elevation": -15.0,
    "azimuth": 90.0,
}


class RllabHumanoidEnv(MujocoEnv, EzPickle):
    """Faithful API port of rllab's ``HumanoidEnv`` to MuJoCo 3.x.

    The model, reward, observation, reset noise, 4-frame skip, and 1,000-step
    horizon follow rllab commit b3a28992eca103cab3cb58363dd7a4bb07f250a0.
    Actions are exposed in [-1, 1], matching rllab's ``normalize`` wrapper,
    and rescaled to the XML actuator range [-0.4, 0.4].
    """

    metadata = {
        "render_modes": ["human", "rgb_array", "depth_array"],
        "render_fps": 125,
    }

    def __init__(
        self,
        render_mode: Optional[str] = None,
        max_episode_steps: int = 1_000,
        width: int = 640,
        height: int = 480,
        camera_id: Optional[int] = None,
        camera_name: Optional[str] = None,
    ) -> None:
        EzPickle.__init__(
            self,
            render_mode,
            max_episode_steps,
            width,
            height,
            camera_id,
            camera_name,
        )
        self.max_episode_steps = int(max_episode_steps)
        if self.max_episode_steps < 1:
            raise ValueError("max_episode_steps must be positive")
        self._elapsed_steps = 0

        observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(142,),
            dtype=np.float64,
        )
        MujocoEnv.__init__(
            self,
            model_path=str(MODEL_PATH),
            frame_skip=4,
            observation_space=observation_space,
            default_camera_config=DEFAULT_CAMERA_CONFIG,
            render_mode=render_mode,
            width=width,
            height=height,
            camera_id=camera_id,
            camera_name=camera_name,
        )
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.model.nu,),
            dtype=np.float32,
        )
        if self.model.nu != 21 or self.data.qpos.size != 28 or self.data.qvel.size != 27:
            raise RuntimeError(
                "Unexpected rllab Humanoid dimensions: "
                f"nq={self.data.qpos.size}, nv={self.data.qvel.size}, nu={self.model.nu}"
            )

        self._torso_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "torso"
        )
        self._actuator_low = self.model.actuator_ctrlrange[:, 0].copy()
        self._actuator_high = self.model.actuator_ctrlrange[:, 1].copy()

    def _subtree_com_velocity(self, body_id: int) -> np.ndarray:
        body_velocities = np.zeros((self.model.nbody, 6), dtype=np.float64)
        for index in range(self.model.nbody):
            mujoco.mj_objectVelocity(
                self.model,
                self.data,
                mujoco.mjtObj.mjOBJ_BODY,
                index,
                body_velocities[index],
                0,
            )
        masses = self.model.body_mass.copy()
        linear_momenta = body_velocities[:, 3:] * masses[:, None]
        for index in range(self.model.nbody - 1, 0, -1):
            parent = int(self.model.body_parentid[index])
            linear_momenta[parent] += linear_momenta[index]
            masses[parent] += masses[index]
        return linear_momenta[body_id] / masses[body_id]

    def _get_obs(self) -> np.ndarray:
        observation = np.concatenate(
            (
                self.data.qpos.flat,
                self.data.qvel.flat,
                np.clip(self.data.cfrc_ext, -1.0, 1.0).flat,
                self.data.subtree_com[self._torso_id].flat,
            )
        ).astype(np.float64, copy=False)
        if observation.shape != self.observation_space.shape:
            raise RuntimeError(
                f"Observation shape {observation.shape} != {self.observation_space.shape}"
            )
        return observation

    def step(self, action: np.ndarray):
        normalized_action = np.asarray(action, dtype=np.float64)
        if normalized_action.shape != self.action_space.shape:
            raise ValueError(
                f"Action shape {normalized_action.shape} != {self.action_space.shape}"
            )
        normalized_action = np.clip(normalized_action, -1.0, 1.0)
        ctrl = self._actuator_low + (normalized_action + 1.0) * 0.5 * (
            self._actuator_high - self._actuator_low
        )
        self.do_simulation(ctrl, self.frame_skip)

        com_velocity = self._subtree_com_velocity(self._torso_id)
        linear_velocity_reward = float(com_velocity[0])
        alive_bonus = 0.2
        control_cost = 0.5e-3 * float(np.square(normalized_action).sum())
        impact_cost = 0.5e-5 * float(
            np.square(np.clip(self.data.cfrc_ext, -1.0, 1.0)).sum()
        )
        velocity_deviation_cost = 0.5e-2 * float(
            np.square(com_velocity[1:]).sum()
        )
        reward = (
            linear_velocity_reward
            + alive_bonus
            - control_cost
            - impact_cost
            - velocity_deviation_cost
        )

        self._elapsed_steps += 1
        height = float(self.data.qpos[2])
        terminated = height < 0.8 or height > 2.0
        truncated = self._elapsed_steps >= self.max_episode_steps
        observation = self._get_obs()
        info: Dict[str, Any] = {
            "reward_forward": linear_velocity_reward,
            "reward_alive": alive_bonus,
            "reward_ctrl": -control_cost,
            "reward_impact": -impact_cost,
            "reward_velocity_deviation": -velocity_deviation_cost,
            "height": height,
            "x_position": float(self.data.subtree_com[self._torso_id][0]),
        }
        if self.render_mode == "human":
            self.render()
        return observation, reward, terminated, truncated, info

    def reset_model(self) -> np.ndarray:
        qpos = self.init_qpos + self.np_random.normal(
            size=self.init_qpos.shape
        ) * 0.01
        qvel = self.init_qvel + self.np_random.normal(
            size=self.init_qvel.shape
        ) * 0.1
        self.set_state(qpos, qvel)
        self._elapsed_steps = 0
        return self._get_obs()


def make_rllab_humanoid(
    render_mode: Optional[str] = None,
    **kwargs,
) -> gym.Env:
    return RllabHumanoidEnv(render_mode=render_mode, **kwargs)
