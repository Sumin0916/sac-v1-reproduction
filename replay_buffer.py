"""Fixed-size NumPy replay buffer with batched transfer to PyTorch."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch


class ReplayBuffer:
    def __init__(
        self,
        capacity: int,
        state_dim: int,
        action_dim: int,
        device: torch.device,
    ) -> None:
        self.capacity = capacity
        self.device = device
        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, action_dim), dtype=np.float32)
        self.rewards = np.zeros((capacity, 1), dtype=np.float32)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.dones = np.zeros((capacity, 1), dtype=np.float32)
        self.position = 0
        self.size = 0

    def add(
        self,
        state: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        self.states[self.position] = state
        self.actions[self.position] = action
        self.rewards[self.position] = reward
        self.next_states[self.position] = next_state
        self.dones[self.position] = float(done)
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> Tuple[torch.Tensor, ...]:
        if self.size < batch_size:
            raise ValueError(
                f"Replay buffer has {self.size} samples, fewer than batch size {batch_size}"
            )
        indices = np.random.randint(0, self.size, size=batch_size)
        return tuple(
            torch.as_tensor(array[indices], dtype=torch.float32, device=self.device)
            for array in (
                self.states,
                self.actions,
                self.rewards,
                self.next_states,
                self.dones,
            )
        )

    def __len__(self) -> int:
        return self.size
