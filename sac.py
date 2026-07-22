"""PyTorch implementation of the value-network SAC from arXiv:1801.01290v2."""

from __future__ import annotations

from typing import Dict, Iterable, Tuple

import torch
import torch.nn.functional as F
from torch.optim import Adam

from networks import GaussianPolicy, QNetwork, ValueNetwork

Batch = Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]


class SACAgent:
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        action_low,
        action_high,
        device: torch.device,
        hidden_dim: int = 256,
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        reward_scale: float = 1.0,
    ) -> None:
        self.device = device
        self.gamma = gamma
        self.tau = tau
        self.reward_scale = reward_scale

        self.policy = GaussianPolicy(
            state_dim, action_dim, action_low, action_high, hidden_dim
        ).to(device)
        self.q1 = QNetwork(state_dim, action_dim, hidden_dim).to(device)
        self.q2 = QNetwork(state_dim, action_dim, hidden_dim).to(device)
        self.value = ValueNetwork(state_dim, hidden_dim).to(device)
        self.target_value = ValueNetwork(state_dim, hidden_dim).to(device)
        self.target_value.load_state_dict(self.value.state_dict())
        self.target_value.requires_grad_(False)

        self.policy_optimizer = Adam(self.policy.parameters(), lr=learning_rate)
        self.q1_optimizer = Adam(self.q1.parameters(), lr=learning_rate)
        self.q2_optimizer = Adam(self.q2.parameters(), lr=learning_rate)
        self.value_optimizer = Adam(self.value.parameters(), lr=learning_rate)

    def select_action(self, state, deterministic: bool = False):
        state_tensor = torch.as_tensor(
            state, dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        with torch.inference_mode():
            action, _, mean_action = self.policy.sample(state_tensor)
        selected = mean_action if deterministic else action
        return selected.squeeze(0).cpu().numpy()

    @staticmethod
    def _set_requires_grad(modules: Iterable[torch.nn.Module], value: bool) -> None:
        for module in modules:
            module.requires_grad_(value)

    def update(self, batch: Batch) -> Dict[str, float]:
        states, actions, rewards, next_states, dones = batch

        # Equation (5): soft value regression. The sampled target must not
        # update either Q or policy parameters.
        with torch.no_grad():
            value_actions, value_log_probs, _ = self.policy.sample(states)
            min_q_value = torch.minimum(
                self.q1(states, value_actions),
                self.q2(states, value_actions),
            )
            value_target = min_q_value - value_log_probs
        value_prediction = self.value(states)
        value_loss = 0.5 * F.mse_loss(value_prediction, value_target)
        self.value_optimizer.zero_grad(set_to_none=True)
        value_loss.backward()
        self.value_optimizer.step()

        # Equations (7-9): two independent soft Q regressions.
        with torch.no_grad():
            q_target = self.reward_scale * rewards + self.gamma * (
                1.0 - dones
            ) * self.target_value(next_states)
        q1_prediction = self.q1(states, actions)
        q2_prediction = self.q2(states, actions)
        q1_loss = 0.5 * F.mse_loss(q1_prediction, q_target)
        q2_loss = 0.5 * F.mse_loss(q2_prediction, q_target)

        self.q1_optimizer.zero_grad(set_to_none=True)
        q1_loss.backward()
        self.q1_optimizer.step()
        self.q2_optimizer.zero_grad(set_to_none=True)
        q2_loss.backward()
        self.q2_optimizer.step()

        # Equations (12-13): reparameterized stochastic policy update.
        # Q weights are frozen, but gradients still flow through Q(a) to a.
        self._set_requires_grad((self.q1, self.q2), False)
        policy_actions, log_probs, _ = self.policy.sample(states)
        min_q_policy = torch.minimum(
            self.q1(states, policy_actions),
            self.q2(states, policy_actions),
        )
        policy_loss = (log_probs - min_q_policy).mean()
        self.policy_optimizer.zero_grad(set_to_none=True)
        policy_loss.backward()
        self.policy_optimizer.step()
        self._set_requires_grad((self.q1, self.q2), True)

        self._soft_update_target_value()

        return {
            "q1_loss": float(q1_loss.item()),
            "q2_loss": float(q2_loss.item()),
            "value_loss": float(value_loss.item()),
            "policy_loss": float(policy_loss.item()),
            "q_target_mean": float(q_target.mean().item()),
            "value_mean": float(value_prediction.mean().item()),
            "log_prob_mean": float(log_probs.mean().item()),
        }

    def _soft_update_target_value(self) -> None:
        with torch.no_grad():
            for target, source in zip(
                self.target_value.parameters(), self.value.parameters()
            ):
                target.lerp_(source, self.tau)

    def training_state_dict(self) -> Dict[str, object]:
        return {
            "policy": self.policy.state_dict(),
            "q1": self.q1.state_dict(),
            "q2": self.q2.state_dict(),
            "value": self.value.state_dict(),
            "target_value": self.target_value.state_dict(),
            "policy_optimizer": self.policy_optimizer.state_dict(),
            "q1_optimizer": self.q1_optimizer.state_dict(),
            "q2_optimizer": self.q2_optimizer.state_dict(),
            "value_optimizer": self.value_optimizer.state_dict(),
        }

    def load_training_state_dict(self, state: Dict[str, object]) -> None:
        self.policy.load_state_dict(state["policy"])
        self.q1.load_state_dict(state["q1"])
        self.q2.load_state_dict(state["q2"])
        self.value.load_state_dict(state["value"])
        self.target_value.load_state_dict(state["target_value"])
        for name, optimizer in (
            ("policy_optimizer", self.policy_optimizer),
            ("q1_optimizer", self.q1_optimizer),
            ("q2_optimizer", self.q2_optimizer),
            ("value_optimizer", self.value_optimizer),
        ):
            if name in state:
                optimizer.load_state_dict(state[name])
