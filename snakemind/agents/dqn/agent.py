from collections import deque
from typing import NamedTuple

import numpy as np
import torch
from torch import nn

from snakemind.agents.base import Agent
from snakemind.agents.dqn.observations import encode_observation


class Transition(NamedTuple):
    observation: np.ndarray
    action: int
    reward: float
    next_observation: np.ndarray
    terminated: bool


class QNetwork(nn.Module):
    """Small MLP mapping a Snake board observation to action values."""

    def __init__(self, observation_shape: tuple[int, ...], hidden_dim: int = 128):
        super().__init__()

        input_dim = int(np.prod(observation_shape))

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 3),
        )

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        return self.network(observation)


class DQNAgent(Agent):
    """Deep Q-Network agent with experience replay and a target network."""

    def __init__(
        self,
        observation_shape: tuple[int, ...] = (3, 10, 10),
        hidden_dim: int = 128,
        learning_rate: float = 1e-3,
        gamma: float = 0.99,
        epsilon: float = 1.0,
        epsilon_decay: float = 0.995,
        min_epsilon: float = 0.05,
        buffer_size: int = 20_000,
        batch_size: int = 64,
        target_update_interval: int = 500,
        seed: int | None = None,
        double_dqn: bool = False,
        direction_aware: bool = False,
    ):
        if not observation_shape or any(dim < 1 for dim in observation_shape):
            raise ValueError("observation_shape must contain positive dimensions.")
        if hidden_dim < 1:
            raise ValueError("hidden_dim must be positive.")
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")
        if not 0 <= gamma <= 1:
            raise ValueError("gamma must be in [0, 1].")
        if not 0 <= epsilon <= 1:
            raise ValueError("epsilon must be in [0, 1].")
        if not 0 < epsilon_decay <= 1:
            raise ValueError("epsilon_decay must be in (0, 1].")
        if not 0 <= min_epsilon <= epsilon:
            raise ValueError("min_epsilon must be between 0 and epsilon.")
        if buffer_size < 1 or batch_size < 1 or batch_size > buffer_size:
            raise ValueError("Invalid replay buffer or batch size.")
        if target_update_interval < 1:
            raise ValueError("target_update_interval must be positive.")

        self.raw_observation_shape = tuple(observation_shape)
        self.direction_aware = bool(direction_aware)

        if self.direction_aware and (
            len(self.raw_observation_shape) != 3
            or self.raw_observation_shape[0] != 3
        ):
            raise ValueError(
                "Direction-aware DQN requires a three-channel "
                "raw observation shape."
            )

        if self.direction_aware:
            self.observation_shape = (
                7,
                *self.raw_observation_shape[1:],
            )
        else:
            self.observation_shape = self.raw_observation_shape
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon
        self.batch_size = batch_size
        self.target_update_interval = target_update_interval
        self.double_dqn = bool(double_dqn)

        self.rng = np.random.default_rng(seed)

        # Keep initialization reproducible without permanently changing
        # PyTorch's global random-number state.
        with torch.random.fork_rng(devices=[]):
            if seed is not None:
                torch.manual_seed(seed)

            self.online_network = QNetwork(self.observation_shape, hidden_dim)
            self.target_network = QNetwork(self.observation_shape, hidden_dim)

        self.target_network.load_state_dict(self.online_network.state_dict())
        self.target_network.eval()

        self.optimizer = torch.optim.Adam(
            self.online_network.parameters(),
            lr=learning_rate,
        )
        self.loss_function = nn.SmoothL1Loss()

        self.replay_buffer: deque[Transition] = deque(maxlen=buffer_size)
        self.learning_steps = 0

    def reset(self, seed: int | None = None) -> None:
        """Reset episode randomness without discarding learned parameters."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)

    def _prepare_observation(self, observation: np.ndarray) -> np.ndarray:
        observation = np.asarray(observation, dtype=np.float32)

        if observation.shape != self.observation_shape:
            raise ValueError(
                f"Expected observation shape {self.observation_shape}, "
                f"received {observation.shape}."
            )

        if not np.all(np.isfinite(observation)):
            raise ValueError("Observation must contain finite values.")

        return observation

    def act(self, observation: np.ndarray, info: dict) -> int:
        """Choose an action using epsilon-greedy exploration."""
        if self.direction_aware:
            observation = encode_observation(observation, info)

        observation = self._prepare_observation(observation)

        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, 3))

        state_tensor = torch.from_numpy(observation).unsqueeze(0)

        self.online_network.eval()
        with torch.no_grad():
            q_values = self.online_network(state_tensor)[0]
        self.online_network.train()

        return int(torch.argmax(q_values).item())

    def remember(
        self,
        observation: np.ndarray,
        action: int,
        reward: float,
        next_observation: np.ndarray,
        terminated: bool,
        info: dict | None = None,
        next_info: dict | None = None,
    ) -> None:
        """Store a transition for replay."""
        if action not in (0, 1, 2):
            raise ValueError("action must be 0, 1 or 2.")
        if not np.isfinite(reward):
            raise ValueError("reward must be finite.")

        if self.direction_aware:
            if info is None or next_info is None:
                raise ValueError(
                    "Direction-aware replay requires info and next_info."
                )

            observation = encode_observation(observation, info)
            next_observation = encode_observation(
                next_observation,
                next_info,
            )

        state = self._prepare_observation(observation).copy()
        next_state = self._prepare_observation(next_observation).copy()

        self.replay_buffer.append(
            Transition(
                state,
                action,
                float(reward),
                next_state,
                bool(terminated),
            )
        )

    def _compute_targets(
        self,
        rewards: torch.Tensor,
        next_observations: torch.Tensor,
        terminated: torch.Tensor,
    ) -> torch.Tensor:
        """Calculate Bellman targets for standard or Double DQN."""
        with torch.no_grad():
            if self.double_dqn:
                # Online network selects the next action.
                next_actions = self.online_network(
                    next_observations
                ).argmax(dim=1, keepdim=True)

                # Target network evaluates the selected action.
                next_q = self.target_network(
                    next_observations
                ).gather(1, next_actions).squeeze(1)
            else:
                # Standard DQN selects and evaluates with the target network.
                next_q = self.target_network(
                    next_observations
                ).max(dim=1).values

            return rewards + self.gamma * next_q * (1.0 - terminated)

    def learn(self) -> float | None:
        """Perform one standard DQN or Double DQN update."""
        if len(self.replay_buffer) < self.batch_size:
            return None

        indices = self.rng.choice(
            len(self.replay_buffer),
            size=self.batch_size,
            replace=False,
        )
        transitions = [
            self.replay_buffer[int(index)] for index in indices
        ]

        observations = torch.from_numpy(
            np.stack([item.observation for item in transitions])
        )
        actions = torch.tensor(
            [item.action for item in transitions],
            dtype=torch.long,
        )
        rewards = torch.tensor(
            [item.reward for item in transitions],
            dtype=torch.float32,
        )
        next_observations = torch.from_numpy(
            np.stack([item.next_observation for item in transitions])
        )
        terminated = torch.tensor(
            [item.terminated for item in transitions],
            dtype=torch.float32,
        )

        current_q = self.online_network(observations).gather(
            1, actions.unsqueeze(1)
        ).squeeze(1)

        targets = self._compute_targets(
            rewards,
            next_observations,
            terminated,
        )

        loss = self.loss_function(current_q, targets)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_network.parameters(), max_norm=10.0)
        self.optimizer.step()

        self.learning_steps += 1

        if self.learning_steps % self.target_update_interval == 0:
            self.target_network.load_state_dict(
                self.online_network.state_dict()
            )

        return float(loss.item())

    def decay_epsilon(self) -> None:
        """Decay exploration after an episode."""
        self.epsilon = max(
            self.min_epsilon,
            self.epsilon * self.epsilon_decay,
        )
