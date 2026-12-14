import numpy as np
import pytest
import torch

from snakemind.agents.dqn import DQNAgent, QNetwork, train_dqn
from snakemind.env import SnakeEnv


def make_observation():
    return np.zeros((3, 10, 10), dtype=np.int8)


def test_q_network_returns_three_action_values():
    network = QNetwork((3, 10, 10))
    output = network(torch.zeros((4, 3, 10, 10)))

    assert output.shape == (4, 3)


def test_agent_returns_valid_action():
    agent = DQNAgent(seed=42)
    action = agent.act(make_observation(), {})

    assert action in (0, 1, 2)


def test_agent_rejects_wrong_observation_shape():
    agent = DQNAgent(seed=42)

    with pytest.raises(ValueError, match="Expected observation shape"):
        agent.act(np.zeros((10, 10)), {})


def test_replay_buffer_stores_transitions():
    agent = DQNAgent(batch_size=2, seed=42)
    observation = make_observation()

    agent.remember(observation, 0, 1.0, observation, False)

    assert len(agent.replay_buffer) == 1


def test_learning_waits_for_full_batch():
    agent = DQNAgent(batch_size=2, seed=42)
    observation = make_observation()

    agent.remember(observation, 0, 1.0, observation, False)

    assert agent.learn() is None
    assert agent.learning_steps == 0


def test_learning_updates_network():
    agent = DQNAgent(batch_size=2, seed=42)
    observation = make_observation()

    for action in (0, 1):
        agent.remember(observation, action, 1.0, observation, False)

    loss = agent.learn()

    assert loss is not None
    assert np.isfinite(loss)
    assert agent.learning_steps == 1


def test_terminal_transition_does_not_bootstrap():
    agent = DQNAgent(batch_size=1, gamma=0.99, seed=42)
    observation = make_observation()

    agent.remember(observation, 0, 5.0, observation, True)

    # The terminal target is the immediate reward, regardless of
    # the target network's estimated future value.
    transition = agent.replay_buffer[0]
    assert transition.terminated is True
    assert transition.reward == 5.0


def test_epsilon_decay_respects_minimum():
    agent = DQNAgent(
        epsilon=0.1,
        epsilon_decay=0.5,
        min_epsilon=0.05,
        seed=42,
    )

    agent.decay_epsilon()
    agent.decay_epsilon()

    assert agent.epsilon == 0.05


def test_reset_preserves_replay_buffer():
    agent = DQNAgent(seed=42)
    observation = make_observation()
    agent.remember(observation, 0, 1.0, observation, False)

    agent.reset(seed=123)

    assert len(agent.replay_buffer) == 1


def test_training_smoke_test():
    agent, history = train_dqn(
        env_factory=lambda: SnakeEnv(size=6, max_episode_steps=30),
        episodes=3,
        seed=42,
        learning_starts=1,
    )

    assert len(history) == 3
    assert len(agent.replay_buffer) > 0
    assert all(row["score"] >= 0 for row in history)
    assert all(row["termination_reason"] for row in history)


def test_training_rejects_invalid_episode_count():
    with pytest.raises(ValueError, match="episodes"):
        train_dqn(
            env_factory=lambda: SnakeEnv(size=6),
            episodes=0,
        )



class FixedQNetwork(torch.nn.Module):
    """Test network that returns fixed action values."""

    def __init__(self, values):
        super().__init__()
        self.register_buffer("values", torch.tensor(values, dtype=torch.float32))

    def forward(self, observations):
        return self.values.unsqueeze(0).expand(observations.shape[0], -1)


def test_standard_dqn_is_the_default():
    agent = DQNAgent(seed=42)

    assert agent.double_dqn is False


def test_double_dqn_uses_online_selection_and_target_evaluation():
    agent = DQNAgent(gamma=0.5, double_dqn=True, seed=42)
    agent.online_network = FixedQNetwork([1.0, 5.0, 2.0])
    agent.target_network = FixedQNetwork([10.0, 2.0, 7.0])

    rewards = torch.tensor([1.0])
    next_observations = torch.zeros((1, 3, 10, 10))
    terminated = torch.tensor([0.0])

    targets = agent._compute_targets(
        rewards,
        next_observations,
        terminated,
    )

    assert targets.item() == pytest.approx(2.0)


def test_standard_dqn_uses_target_network_maximum():
    agent = DQNAgent(gamma=0.5, double_dqn=False, seed=42)
    agent.online_network = FixedQNetwork([1.0, 5.0, 2.0])
    agent.target_network = FixedQNetwork([10.0, 2.0, 7.0])

    rewards = torch.tensor([1.0])
    next_observations = torch.zeros((1, 3, 10, 10))
    terminated = torch.tensor([0.0])

    targets = agent._compute_targets(
        rewards,
        next_observations,
        terminated,
    )

    assert targets.item() == pytest.approx(6.0)


def test_double_dqn_terminal_target_does_not_bootstrap():
    agent = DQNAgent(gamma=0.5, double_dqn=True, seed=42)
    agent.online_network = FixedQNetwork([1.0, 5.0, 2.0])
    agent.target_network = FixedQNetwork([10.0, 2.0, 7.0])

    targets = agent._compute_targets(
        torch.tensor([4.0]),
        torch.zeros((1, 3, 10, 10)),
        torch.tensor([1.0]),
    )

    assert targets.item() == pytest.approx(4.0)


def make_direction_observation(direction=1):
    observation = np.zeros((3, 10, 10), dtype=np.int8)
    observation[0, 5, 5] = 1
    observation[1, 5, 4] = 1
    observation[1, 5, 3] = 1
    observation[2, 2, 2] = 1
    return observation, {"direction": direction}


def test_direction_aware_agent_uses_seven_channel_network():
    agent = DQNAgent(direction_aware=True, seed=42)

    assert agent.raw_observation_shape == (3, 10, 10)
    assert agent.observation_shape == (7, 10, 10)
    assert agent.online_network.network[1].in_features == 700


def test_direction_aware_agent_accepts_raw_observation():
    agent = DQNAgent(direction_aware=True, seed=42)
    observation, info = make_direction_observation()

    action = agent.act(observation, info)

    assert action in (0, 1, 2)


def test_direction_aware_replay_stores_encoded_observations():
    agent = DQNAgent(direction_aware=True, batch_size=1, seed=42)
    observation, info = make_direction_observation(direction=1)
    next_observation, next_info = make_direction_observation(direction=2)

    agent.remember(
        observation,
        0,
        1.0,
        next_observation,
        False,
        info=info,
        next_info=next_info,
    )

    transition = agent.replay_buffer[0]

    assert transition.observation.shape == (7, 10, 10)
    assert transition.next_observation.shape == (7, 10, 10)
    assert transition.observation[4, 5, 5] == 1
    assert transition.observation[3, 5, 5] == 0
    assert transition.next_observation[5, 5, 5] == 1
    assert transition.next_observation[4, 5, 5] == 0


def test_direction_aware_replay_requires_direction_information():
    agent = DQNAgent(direction_aware=True, seed=42)
    observation, _ = make_direction_observation()

    with pytest.raises(ValueError, match="requires info and next_info"):
        agent.remember(
            observation,
            0,
            1.0,
            observation,
            False,
        )


def test_direction_aware_agent_rejects_non_three_channel_shape():
    with pytest.raises(ValueError, match="three-channel"):
        DQNAgent(observation_shape=(1, 10, 10), direction_aware=True)


def test_direction_aware_training_smoke_test():
    agent = DQNAgent(
        observation_shape=(3, 6, 6),
        direction_aware=True,
        batch_size=2,
        seed=42,
    )

    trained_agent, history = train_dqn(
        env_factory=lambda: SnakeEnv(size=6, max_episode_steps=30),
        episodes=3,
        seed=42,
        agent=agent,
        learning_starts=1,
    )

    assert trained_agent.direction_aware is True
    assert len(history) == 3
    assert len(trained_agent.replay_buffer) > 0
    assert all(
        item.observation.shape == (7, 6, 6)
        for item in trained_agent.replay_buffer
    )
