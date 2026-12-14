from collections.abc import Callable
from typing import Any

import numpy as np

from snakemind.agents.dqn.agent import DQNAgent
from snakemind.agents.dqn.rewards import shape_reward


def train_dqn(
    env_factory: Callable[[], Any],
    episodes: int = 1000,
    seed: int = 42,
    agent: DQNAgent | None = None,
    learning_starts: int = 500,
    train_frequency: int = 1,
    shaping_scale: float = 0.0,
) -> tuple[DQNAgent, list[dict]]:
    """
    Train DQN with optional potential-based food-distance reward shaping.

    Environment rewards remain unchanged. Shaping is applied only to
    rewards stored in the replay buffer.

    True terminal states do not bootstrap. Time-limit truncations do.
    """
    if episodes < 1:
        raise ValueError("episodes must be at least 1.")
    if learning_starts < 0:
        raise ValueError("learning_starts cannot be negative.")
    if train_frequency < 1:
        raise ValueError("train_frequency must be positive.")
    if shaping_scale < 0:
        raise ValueError("shaping_scale cannot be negative.")

    env = env_factory()

    if agent is None:
        agent = DQNAgent(
            observation_shape=env.observation_space.shape,
            seed=seed,
        )
    elif tuple(env.observation_space.shape) != agent.raw_observation_shape:
        env.close()
        raise ValueError("Agent and environment observation shapes do not match.")

    history = []
    total_steps = 0
    board_size = env.unwrapped.size

    try:
        for episode in range(episodes):
            agent.reset(seed=seed + 1_000_000 + episode)
            observation, info = env.reset(seed=seed + episode)

            episode_return = 0.0
            training_reward_return = 0.0
            losses = []
            terminated = False
            truncated = False

            while not (terminated or truncated):
                action = agent.act(observation, info)

                (
                    next_observation,
                    reward,
                    terminated,
                    truncated,
                    next_info,
                ) = env.step(action)

                training_reward = shape_reward(
                    reward=float(reward),
                    current_info=info,
                    next_info=next_info,
                    board_size=board_size,
                    gamma=agent.gamma,
                    scale=shaping_scale,
                    terminated=terminated,
                )

                agent.remember(
                    observation=observation,
                    action=action,
                    reward=training_reward,
                    next_observation=next_observation,
                    terminated=terminated,
                    info=info,
                    next_info=next_info,
                )

                total_steps += 1

                if (
                    total_steps >= learning_starts
                    and total_steps % train_frequency == 0
                ):
                    loss = agent.learn()
                    if loss is not None:
                        losses.append(loss)

                # Keep the original environment return separately.
                episode_return += float(reward)
                training_reward_return += training_reward

                observation = next_observation
                info = next_info

            agent.decay_epsilon()

            history.append(
                {
                    "episode": episode + 1,
                    "score": info["score"],
                    "survival_steps": info["steps"],
                    "episode_return": episode_return,
                    "training_reward_return": training_reward_return,
                    "final_length": info["length"],
                    "terminated": terminated,
                    "truncated": truncated,
                    "termination_reason": info["termination_reason"],
                    "epsilon": agent.epsilon,
                    "mean_loss": float(np.mean(losses)) if losses else None,
                    "learning_steps": agent.learning_steps,
                    "replay_size": len(agent.replay_buffer),
                }
            )

    finally:
        env.close()

    return agent, history
