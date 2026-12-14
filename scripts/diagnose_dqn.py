import argparse
from collections import Counter

import numpy as np
import torch

from snakemind.agents.dqn import DQNAgent
from snakemind.env import SnakeEnv


def food_distance(info):
    head = info["head"]
    food = info["food"]

    if food is None:
        return None

    return abs(head[0] - food[0]) + abs(head[1] - food[1])


def diagnose(checkpoint_path, seeds, max_steps):
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    agent = DQNAgent(
        observation_shape=tuple(checkpoint["observation_shape"]),
        hidden_dim=checkpoint["hidden_dim"],
        double_dqn=checkpoint.get("double_dqn", False),
        epsilon=0.0,
        min_epsilon=0.0,
        seed=checkpoint["seed"],
    )
    agent.online_network.load_state_dict(checkpoint["model_state_dict"])
    agent.online_network.eval()
    agent.epsilon = 0.0

    print(f"Checkpoint: {checkpoint_path}")
    print(f"Algorithm: {checkpoint['algorithm']}")
    print(f"Training episodes: {checkpoint['episodes']}")
    print(f"Learning updates: {checkpoint['learning_steps']}")

    for seed in seeds:
        env = SnakeEnv(size=10, max_episode_steps=max_steps)
        observation, info = env.reset(seed=seed)

        actions = Counter()
        observations = set()
        distances = []

        initial_distance = food_distance(info)
        if initial_distance is not None:
            distances.append(initial_distance)

        steps = 0

        while steps < max_steps:
            observations.add(observation.tobytes())

            action = agent.act(observation, info)
            actions[action] += 1

            observation, reward, terminated, truncated, info = env.step(action)
            steps += 1

            distance = food_distance(info)
            if distance is not None:
                distances.append(distance)

            if terminated or truncated:
                break

        total_actions = sum(actions.values())
        print(f"\nSeed {seed}")
        print(f"  Steps: {steps}")
        print(f"  Score: {info['score']}")
        print(f"  Food collected: {info['score'] // 10}")
        print(f"  Termination: {info['termination_reason']}")
        print(f"  Initial food distance: {initial_distance}")
        print(f"  Minimum food distance: {min(distances) if distances else None}")
        print(f"  Action counts: {dict(sorted(actions.items()))}")
        print(f"  Unique observations: {len(observations)}")
        print(
            f"  Most common action share: "
            f"{max(actions.values()) / total_actions:.3f}"
        )

        env.close()


def main():
    parser = argparse.ArgumentParser(
        description="Diagnose a trained SnakeMind DQN checkpoint."
    )
    parser.add_argument(
        "--checkpoint",
        default="results/double_dqn_shaped/double_dqn_shaped_checkpoint.pt",
    )
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(100, 110)))
    args = parser.parse_args()

    if args.max_steps < 1:
        parser.error("--max-steps must be positive")

    diagnose(args.checkpoint, args.seeds, args.max_steps)


if __name__ == "__main__":
    main()
