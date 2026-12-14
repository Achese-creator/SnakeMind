import argparse
from pathlib import Path

import torch

from snakemind.agents.dqn import DQNAgent, train_dqn
from snakemind.env import SnakeEnv
from snakemind.evaluation import (
    evaluate_agent,
    save_results_csv,
    summarize_results,
)


def main():
    parser = argparse.ArgumentParser(
        description="Train and evaluate direction-aware, reward-shaped Double DQN."
    )
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results/direction_aware_double_dqn_shaped"),
        help="Directory for training metrics, evaluation results, and checkpoint.",
    )
    args = parser.parse_args()

    if args.episodes < 1:
        parser.error("--episodes must be at least 1")

    results_dir = args.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)

    train_env_factory = lambda: SnakeEnv(
        size=10,
        max_episode_steps=400,
    )

    eval_env_factory = lambda: SnakeEnv(
        size=10,
        max_episode_steps=10_000,
    )

    agent = DQNAgent(
        observation_shape=(3, 10, 10),
        hidden_dim=128,
        learning_rate=1e-3,
        gamma=0.99,
        epsilon=1.0,
        epsilon_decay=0.995,
        min_epsilon=0.05,
        buffer_size=20_000,
        batch_size=64,
        target_update_interval=500,
        seed=args.seed,
        double_dqn=True,
        direction_aware=True,
    )

    print(
        f"Training direction-aware Double DQN for "
        f"{args.episodes} episodes..."
    )

    agent, history = train_dqn(
        env_factory=train_env_factory,
        episodes=args.episodes,
        seed=args.seed,
        agent=agent,
        learning_starts=500,
        train_frequency=1,
        shaping_scale=1.0,
    )

    training_path = results_dir / "training_metrics.csv"
    save_results_csv(history, training_path)

    final_training_epsilon = agent.epsilon
    agent.epsilon = 0.0

    evaluation_seeds = list(range(100, 110))
    evaluation_results = evaluate_agent(
        agent=agent,
        env_factory=eval_env_factory,
        seeds=evaluation_seeds,
    )

    evaluation_path = results_dir / "evaluation_results.csv"
    save_results_csv(evaluation_results, evaluation_path)

    summary = summarize_results(evaluation_results)

    checkpoint_path = (
        results_dir / "direction_aware_double_dqn_shaped_checkpoint.pt"
    )

    torch.save(
        {
            "algorithm": "Direction-aware Double DQN",
            "double_dqn": True,
            "direction_aware": True,
            "model_state_dict": agent.online_network.state_dict(),
            "target_state_dict": agent.target_network.state_dict(),
            "optimizer_state_dict": agent.optimizer.state_dict(),
            "episodes": args.episodes,
            "seed": args.seed,
            "epsilon": final_training_epsilon,
            "learning_steps": agent.learning_steps,
            "observation_shape": agent.observation_shape,
            "raw_observation_shape": agent.raw_observation_shape,
            "hidden_dim": 128,
        },
        checkpoint_path,
    )

    print("\n=== TRAINING SUMMARY ===")
    print("Algorithm: Direction-aware Double DQN + shaping")
    print(f"Episodes: {len(history)}")
    print(f"Final training epsilon: {final_training_epsilon:.4f}")
    print(f"Replay buffer size: {len(agent.replay_buffer)}")
    print(f"Learning updates: {agent.learning_steps}")

    recent = history[-min(50, len(history)):]
    print(
        f"Last {len(recent)} episode mean score: "
        f"{sum(row['score'] for row in recent) / len(recent):.2f}"
    )

    losses = [
        row["mean_loss"]
        for row in history
        if row["mean_loss"] is not None
    ]
    if losses:
        print(
            f"Mean recorded training loss: "
            f"{sum(losses) / len(losses):.5f}"
        )

    print("\n=== EVALUATION SUMMARY ===")
    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nEvaluation scores by seed:")
    for row in evaluation_results:
        print(
            f"Seed {row['seed']}: score={row['score']}, "
            f"steps={row['survival_steps']}, "
            f"reason={row['termination_reason']}"
        )

    print("\nSaved:")
    print(training_path)
    print(evaluation_path)
    print(checkpoint_path)


if __name__ == "__main__":
    main()
