
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

from snakemind.agents.q_learning.agent import QLearningAgent
from snakemind.agents.q_learning.state import (
    encode_state,
    encode_state_v2,
)
from snakemind.agents.q_learning.training import train_agent
from snakemind.env import SnakeEnv
from snakemind.evaluation import (
    evaluate_agent,
    summarize_results,
    save_results_csv,
)


BOARD_SIZE = 10
MAX_STEPS = 10_000
TRAINING_EPISODES = 5_000

TRAINING_SEEDS = list(range(2026, 2031))
EVALUATION_SEEDS = list(range(100, 120))

# 95% two-sided Student's t critical value for 4 degrees of freedom.
T_CRITICAL = 2.7764451051977987


def make_train_env():
    return SnakeEnv(
        size=BOARD_SIZE,
        max_episode_steps=BOARD_SIZE * BOARD_SIZE * 4,
    )


def make_eval_env():
    return SnakeEnv(
        size=BOARD_SIZE,
        max_episode_steps=MAX_STEPS,
    )


def train_and_evaluate(encoder_name, encoder, training_seed):
    print(
        f"\nTraining {encoder_name} | "
        f"training seed={training_seed}"
    )

    agent, history = train_agent(
        env_factory=make_train_env,
        episodes=TRAINING_EPISODES,
        seed=training_seed,
        agent=QLearningAgent(
            epsilon_decay=0.999,
            seed=training_seed,
            state_encoder=encoder,
        ),
    )

    final_epsilon = agent.epsilon
    visited_states = len(agent.q_table)

    # Evaluation must be greedy, without exploration.
    agent.epsilon = 0.0

    print(
        f"Training complete | "
        f"states={visited_states} | "
        f"final epsilon={final_epsilon:.4f}"
    )

    results = evaluate_agent(
        agent=agent,
        env_factory=make_eval_env,
        seeds=EVALUATION_SEEDS,
    )

    for record in results:
        record["encoder"] = encoder_name
        record["training_seed"] = training_seed

    summary = summarize_results(results)

    run_summary = {
        "encoder": encoder_name,
        "training_seed": training_seed,
        "training_episodes": TRAINING_EPISODES,
        "visited_states": visited_states,
        "final_training_epsilon": final_epsilon,
        **summary,
    }

    print(
        f"Evaluation | "
        f"mean score={summary['mean_score']:.2f} | "
        f"survival={summary['mean_survival_steps']:.1f} | "
        f"completion={summary['board_completion_rate']:.2%}"
    )

    return results, run_summary


def build_paired_comparison(run_summaries):
    by_seed = {}

    for row in run_summaries:
        by_seed.setdefault(row["training_seed"], {})
        by_seed[row["training_seed"]][row["encoder"]] = row

    paired_results = []

    for seed in TRAINING_SEEDS:
        original = by_seed[seed]["original"]
        enhanced = by_seed[seed]["enhanced"]

        paired_results.append({
            "training_seed": seed,
            "original_mean_score": original["mean_score"],
            "enhanced_mean_score": enhanced["mean_score"],
            "score_difference": (
                enhanced["mean_score"] - original["mean_score"]
            ),
            "original_survival": original["mean_survival_steps"],
            "enhanced_survival": enhanced["mean_survival_steps"],
            "survival_difference": (
                enhanced["mean_survival_steps"]
                - original["mean_survival_steps"]
            ),
            "original_visited_states": original["visited_states"],
            "enhanced_visited_states": enhanced["visited_states"],
        })

    return paired_results


def report_paired_results(paired_results):
    score_differences = [
        row["score_difference"] for row in paired_results
    ]

    survival_differences = [
        row["survival_difference"] for row in paired_results
    ]

    difference_mean = mean(score_differences)
    difference_std = stdev(score_differences)

    margin = (
        T_CRITICAL
        * difference_std
        / sqrt(len(score_differences))
    )

    wins = sum(value > 0 for value in score_differences)
    ties = sum(value == 0 for value in score_differences)
    losses = sum(value < 0 for value in score_differences)

    print("\n" + "=" * 65)
    print("EXPERIMENT E: PAIRED ROBUSTNESS RESULTS")
    print("=" * 65)

    for row in paired_results:
        print(
            f"Seed {row['training_seed']}: "
            f"Original={row['original_mean_score']:.2f} | "
            f"Enhanced={row['enhanced_mean_score']:.2f} | "
            f"Difference={row['score_difference']:+.2f}"
        )

    print("\nAGGREGATE RESULTS")
    print(f"Mean paired score difference: {difference_mean:+.2f}")
    print(f"SD of paired differences: {difference_std:.2f}")
    print(
        "95% CI for mean paired score difference: "
        f"[{difference_mean - margin:+.2f}, "
        f"{difference_mean + margin:+.2f}]"
    )
    print(
        "Mean paired survival difference: "
        f"{mean(survival_differences):+.2f}"
    )
    print(f"Enhanced wins: {wins}")
    print(f"Ties: {ties}")
    print(f"Enhanced losses: {losses}")


def main():
    print("=" * 65)
    print("SNAKEMIND: EXPERIMENT E - MULTI-SEED ROBUSTNESS")
    print("=" * 65)

    print(f"Training seeds: {TRAINING_SEEDS}")
    print(f"Evaluation seeds: {EVALUATION_SEEDS}")
    print(f"Episodes per training run: {TRAINING_EPISODES}")

    configurations = [
        ("original", encode_state),
        ("enhanced", encode_state_v2),
    ]

    all_episode_results = []
    all_run_summaries = []

    for encoder_name, encoder in configurations:
        for training_seed in TRAINING_SEEDS:
            results, summary = train_and_evaluate(
                encoder_name,
                encoder,
                training_seed,
            )

            all_episode_results.extend(results)
            all_run_summaries.append(summary)

    paired_results = build_paired_comparison(all_run_summaries)

    output_dir = Path("results/q_learning/experiments")
    output_dir.mkdir(parents=True, exist_ok=True)

    save_results_csv(
        all_episode_results,
        output_dir / "experiment_e_episode_results.csv",
    )

    save_results_csv(
        all_run_summaries,
        output_dir / "experiment_e_run_summary.csv",
    )

    save_results_csv(
        paired_results,
        output_dir / "experiment_e_paired_comparison.csv",
    )

    report_paired_results(paired_results)

    print("\nExperiment E artifacts saved to:")
    print(output_dir)
    print("\nEXPERIMENT E COMPLETE")


if __name__ == "__main__":
    main()
