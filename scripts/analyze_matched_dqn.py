import csv
import math
from pathlib import Path

TRAINING_SEEDS = range(2026, 2031)
EVALUATION_SEEDS = set(range(100, 110))

RUNS = {
    "baseline": {
        2026: Path("results/double_dqn_shaped"),
        **{
            seed: Path(f"results/matched/baseline/seed_{seed}")
            for seed in range(2027, 2031)
        },
    },
    "direction_aware": {
        2026: Path("results/direction_aware_double_dqn_shaped"),
        **{
            seed: Path(f"results/matched/direction_aware/seed_{seed}")
            for seed in range(2027, 2031)
        },
    },
}

METRICS = (
    "score",
    "survival_steps",
    "episode_return",
    "final_length",
)

# Two-sided 95% Student-t critical value for 4 degrees of freedom.
T_CRITICAL_DF4 = 2.7764451051977987


def load_evaluations(path):
    with path.open(newline="") as file:
        rows = list(csv.DictReader(file))

    if len(rows) != 10:
        raise ValueError(f"{path}: expected 10 rows, found {len(rows)}")

    parsed = {}
    for row in rows:
        seed = int(row["seed"])
        if seed in parsed:
            raise ValueError(f"{path}: duplicate evaluation seed {seed}")

        parsed[seed] = {
            "score": float(row["score"]),
            "survival_steps": float(row["survival_steps"]),
            "episode_return": float(row["episode_return"]),
            "final_length": float(row["final_length"]),
            "collision": row["termination_reason"] == "collision",
        }

    if set(parsed) != EVALUATION_SEEDS:
        raise ValueError(
            f"{path}: expected evaluation seeds "
            f"{sorted(EVALUATION_SEEDS)}, found {sorted(parsed)}"
        )

    return parsed


def mean(values):
    return sum(values) / len(values)


def sample_sd(values):
    if len(values) < 2:
        return 0.0
    average = mean(values)
    return math.sqrt(
        sum((value - average) ** 2 for value in values) / (len(values) - 1)
    )


def confidence_interval(values):
    average = mean(values)
    if len(values) < 2:
        return average, average

    margin = (
        T_CRITICAL_DF4
        * sample_sd(values)
        / math.sqrt(len(values))
    )
    return average - margin, average + margin


def main():
    evaluations = {}
    run_summaries = []

    for model, seed_paths in RUNS.items():
        for training_seed in TRAINING_SEEDS:
            path = seed_paths[training_seed] / "evaluation_results.csv"
            if not path.exists():
                raise FileNotFoundError(path)

            rows = load_evaluations(path)
            evaluations[(model, training_seed)] = rows

            summary = {
                "model": model,
                "training_seed": training_seed,
                "episodes": len(rows),
                "collision_rate": mean(
                    [float(row["collision"]) for row in rows.values()]
                ),
            }
            for metric in METRICS:
                summary[f"mean_{metric}"] = mean(
                    [row[metric] for row in rows.values()]
                )
                summary[f"std_{metric}"] = sample_sd(
                    [row[metric] for row in rows.values()]
                )
            run_summaries.append(summary)

    paired_rows = []
    paired_seed_summaries = []

    for training_seed in TRAINING_SEEDS:
        baseline = evaluations[("baseline", training_seed)]
        variant = evaluations[("direction_aware", training_seed)]

        differences = {metric: [] for metric in METRICS}
        collision_differences = []

        for evaluation_seed in sorted(EVALUATION_SEEDS):
            base_row = baseline[evaluation_seed]
            variant_row = variant[evaluation_seed]

            row = {
                "training_seed": training_seed,
                "evaluation_seed": evaluation_seed,
            }
            for metric in METRICS:
                difference = variant_row[metric] - base_row[metric]
                row[f"baseline_{metric}"] = base_row[metric]
                row[f"direction_aware_{metric}"] = variant_row[metric]
                row[f"difference_{metric}"] = difference
                differences[metric].append(difference)

            collision_difference = (
                float(variant_row["collision"])
                - float(base_row["collision"])
            )
            row["baseline_collision"] = base_row["collision"]
            row["direction_aware_collision"] = variant_row["collision"]
            row["difference_collision"] = collision_difference
            collision_differences.append(collision_difference)
            paired_rows.append(row)

        seed_summary = {"training_seed": training_seed}
        for metric in METRICS:
            seed_summary[f"mean_difference_{metric}"] = mean(
                differences[metric]
            )
        seed_summary["mean_difference_collision"] = mean(
            collision_differences
        )
        paired_seed_summaries.append(seed_summary)

    output_dir = Path("results/matched")
    output_dir.mkdir(parents=True, exist_ok=True)

    run_fields = list(run_summaries[0])
    with (output_dir / "run_summaries.csv").open(
        "w", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=run_fields)
        writer.writeheader()
        writer.writerows(run_summaries)

    paired_fields = list(paired_rows[0])
    with (output_dir / "paired_evaluation_differences.csv").open(
        "w", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=paired_fields)
        writer.writeheader()
        writer.writerows(paired_rows)

    seed_fields = list(paired_seed_summaries[0])
    with (output_dir / "paired_training_seed_differences.csv").open(
        "w", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=seed_fields)
        writer.writeheader()
        writer.writerows(paired_seed_summaries)

    print("=== PER-RUN EVALUATION MEANS ===")
    print(
        f"{'Model':<18} {'Train seed':>10} {'Score':>9} "
        f"{'Survival':>11} {'Return':>11} {'Collisions':>11}"
    )
    for row in run_summaries:
        print(
            f"{row['model']:<18} "
            f"{row['training_seed']:>10} "
            f"{row['mean_score']:>9.3f} "
            f"{row['mean_survival_steps']:>11.1f} "
            f"{row['mean_episode_return']:>11.3f} "
            f"{row['collision_rate'] * 100:>10.1f}%"
        )

    print("\n=== MODEL-LEVEL MEANS ACROSS FIVE TRAINING SEEDS ===")
    for model in ("baseline", "direction_aware"):
        rows = [row for row in run_summaries if row["model"] == model]
        print(
            f"{model}: "
            f"score={mean([row['mean_score'] for row in rows]):.3f}, "
            f"survival={mean([row['mean_survival_steps'] for row in rows]):.1f}, "
            f"return={mean([row['mean_episode_return'] for row in rows]):.3f}, "
            f"collision_rate={mean([row['collision_rate'] for row in rows]) * 100:.1f}%"
        )

    print("\n=== PAIRED DIFFERENCES: DIRECTION-AWARE MINUS BASELINE ===")
    for metric in (*METRICS, "collision"):
        key = f"mean_difference_{metric}"
        values = [row[key] for row in paired_seed_summaries]
        average = mean(values)
        lower, upper = confidence_interval(values)
        print(
            f"{metric}: mean difference={average:.4f}, "
            f"95% CI=[{lower:.4f}, {upper:.4f}], "
            f"training-seed SD={sample_sd(values):.4f}"
        )

    score_differences = [
        row["mean_difference_score"] for row in paired_seed_summaries
    ]
    wins = sum(value > 0 for value in score_differences)
    ties = sum(value == 0 for value in score_differences)
    losses = sum(value < 0 for value in score_differences)

    print(
        f"\nTraining-seed score comparison: "
        f"{wins} improved, {ties} tied, {losses} regressed."
    )
    print("\nSaved analysis:")
    print(output_dir / "run_summaries.csv")
    print(output_dir / "paired_evaluation_differences.csv")
    print(output_dir / "paired_training_seed_differences.csv")


if __name__ == "__main__":
    main()
