
# SnakeMind — Project Plan

## 1. Project identity

**Name:** SnakeMind

**Description:** A comparative reinforcement learning research environment for autonomous Snake agents.

**Central research question:**

Can an agent learn to maximize food collection and survival in a constrained environment, and how does combining learned policies with safety mechanisms affect its performance?

SnakeMind is one shared research environment with interchangeable agents, not a collection of unrelated Snake implementations.

## 2. Locked architectural decisions

- One common Snake game engine.
- A Gymnasium-compatible environment API.
- A shared observation and action interface for all agents.
- Interchangeable agents using the same environment.
- One shared evaluation and experiment framework.
- Reproducible experiments with configurable random seeds.
- Separate training and evaluation.
- Checkpointing and training resumption.
- Metrics saved to CSV and visualized.
- A dashboard and interactive demonstration.
- Portable training workflows across Codespaces, Colab and Kaggle.
- No dependence on paid cloud services for the basic project workflow.

## 3. Planned agents and experiments

1. Random agent — simple baseline.
2. Hamiltonian-cycle agent — deterministic planning baseline.
3. Tabular Q-Learning.
4. Deep Q-Network (DQN).
5. Double DQN.
6. Proximal Policy Optimization (PPO).
7. NEAT — neuroevolution, evaluated separately from conventional gradient-based RL.
8. Hybrid RL — learned policies combined with safety constraints.
9. Self-play and multi-agent experiments.

## 4. Implementation roadmap

### Milestone 1 — Environment foundation

**Status: Implemented**

- [x] Implement the shared Snake environment.
- [x] Define observation and action spaces.
- [x] Implement food spawning, movement, rewards and collisions.
- [x] Handle episode termination and truncation correctly.
- [x] Add deterministic seeding.
- [x] Add environment unit tests.
- [x] Run Gymnasium environment validation.
- [x] Add a configurable episode step limit.
- [x] Add an RGB-array rendering interface.
- [ ] Build a separate interactive graphical viewer.

### Milestone 2 — Baseline agents

**Status: Implemented**

- [x] Define a common agent interface.
- [x] Implement random agent.
- [x] Implement Hamiltonian-cycle agent.
- [x] Verify both agents against the same environment.
- [x] Establish baseline evaluation metrics.
- [x] Implement a shared multi-seed evaluation runner.
- [x] Export per-episode evaluation results to CSV.
- [x] Verify reproducibility of evaluation runs.

### Milestone 3 — Tabular reinforcement learning

**Status: Implemented; persistence verification outstanding**

- [x] Design a compact state representation.
- [x] Implement Q-Learning.
- [x] Add configurable hyperparameters.
- [x] Implement the original 10-feature state representation.
- [x] Implement the enhanced 13-feature state representation.
- [x] Integrate configurable state encoders into training and evaluation.
- [x] Run controlled experiments comparing state representations.
- [x] Evaluate across multiple training and evaluation seeds.
- [x] Record experiment results and document findings.
- [ ] Verify Q-table save/load and reproducible training resumption.

**Research finding:** The enhanced encoder achieved a positive mean paired score difference in the five-seed comparison, but its 95% confidence interval included zero. The result is inconclusive. Both encoders are retained as experimental baselines.

### Milestone 4 — Deep reinforcement learning

**Status: Core implementation and initial experiments completed**

- [x] Implement DQN using PyTorch.
- [x] Add experience replay.
- [x] Add online and target networks.
- [x] Implement epsilon-greedy exploration.
- [x] Handle terminal states and time-limit bootstrapping.
- [x] Implement Double DQN.
- [x] Implement potential-based reward shaping.
- [x] Implement direction-aware observations.
- [x] Add training and evaluation scripts.
- [x] Save training metrics, evaluation results and model checkpoints.
- [x] Add unit tests for DQN, observation encoding and reward shaping.
- [x] Run matched multi-seed comparisons.
- [ ] Verify checkpoint loading and training resumption.
- [ ] Improve learned-agent performance against the planning baseline.

**Research finding:** Direction-aware observations produced a slightly higher mean score in the matched experiment, but the paired confidence interval included zero. Neither learned variant has demonstrated reliable performance comparable to the Hamiltonian baseline.

### Milestone 5 — Policy optimization

**Status: Not started**

- [ ] Implement PPO.
- [ ] Define appropriate observation preprocessing.
- [ ] Compare PPO with DQN and baseline agents.

### Milestone 6 — Neuroevolution

**Status: Not started**

- [ ] Implement NEAT.
- [ ] Define neural network inputs and outputs.
- [ ] Evaluate population-based learning.
- [ ] Compare NEAT with RL approaches.

### Milestone 7 — Hybrid safety mechanisms

**Status: Not started**

- [ ] Define safety constraints.
- [ ] Implement a safety/action-filtering mechanism.
- [ ] Compare unconstrained and safety-constrained policies.
- [ ] Measure the impact on survival and food collection.

### Milestone 8 — Self-play and multi-agent research

**Status: Not started**

- [ ] Define multi-agent environment requirements.
- [ ] Implement self-play experiments where appropriate.
- [ ] Evaluate multi-agent behaviour and limitations.

### Milestone 9 — Rigorous evaluation

**Status: Partially implemented**

- [x] Establish shared evaluation procedures.
- [x] Use separate training and evaluation seeds.
- [x] Run multi-seed Q-learning comparisons.
- [x] Run matched multi-seed DQN comparisons.
- [x] Calculate paired differences between model variants.
- [x] Calculate 95% confidence intervals across training-seed results.
- [x] Export experiment summaries and paired comparisons to CSV.
- [ ] Expand the number of independent training seeds.
- [ ] Evaluate additional algorithms under matched conditions.
- [ ] Investigate performance gaps between learned agents and planning baselines.
- [ ] Establish a consistent final reporting protocol for all algorithms.

### Milestone 10 — Dashboard and public demonstration

**Status: Not started**

- [ ] Build an interactive dashboard.
- [ ] Visualize Snake gameplay.
- [ ] Show agent comparisons and evaluation metrics.
- [ ] Allow users to select agents and experiments.
- [ ] Prepare a reproducible public demo.
- [ ] Document architecture, methodology and findings.

## 5. Evaluation principles

- No invented performance claims or unmeasured improvement percentages.
- Use multiple seeds rather than relying on one successful run.
- Compare agents under equivalent conditions.
- Preserve configurations, checkpoints and experiment results.
- Distinguish training performance from evaluation performance.
- Report limitations and failed experiments honestly.
- Treat small pilot evaluations as preliminary evidence.
- Use confidence intervals and appropriate statistical comparisons for research claims.
- Treat independently trained models, rather than individual episodes from the same trained model, as the experimental units when comparing training-seed performance.

## 6. Technology direction

### Core

- Python
- Gymnasium
- NumPy
- pytest
- PyTorch

### Later milestones

- Stable-Baselines3
- Pygame
- TensorBoard
- Matplotlib
- Streamlit
- NEAT implementation/library

Dependencies will be introduced when their milestone requires them.

## 7. Compute and artifact strategy

- GitHub Codespaces: primary development, testing and integration.
- Google Colab: optional GPU training.
- Kaggle Notebooks: alternative training environment.
- Lightning AI: optional additional compute.
- GitHub: source code, documentation and experiment configurations.
- Hugging Face Spaces: potential public demo hosting.

Cloud GPU availability is not guaranteed. Training must support checkpoints, resumption and portable configurations. Important artifacts must not exist only in temporary notebook storage.

## 8. Outstanding design considerations

These are explicitly retained for review and implementation:

- Maximum episode length and truncation semantics.
- Interactive graphical viewer beyond RGB-array rendering.
- Observation representation comparisons.
- Reward design and reward-shaping risks.
- Action masking and safety-filter design.
- Evaluation protocol and statistical uncertainty.
- Training performance and experiment tracking.
- Checkpoint portability and artifact persistence.
- Multi-agent environment design.
- Dashboard deployment and reproducibility.

## 9. Current project status

- [x] GitHub repository created.
- [x] Python 3.14.2 virtual environment created.
- [x] Initial dependencies installed and verified.
- [x] Shared Gymnasium environment implemented and validated.
- [x] Environment unit tests implemented.
- [x] Random and Hamiltonian baseline agents implemented.
- [x] Shared evaluation runner implemented.
- [x] Baseline evaluation results generated and saved.
- [x] Tabular Q-Learning implemented.
- [x] Original and enhanced state encoders implemented.
- [x] Q-learning experiments A–E completed.
- [x] DQN and Double DQN implementations completed.
- [x] Potential-based reward shaping implemented.
- [x] Direction-aware observations implemented.
- [x] DQN training and evaluation scripts implemented.
- [x] Matched multi-seed DQN comparison completed.
- [x] Experiment analysis and CSV exports implemented.

**Current verified test suite:** 93 tests passed.

**Initial baseline evaluation:** 10 evaluation seeds (100–109), 10 × 10 board, maximum 10,000 steps per episode.

| Metric | RandomAgent | HamiltonianAgent |
|---|---:|---:|
| Mean score | 0 | 97 |
| Mean survival steps | 16.5 | 2,419.6 |
| Mean final length | 3 | 100 |
| Board completion rate | 0% | 100% |

These are initial pilot results, not final statistical conclusions.

**Current learned-agent position:** Tabular Q-learning and DQN-family agents are implemented, but their performance remains substantially below the Hamiltonian planning baseline. Neither DQN variant completed the board in the matched evaluation.

**Immediate research priorities:**

1. Diagnose why DQN-family agents struggle to collect food consistently.
2. Verify checkpoint loading and training resumption.
3. Improve the quality and stability of learned policies.
4. Expand independent training-seed evaluations.
5. Establish stronger learned-agent benchmarks before introducing PPO or NEAT.

The project should prioritize experimental quality and measurable progress over adding algorithms without a clear research purpose.

## 10. Implementation notes — December 2026

### Environment and baselines

- Python 3.14.2 is the active project interpreter.
- Gymnasium 1.4.0, NumPy 2.5.5 and pytest 9.2.0 verified.
- Shared Gymnasium-compatible Snake environment implemented.
- Relative three-action control implemented.
- Three-channel binary observation implemented.
- Seeded food spawning implemented.
- Collision, board completion and time-limit handling implemented.
- RGB-array rendering implemented.
- Common agent interface implemented.
- Random baseline implemented.
- Hamiltonian-cycle baseline implemented for supported even square boards.
- Evaluation metrics include score, survival steps, episode return, final length and termination reason.
- Per-episode CSV export implemented.
- Initial baseline evaluation completed.

### Tabular Q-learning

- Tabular Q-Learning agent implemented and tested.
- Q-Learning training and comparison runners implemented.
- Three exploration schedule experiments completed.
- Enhanced 13-feature state encoder implemented and tested.
- Configurable state encoder integrated into training and evaluation.
- Experiment D completed and results saved.
- Experiment E completed using five matched training seeds.
- Both state encoders retained because the observed improvement was statistically inconclusive.
- Q-table persistence and training resumption still require verification.

### Deep reinforcement learning

- PyTorch DQN implementation completed.
- Online and target networks implemented.
- Experience replay implemented.
- Double DQN implemented.
- Epsilon-greedy exploration implemented.
- Terminal-state handling and time-limit bootstrapping implemented.
- Potential-based reward shaping implemented.
- Direction-aware seven-channel observation encoder implemented.
- Training and evaluation scripts implemented.
- Model checkpoints and experiment CSVs generated.
- Matched five-training-seed comparison completed.
- Checkpoint loading and training resumption still require verification.
- Learned-agent performance remains an open research problem.

### Remaining work

- Interactive graphical viewer.
- Q-table persistence verification.
- DQN checkpoint resumption verification.
- Improved learned-agent performance.
- Expanded statistical evaluation.
- PPO and NEAT implementations.
- Hybrid safety mechanisms.
- Self-play and multi-agent experiments.
- Dashboard and public demonstration.

Update this section as work is completed. A task is only complete when its implementation and relevant verification are done.

---

# Research Log

## Tabular Q-Learning: Exploration Schedule Experiments

Three controlled experiments compared epsilon decay schedules over 5,000 training episodes. All other training and evaluation settings were held constant.

| Experiment | Epsilon decay | Final epsilon | Evaluation mean score |
|---|---:|---:|---:|
| A | 0.995 | 0.05 | 14.8 |
| B | 0.999 | 0.05 | 16.0 |
| C | 0.9995 | 0.0821 | 15.8 |

Evaluation used 10 seeds. These are pilot results, not statistically conclusive comparisons.

Experiment B is the working configuration from these initial trials. It achieved the highest observed evaluation mean score and showed gradual learning before reaching a plateau.

Experiment C retained more exploration throughout training and had not reached the same training performance by episode 5,000.

The original 10-feature state representation may cause state aliasing: different physical snake configurations can map to the same encoded state. This is a known limitation of the abstraction and a candidate explanation for the learning plateau, not a proven cause.

## Tabular Q-Learning: Experiment D — Enhanced State Representation

Experiment D evaluated a richer 13-feature state representation against the original 10-feature representation used in Experiment B.

The enhanced encoder retains the original 10 features and adds three relative obstacle-distance features:

- Distance to an obstacle straight ahead.
- Distance to an obstacle to the right.
- Distance to an obstacle to the left.

Each distance feature is capped at four free cells.

### Controlled experiment configuration

| Parameter | Configuration |
|---|---:|
| Board size | 10 × 10 |
| Training episodes | 5,000 |
| Training seed | 2026 |
| Evaluation seeds | 100–109 |
| Learning rate | 0.1 |
| Discount factor | 0.99 |
| Epsilon decay | 0.999 |
| Minimum epsilon | 0.05 |
| State features | 13 |

The environment, reward function, training duration, exploration schedule and evaluation protocol were held constant relative to Experiment B.

### Training progression

| Episode block | Mean training score |
|---|---:|
| 1–500 | 0.54 |
| 501–1,000 | 1.84 |
| 1,001–1,500 | 2.95 |
| 1,501–2,000 | 4.58 |
| 2,001–2,500 | 6.39 |
| 2,501–3,000 | 8.60 |
| 3,001–3,500 | 10.14 |
| 3,501–4,000 | 10.59 |
| 4,001–4,500 | 10.42 |
| 4,501–5,000 | 10.62 |

Training performance improved substantially before showing a plateau in the final 1,500 episodes. These are exploratory training scores; evaluation uses a greedy policy with exploration disabled.

### Evaluation comparison: Experiment B versus D

| Metric | Experiment B: 10 features | Experiment D: 13 features |
|---|---:|---:|
| Mean score | 16.0 | 18.7 |
| Score standard deviation | Not recorded here | 4.27 |
| Mean survival steps | 145.8 | 204.3 |
| Mean episode return | 148.552 | 174.967 |
| Mean final length | 19.0 | 21.7 |
| Board completion rate | 0% | 0% |
| Visited Q-table states | 188 | 3,317 |

Paired evaluation on the same ten seeds:

- Experiment D scored higher on 7 seeds.
- The agents tied on 1 seed.
- Experiment D scored lower on 2 seeds.
- Mean paired score difference (D minus B): +2.70.
- Mean paired survival difference: +58.50 steps.

The enhanced encoder visited approximately 17.6 times as many distinct states as Experiment B. This indicates a substantially larger effective tabular state space, with a corresponding potential increase in learning sparsity.

### Interpretation and limitations

Experiment D was the strongest observed tabular Q-Learning configuration under this pilot protocol. Its aggregate evaluation score, survival time, return and final length exceeded Experiment B.

The ten-seed comparison was not sufficient to establish statistical significance or generalization. The results do not prove that the added features eliminate state aliasing. Neither learned policy completed the board.

The increased number of visited states may improve state discrimination while also distributing experience across a larger Q-table.

**Research decision:** Retain both the original 10-feature and enhanced 13-feature encoders. Experiment E found a positive but statistically inconclusive mean paired score difference. Neither encoder is designated as definitively superior.

Experiment D CSV artifacts:

- `results/q_learning/experiments/experiment_d_training.csv`
- `results/q_learning/experiments/experiment_d_comparison.csv`

## Tabular Q-Learning: Experiment E — Multi-Seed Robustness

Experiment E investigated whether the improvement observed with the enhanced 13-feature encoder in Experiment D was reproducible across independent training runs.

### Experimental configuration

| Parameter | Configuration |
|---|---:|
| Board size | 10 × 10 |
| Encoders | Original 10-feature and enhanced 13-feature |
| Independent training seeds | 2026–2030 |
| Training episodes per run | 5,000 |
| Evaluation seeds per trained agent | 100–119 |
| Epsilon decay | 0.999 |
| Minimum epsilon | 0.05 |
| Evaluation exploration | Disabled |

Both encoders used matched training seeds and identical evaluation seeds.

### Results

| Metric | Original | Enhanced |
|---|---:|---:|
| Mean score across training runs | 17.26 | 18.46 |
| Mean survival across training runs | 166.70 | 313.24 |
| Mean visited Q-table states | 189 | 3,327 |
| Board completion rate | 0% | 0% |

### Paired training-run comparison

| Training seed | Original mean score | Enhanced mean score | Difference |
|---|---:|---:|---:|
| 2026 | 17.20 | 19.80 | +2.60 |
| 2027 | 16.80 | 18.35 | +1.55 |
| 2028 | 15.65 | 16.80 | +1.15 |
| 2029 | 19.55 | 18.55 | -1.00 |
| 2030 | 17.10 | 18.80 | +1.70 |

- Mean paired score difference: +1.20.
- Standard deviation of paired differences: 1.34.
- 95% confidence interval: [-0.46, +2.86].
- Enhanced encoder wins: 4.
- Ties: 0.
- Enhanced encoder losses: 1.
- Mean paired survival difference: +146.54 steps.

### Interpretation

The enhanced encoder achieved a higher mean score in four of five matched training runs. However, the 95% confidence interval for the mean paired score difference includes zero. The experiment therefore does not establish a statistically significant improvement.

The enhanced encoder also visited approximately 3,327 states compared with 189 for the original encoder. Its larger state space may increase learning sparsity.

The enhanced encoder's survival results were highly variable. In particular, training seed 2028 produced substantially higher survival than the other enhanced runs. Survival improvement should therefore not be interpreted independently of this variability.

Neither encoder completed the board during evaluation.

### Research decision

Retain both encoders as experimental baselines. Do not designate the enhanced encoder as definitively superior.

The results justify further investigation of state representation, state visitation frequency, learning stability and generalization.

### Experiment artifacts

- `scripts/experiment_e_robustness.py`
- `results/q_learning/experiments/experiment_e_episode_results.csv`
- `results/q_learning/experiments/experiment_e_run_summary.csv`
- `results/q_learning/experiments/experiment_e_paired_comparison.csv`

## DQN: Initial Experiments

The first DQN experiments used 500 training episodes and a common evaluation protocol. These runs were diagnostic pilots, not final comparisons.

### Initial pilot results

| Variant | Mean evaluation score | Mean survival steps | Board completion |
|---|---:|---:|---:|
| Standard DQN | 0.7 | 7,008.9 | 0% |
| DQN with potential shaping | 0.6 | 7,012.2 | 0% |
| Double DQN | 0.0 | 9,001.7 | 0% |
| Shaped Double DQN | 0.6 | 8,008.8 | 0% |
| Direction-aware shaped Double DQN | 1.0 | 8,007.9 | 0% |

The initial diagnostics showed that some learned policies collapsed into repetitive movement patterns. Reward shaping and direction-aware observations changed behaviour but did not produce reliable food collection.

These results motivated a matched multi-seed comparison between shaped Double DQN and its direction-aware variant.

## DQN: Matched Multi-Seed Experiment

The experiment compared shaped Double DQN with direction-aware shaped Double DQN.

### Experimental configuration

| Parameter | Configuration |
|---|---:|
| Training episodes per run | 500 |
| Independent training seeds | 2026–2030 |
| Evaluation seeds per trained agent | 100–109 |
| Board size | 10 × 10 |
| Evaluation step limit | 10,000 |
| Comparison | Matched training and evaluation seeds |

Both variants used the same training and evaluation protocol. The direction-aware variant used a seven-channel observation representation, adding four head-direction channels to the original three channels.

### Per-run evaluation means

| Model | Training seed | Mean score | Mean survival | Mean return | Collision rate |
|---|---:|---:|---:|---:|---:|
| Baseline | 2026 | 0.600 | 8,008.8 | -76.086 | 20% |
| Baseline | 2027 | 0.500 | 8,008.2 | -77.080 | 20% |
| Baseline | 2028 | 0.500 | 8,003.4 | -77.032 | 20% |
| Baseline | 2029 | 0.400 | 10,000.0 | -96.000 | 0% |
| Baseline | 2030 | 0.500 | 9,002.7 | -86.026 | 10% |
| Direction-aware | 2026 | 1.000 | 8,007.9 | -72.077 | 20% |
| Direction-aware | 2027 | 0.200 | 10,000.0 | -98.000 | 0% |
| Direction-aware | 2028 | 0.300 | 10,000.0 | -97.000 | 0% |
| Direction-aware | 2029 | 0.800 | 8,011.6 | -74.114 | 20% |
| Direction-aware | 2030 | 0.700 | 8,006.5 | -75.063 | 20% |

### Model-level means across five training seeds

| Metric | Shaped Double DQN | Direction-aware |
|---|---:|---:|
| Mean evaluation score | 0.500 | 0.600 |
| Mean survival steps | 8,604.6 | 8,805.2 |
| Mean episode return | -82.445 | -83.251 |
| Collision rate | 14% | 12% |

### Paired differences: direction-aware minus baseline

| Metric | Mean paired difference | 95% confidence interval |
|---|---:|---:|
| Score | +0.1000 | [-0.3118, +0.5118] |
| Survival steps | +200.5800 | [-2,011.7666, +2,412.9266] |
| Episode return | -0.8060 | [-24.4333, +22.8213] |
| Final length | +0.1000 | [-0.3118, +0.5118] |
| Collision rate | -0.0200 | [-0.2421, +0.2021] |

Training-seed score comparison:

- Direction-aware improved: 3 seeds.
- Tied: 0 seeds.
- Direction-aware regressed: 2 seeds.

### Interpretation

The direction-aware variant achieved a mean score of 0.60 compared with 0.50 for shaped Double DQN. However, the mean paired difference was only +0.10, and the 95% confidence interval included zero.

The direction-aware model also had slightly higher mean survival and a lower observed collision rate, but its mean episode return was marginally worse. All corresponding confidence intervals included zero.

Neither variant completed the board.

**Research conclusion:** The experiment does not establish a statistically significant improvement from direction-aware observations. Retain both variants as experimental implementations. The learned agents remain substantially less capable than the Hamiltonian planning baseline.

### Statistical methodology

Each independently trained model is treated as an experimental unit. Evaluation episodes are averaged within each training run before paired differences and confidence intervals are calculated across the five training seeds.

The confidence intervals use a paired t-interval with four degrees of freedom. Evaluation episodes are not treated as independent training runs.

### Experiment artifacts

- `scripts/analyze_matched_dqn.py`
- `results/matched/run_summaries.csv`
- `results/matched/paired_evaluation_differences.csv`
- `results/matched/paired_training_seed_differences.csv`

The raw experiment results are stored under the corresponding directories in `results/`.

## Research Log: Current Conclusions

1. The shared environment and Hamiltonian baseline provide a consistent benchmark.
2. The enhanced tabular encoder has a promising but statistically inconclusive mean score improvement.
3. The enhanced tabular encoder produces a much larger visited state space, which may introduce additional learning sparsity.
4. DQN-family agents currently struggle to learn reliable food-collection behaviour.
5. Potential-based reward shaping and direction-aware observations have changed observed behaviour, but neither has established a reliable performance improvement.
6. Neither learned approach has approached the Hamiltonian agent's board-completion performance.
7. The next priority is diagnosing and improving learned-agent performance before expanding the algorithm portfolio.

All research claims must remain proportional to the experiments performed. Pilot results and small-sample comparisons must not be presented as definitive evidence.
