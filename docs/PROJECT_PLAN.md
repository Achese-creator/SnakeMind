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
- [x] Define a common agent interface.
- [x] Implement random agent.
- [x] Implement Hamiltonian-cycle agent.
- [x] Verify both agents against the same environment.
- [x] Establish baseline evaluation metrics.
- [x] Implement a shared multi-seed evaluation runner.
- [x] Export per-episode evaluation results to CSV.
- [x] Verify reproducibility of evaluation runs.

### Milestone 3 — Tabular reinforcement learning
- [ ] Design a compact state representation.
- [ ] Implement Q-Learning.
- [ ] Add configurable hyperparameters.
- [ ] Save and load Q-tables.
- [ ] Evaluate against baseline agents.

### Milestone 4 — Deep reinforcement learning
- [ ] Implement DQN.
- [ ] Add experience replay.
- [ ] Add target network.
- [ ] Add training checkpoints and resumption.
- [ ] Implement Double DQN.
- [ ] Compare learning stability and performance.

### Milestone 5 — Policy optimization
- [ ] Implement PPO.
- [ ] Define appropriate observation preprocessing.
- [ ] Compare PPO with DQN and baselines.

### Milestone 6 — Neuroevolution
- [ ] Implement NEAT.
- [ ] Define neural network inputs and outputs.
- [ ] Evaluate population-based learning.
- [ ] Compare NEAT with RL approaches.

### Milestone 7 — Hybrid safety mechanisms
- [ ] Define safety constraints.
- [ ] Implement a safety/action-filtering mechanism.
- [ ] Compare unconstrained and safety-constrained policies.
- [ ] Measure the impact on survival and food collection.

### Milestone 8 — Self-play and multi-agent research
- [ ] Define multi-agent environment requirements.
- [ ] Implement self-play experiments where appropriate.
- [ ] Evaluate multi-agent behavior and limitations.

### Milestone 9 — Rigorous evaluation
- [ ] Expand evaluation across a larger number of random seeds.
- [ ] Use consistent board sizes and game rules.
- [ ] Separate training and held-out evaluation.
- [ ] Record episode return, score, survival, length and efficiency.
- [ ] Report means, variability and confidence intervals.
- [ ] Perform appropriate statistical comparisons.
- [ ] Compare agents under identical conditions.
- [ ] Preserve experiment configurations and results.

### Milestone 10 — Dashboard and public demonstration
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
- Use confidence intervals and appropriate statistical comparisons for final research claims.

## 6. Technology direction

Core:
- Python
- Gymnasium
- NumPy
- pytest

Later milestones:
- PyTorch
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
- [x] Initial dependencies installed: Gymnasium, NumPy and pytest.
- [x] Dependency versions verified.
- [x] Environment implementation verified.
- [x] Milestone 1 tests passed.
- [x] Milestone 2 baseline agents implemented and tested.
- [x] Baseline evaluation runner implemented and tested.
- [x] Initial baseline results generated and saved.

**Current verified test suite:** 56 tests passed.

**Current pilot evaluation:** 10 seeds (100–109), 10×10 board, maximum 10,000 steps per episode.

| Metric | RandomAgent | HamiltonianAgent |
|---|---:|---:|
| Mean score | 0 | 97 |
| Mean survival steps | 16.5 | 2,419.6 |
| Mean final length | 3 | 100 |
| Board completion rate | 0% | 100% |

These are initial pilot results, not final statistical conclusions.

## 10. Implementation notes — November 2026

- Python 3.14.2 is the active project interpreter.
- Gymnasium 1.4.0, NumPy 2.5.5 and pytest 9.2.0 verified.
- Initial Snake environment implemented.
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
- Initial 30-test suite passed.
- Tabular Q-Learning agent implemented and tested.
- Q-Learning training and comparison runners implemented.
- Three exploration schedule experiments completed.
- Enhanced 13-feature state encoder implemented and tested.
- Configurable state encoder integrated into training and evaluation.
- Experiment D completed and results saved.
- Interactive graphical viewer remains outstanding.
- Larger-scale statistical evaluation remains outstanding.
- Tabular Q-Learning is implemented; DQN, PPO, NEAT and hybrid agents remain outstanding.

Update this section as work is completed. A task is only complete when its implementation and relevant verification are done.

## Tabular Q-Learning: Exploration Schedule Experiments

Three controlled experiments compared epsilon decay schedules over 5,000
training episodes. All other training and evaluation settings were held
constant.

| Experiment | Epsilon decay | Final epsilon | Evaluation mean score |
|---|---:|---:|---:|
| A | 0.995 | 0.05 | 14.8 |
| B | 0.999 | 0.05 | 16.0 |
| C | 0.9995 | 0.0821 | 15.8 |

Evaluation used 10 seeds. These are pilot results, not statistically
conclusive comparisons.

Experiment B is the current working configuration. It achieved the highest
observed evaluation mean score and showed gradual learning before reaching
a plateau. Experiment C retained more exploration throughout training and
had not reached the same training performance by episode 5,000.

The current 10-feature state representation may cause state aliasing:
different physical snake configurations can map to the same encoded state.
This is a known limitation of the current abstraction and a candidate
explanation for the learning plateau, not yet a proven cause.

Next investigation: evaluate the enhanced state representation against the
original encoder under the same training and evaluation conditions.


## Tabular Q-Learning: Experiment D — Enhanced State Representation

Experiment D evaluated a richer 13-feature state representation against the
original 10-feature representation used in Experiment B.

The enhanced encoder retains the original 10 features and adds three
relative obstacle-distance features:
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

The environment, reward function, training duration, exploration schedule
and evaluation protocol were held constant relative to Experiment B.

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

Training performance improved substantially before showing a plateau in
the final 1,500 episodes. These are exploratory training scores; evaluation
uses a greedy policy with exploration disabled.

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

The enhanced encoder visited approximately 17.6 times as many distinct
states as Experiment B. This indicates a substantially larger effective
tabular state space, with a corresponding potential increase in learning
sparsity.

### Interpretation and limitations

Experiment D is the strongest observed tabular Q-Learning configuration
so far under this pilot protocol. Its aggregate evaluation score, survival
time, return and final length exceeded Experiment B.

The ten-seed comparison is not sufficient to establish statistical
significance or generalization. The results do not prove that the added
features eliminate state aliasing. Neither learned policy completed the
board.

The increased number of visited states may improve state discrimination
while also distributing experience across a larger Q-table.

**Current experimental position:** retain both the original 10-feature
and enhanced 13-feature encoders. Experiment E found a positive but
statistically inconclusive mean paired score difference. Neither encoder
is designated as the definitive best configuration.

Experiment D CSV artifacts:
- `results/q_learning/experiments/experiment_d_training.csv`
- `results/q_learning/experiments/experiment_d_comparison.csv`

Next steps:
- Expand evaluation across more independent seeds.
- Calculate confidence intervals and perform appropriate paired tests.
- Investigate state visitation frequency and Q-table sparsity.
- Examine the training plateau and potential improvements to the
  tabular representation before moving to neural-network agents.


## Tabular Q-Learning: Experiment E — Multi-Seed Robustness

Experiment E investigated whether the improvement observed with the
enhanced 13-feature encoder in Experiment D was reproducible across
independent training runs.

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

The enhanced encoder achieved a higher mean score in four of five
matched training runs. However, the 95% confidence interval for the
mean paired score difference includes zero. The experiment therefore
does not establish a statistically significant improvement.

The enhanced encoder also visited approximately 3,327 states compared
with 189 for the original encoder. Its larger state space may increase
learning sparsity.

The enhanced encoder's survival results were highly variable. In
particular, training seed 2028 produced substantially higher survival
than the other enhanced runs. Survival improvement should therefore
not be interpreted independently of this variability.

Neither encoder completed the board during evaluation.

### Research decision

Retain both encoders as experimental baselines. Do not designate the
enhanced encoder as definitively superior.

The results justify further investigation of state representation,
state visitation frequency, learning stability and generalisation.

### Experiment artifacts

- `scripts/experiment_e_robustness.py`
- `results/q_learning/experiments/experiment_e_episode_results.csv`
- `results/q_learning/experiments/experiment_e_run_summary.csv`
- `results/q_learning/experiments/experiment_e_paired_comparison.csv`

### Next investigation

- Examine state visitation frequency and Q-table sparsity.
- Investigate why survival performance varies across training seeds.
- Expand independent training runs before making stronger statistical claims.
- Establish a reliable tabular benchmark before comparing neural-network agents.
