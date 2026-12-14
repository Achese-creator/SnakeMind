# SnakeMind Architecture Decisions

## ADR-001: One shared environment

All agents will interact with one Snake environment. Algorithms must not
implement their own independent game mechanics.

Reason: fair comparisons and consistent evaluation.

## ADR-002: Gymnasium interface

The environment follows Gymnasium's reset and step API.

Reason: interoperability with RL libraries and standard evaluation tools.

## ADR-003: Relative actions

The action space contains three actions:
- 0: straight
- 1: right
- 2: left

Reason: the agent controls movement relative to its current heading.

## ADR-004: Three-channel spatial observation

The observation contains binary channels for:
- Snake head
- Snake body
- Food

Reason: a consistent spatial representation for future neural agents.

## ADR-005: Separate termination and truncation

Collisions and filling the board terminate an episode.
The configured step limit truncates an episode.

Reason: distinguish environmental terminal states from external time limits.

## ADR-006: Python 3.14.2 baseline

The initial environment dependencies were installed and verified under
Python 3.14.2 in GitHub Codespaces.

Reason: avoid an unnecessary interpreter downgrade when the initial
dependency stack works.

## ADR-007: RGB-array rendering

The environment exposes RGB-array rendering through NumPy.

Reason: support visualization while keeping training independent of
a graphical desktop.

A separate interactive viewer remains planned.

## ADR-008: Common agent interface

All agents implement a shared interface with:
- `reset(seed=None)` for episode initialization.
- `act(observation, info)` for action selection.

Reason: allow different algorithms to operate through the same environment and evaluation pipeline.

Learned agents must preserve learned parameters when resetting episode-specific state.

## ADR-009: Hamiltonian-cycle baseline constraints

The Hamiltonian agent uses a deterministic cycle covering every cell on supported even square boards of size 6 or greater.

It is a planning baseline, not a learned reinforcement learning algorithm. Its current implementation assumes the standard initial Snake environment state.

Reason: establish a deterministic survival and board-coverage reference point.

## ADR-010: Shared evaluation protocol

The initial baseline evaluation uses:
- Board size: 10 × 10.
- Maximum episode steps: 10,000.
- Evaluation seeds: 100–109.
- Identical environment rules and episode limits for both agents.

Per-episode metrics include score, survival steps, episode return, final length, termination status and termination reason.

Results are saved as CSV files.

Reason: make baseline experiments reproducible and enable future comparisons.

The initial ten-seed experiment is a pilot. Final research comparisons will require expanded evaluation, statistical uncertainty estimates and appropriate statistical tests.

## ADR-011: Provisional Q-Learning Exploration Schedule

**Status:** Accepted provisionally

**Decision:** Use `epsilon_decay=0.999` as the current working exploration
schedule for tabular Q-Learning experiments.

**Evidence:** Three 5,000-episode experiments compared decay values of
0.995, 0.999 and 0.9995. Their 10-episode evaluation mean scores were
14.8, 16.0 and 15.8 respectively.

**Rationale:** The 0.999 schedule produced the strongest observed evaluation
result and a gradual training improvement. The 0.9995 schedule retained
more exploration but did not demonstrate a corresponding evaluation gain.

**Limitations:** Only 10 evaluation seeds were used. Differences have not
been established as statistically significant. This decision is a working
experimental configuration, not a claim of optimality.

**Revisit when:** Evaluation is expanded to more seeds, confidence intervals
are calculated, or the state representation and training methodology change.

## ADR-012: Enhanced 13-Feature Tabular Q-Learning State Representation

**Status:** Accepted provisionally

**Decision:** Retain the enhanced 13-feature state encoder as the current
best-performing tabular Q-Learning representation. Preserve the original
10-feature encoder for controlled comparisons.

**Context:** The original encoder represents immediate danger, relative
food direction and food distance using 10 binary features. Experiment D
investigated whether adding relative obstacle-distance information could
improve navigation.

**Implementation:** The enhanced encoder retains the original 10 features
and adds three obstacle-distance features:
- Straight ahead.
- Right.
- Left.

Each additional feature represents the number of free cells before an
obstacle, capped at four.

**Evidence:** Experiment D used 5,000 training episodes, training seed
2026, epsilon decay 0.999 and evaluation seeds 100–109.

Compared with Experiment B, D achieved:
- Mean score: 18.7 versus 16.0.
- Mean survival: 204.3 versus 145.8 steps.
- Mean episode return: 174.967 versus 148.552.
- Mean final length: 21.7 versus 19.0.
- Visited states: 3,317 versus 188.

In paired evaluation, D scored higher on 7 seeds, tied on 1 and scored
lower on 2. The mean paired score difference was +2.70.

**Rationale:** The enhanced representation produced better aggregate
pilot evaluation results and gives the agent additional local obstacle
information.

**Limitations:**
- Only ten evaluation seeds were used.
- Statistical significance has not been established.
- The larger Q-table may increase state sparsity.
- The representation does not fully describe the snake's body geometry.
- Neither learned configuration achieved board completion.
- The experiment does not prove that state aliasing has been eliminated.

**Revisit when:** Evaluation is expanded, confidence intervals and paired
statistical tests are calculated, or alternative state representations
are investigated.


## ADR-013: Retain Both Tabular State Representations After Experiment E

**Status:** Accepted

**Decision:** Retain both the original 10-feature and enhanced 13-feature
Q-learning encoders. Neither is designated as the definitive superior
representation.

**Context:** Experiment D showed promising results for the enhanced
encoder on ten evaluation seeds. Experiment E tested whether this
advantage persisted across five independent matched training runs.

**Evidence:**
- Original mean score: 17.26.
- Enhanced mean score: 18.46.
- Mean paired score difference: +1.20.
- 95% confidence interval: -0.46 to +2.86.
- Enhanced encoder wins: 4 of 5 training runs.
- Enhanced encoder losses: 1 of 5 training runs.
- Neither encoder achieved board completion.

**Rationale:** The enhanced encoder has a positive observed mean
difference, but the confidence interval includes zero. Its larger
state space also creates a potential sparsity trade-off. The available
evidence does not justify discarding the original representation or
declaring the enhanced representation superior.

**Consequences:** Both encoders remain available for future experiments.
Future comparisons should preserve matched seeds, report variability
across independent training runs, and investigate state-space sparsity.

**Revisit when:** Additional independent training runs, alternative
state representations, or stronger generalisation evidence become
available.


---

## ADR-014: Retain Both Shaped Double DQN Variants as Experimental Baselines

**Status:** Accepted

**Date:** December 2026

### Context

The initial DQN experiments showed that standard DQN and Double DQN struggled to learn reliable food-collection behaviour.

Potential-based reward shaping changed agent behaviour but did not establish reliable performance. A direction-aware observation encoder was subsequently introduced to provide explicit information about the snake head's orientation.

The direction-aware encoder expands the original three-channel observation into seven channels by adding four head-direction channels.

A matched multi-seed experiment was conducted to investigate whether this representation improved shaped Double DQN performance.

### Experiment configuration

- Board size: 10 × 10.
- Training episodes: 500 per run.
- Independent training seeds: 2026–2030.
- Evaluation seeds: 100–109.
- Evaluation step limit: 10,000.
- Compared variants:
  - Shaped Double DQN.
  - Direction-aware shaped Double DQN.

Both variants used matched training seeds and evaluation conditions.

### Results

| Metric | Shaped Double DQN | Direction-aware |
|---|---:|---:|
| Mean evaluation score | 0.50 | 0.60 |
| Mean survival steps | 8,604.6 | 8,805.2 |
| Mean episode return | -82.445 | -83.251 |
| Collision rate | 14% | 12% |
| Board completion rate | 0% | 0% |

The mean paired score difference was +0.10 in favour of the direction-aware variant.

The 95% confidence interval was [-0.3118, +0.5118], which includes zero.

Across the five matched training seeds:
- Direction-aware improved on 3 seeds.
- Direction-aware regressed on 2 seeds.
- No seeds produced a tie.

### Decision

Retain both shaped Double DQN variants as experimental baselines.

The direction-aware encoder will remain available for future comparisons, but it will not be designated as a proven improvement.

Neither variant is considered a successful learned policy at this stage. Both remain substantially below the Hamiltonian planning baseline, and neither completed the board during evaluation.

### Rationale

The direction-aware variant showed a small positive difference in mean evaluation score and a slightly lower observed collision rate.

However, the confidence intervals include zero, and the comparison involved only five independent training seeds. The evidence is insufficient to establish a reliable performance improvement.

Retaining both variants preserves the ability to investigate observation representation without overstating the experimental findings.

### Consequences

- Both implementations remain in the codebase.
- Both experiment result sets remain available for reproducibility.
- Future comparisons must use matched training and evaluation conditions.
- Additional training seeds are required before stronger statistical claims.
- Further DQN work should prioritize diagnosing repetitive policies, poor food collection and weak learned behaviour.
- PPO and NEAT should not be introduced merely to compensate for unresolved DQN limitations.

### Experiment artifacts

- `scripts/train_double_dqn_shaped.py`
- `scripts/train_direction_aware_double_dqn_shaped.py`
- `scripts/analyze_matched_dqn.py`
- `results/matched/run_summaries.csv`
- `results/matched/paired_evaluation_differences.csv`
- `results/matched/paired_training_seed_differences.csv`
