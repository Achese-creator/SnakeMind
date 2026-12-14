
# SnakeMind

**Comparative Reinforcement Learning Research Environment for Autonomous Snake Agents**

SnakeMind investigates how autonomous agents learn to collect food and survive in a constrained Snake environment, and how safety mechanisms may affect their performance.

The project uses one shared Gymnasium-compatible environment, a common agent interface and a shared evaluation framework. This allows different algorithms to be compared under consistent game rules.

## Research question

Can an agent learn to maximize food collection and survival in a constrained environment, and how does combining learned policies with safety mechanisms affect its performance?

## Current features

- Shared Gymnasium-compatible Snake environment.
- Three-channel binary spatial observations and relative movement actions.
- Deterministic environment and experiment seeding.
- Collision, food collection, board completion and time-limit handling.
- RGB-array rendering.
- Common agent interface.
- Random and Hamiltonian-cycle planning baselines.
- Tabular Q-learning with configurable state representations.
- DQN and Double DQN with experience replay and target networks.
- Direction-aware observations for Double DQN experiments.
- Potential-based reward shaping.
- Shared training and multi-seed evaluation workflows.
- CSV training and evaluation artifacts.
- Matched multi-seed experiment analysis with paired differences and confidence intervals.

## Architecture

```text
SnakeMind/
├── snakemind/
│   ├── env.py
│   ├── evaluation.py
│   └── agents/
│       ├── base.py
│       ├── random_agent.py
│       ├── hamiltonian_agent.py
│       ├── q_learning/
│       └── dqn/
├── scripts/
│   ├── evaluate_baselines.py
│   ├── train_dqn.py
│   ├── train_dqn_shaped.py
│   ├── train_double_dqn.py
│   ├── train_double_dqn_shaped.py
│   ├── train_direction_aware_double_dqn_shaped.py
│   └── analyze_matched_dqn.py
├── tests/
├── docs/
│   ├── PROJECT_PLAN.md
│   └── DECISIONS.md
└── results/
    ├── baselines/
    ├── q_learning/
    ├── dqn/
    ├── dqn_shaped/
    ├── double_dqn/
    ├── double_dqn_shaped/
    ├── direction_aware_double_dqn_shaped/
    └── matched/
```

## Setup

Python 3.14.2 is the active development interpreter.

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run tests

```bash
python -m pytest -q
```

The latest verified full test suite contains **93 passing tests**.

## Run baseline evaluation

```bash
python -m scripts.evaluate_baselines
```

Baseline evaluation results are written to `results/baselines/`.

## Run DQN experiments

```bash
python -m scripts.train_dqn
python -m scripts.train_double_dqn_shaped
python -m scripts.train_direction_aware_double_dqn_shaped
```

Training and evaluation artifacts are stored in their corresponding `results/` directories. Checkpoints are excluded from Git.

## Initial baseline results

The initial pilot used a 10 × 10 board, evaluation seeds 100–109 and a maximum of 10,000 steps per episode.

| Metric | RandomAgent | HamiltonianAgent |
|---|---:|---:|
| Mean score | 0 | 97 |
| Mean survival steps | 16.5 | 2,419.6 |
| Mean final length | 3 | 100 |
| Board completion rate | 0% | 100% |

The Hamiltonian agent completed the board in all ten pilot episodes. The random agent did not collect food in these runs. These are preliminary baseline results, not final statistical evidence.

## Current learned-agent findings

Tabular Q-learning and DQN-family agents are implemented and evaluated. The tabular experiments show that state representation affects observed performance, but the five-run comparison did not establish a statistically significant advantage for the enhanced encoder.

The matched DQN experiment compared shaped Double DQN with a direction-aware variant across five training seeds and ten evaluation seeds per trained agent. The direction-aware variant achieved a mean score of 0.60 versus 0.50, but the paired 95% confidence interval included zero. Neither variant completed the board.

These results are preliminary. The learned agents remain substantially less capable than the Hamiltonian planning baseline.

## Roadmap

1. Shared environment foundation — implemented.
2. Baseline agents and evaluation — implemented.
3. Tabular Q-learning — implemented; Q-table persistence requires verification.
4. DQN and Double DQN — implemented; training resumption remains outstanding.
5. PPO.
6. NEAT neuroevolution.
7. Hybrid reinforcement learning with safety constraints.
8. Self-play and multi-agent experiments.
9. Further rigorous statistical evaluation.
10. Interactive dashboard and public demonstration.

See [docs/PROJECT_PLAN.md](docs/PROJECT_PLAN.md) for the detailed roadmap and experiment records, and [docs/DECISIONS.md](docs/DECISIONS.md) for architecture and research decisions.

## Current status

The shared environment, planning baselines, tabular Q-learning, DQN and Double DQN experimental implementations are in place. The latest verified test suite contains 93 passing tests.

The next priority is to investigate why the current DQN-family agents perform poorly before expanding to PPO or NEAT. Checkpoint resumption, stronger evaluation and the interactive viewer also remain outstanding.

## License

License to be determined.
