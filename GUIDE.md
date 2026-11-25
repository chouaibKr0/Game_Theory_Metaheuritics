# Game Theory in Metaheuristics - Comprehensive Guide

This guide provides complete end-to-end documentation for the environment setup, multi-core benchmark execution, AimStack interactive tracking, statistical evaluation (Wilcoxon tests), and isolated automated report/plot generation.

---

## 1. Environment Setup

AimStack relies on C-extensions (`aimrocks`) which require **Python 3.10 or 3.11**. The project uses a dedicated virtual environment in `.venv`.

### Fast setup with `uv` (recommended)
```bash
# 1. Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Create Python 3.11 virtual environment
~/.local/bin/uv venv .venv --python 3.11
source .venv/bin/activate

# 3. Install all dependencies (numpy, scipy, matplotlib, pandas, aim)
~/.local/bin/uv pip install -r requirements.txt

# 4. Initialize the Aim repository
aim init
```

### Alternatively, using existing `.venv`
```bash
source .venv/bin/activate
# or directly invoke: .venv/bin/python3 <script>
```

---

## 2. Running Benchmark Experiments

The experiment runner (`experiments/run_benchmarks.py`) executes independent runs across algorithms and benchmark functions with **parallel multi-core execution** (`n_jobs = -2` by default, utilizing all available CPU cores minus one).

### CLI Arguments:
| Flag | Description | Default |
| :--- | :--- | :--- |
| `--dims` | Problem dimensions (e.g., `10 30 50`) | `10 30` |
| `--functions` | Benchmark functions to evaluate | `Sphere Rosenbrock Rastrigin Ackley Griewank` |
| `--algos` | Algorithms to test | All configured in `experiments/configs.py` |
| `--runs` | Independent runs per conf3. Evaluation / Baseline
Team Baselines & Benchmarking
Task 1 — 2.5D Waypoint & Obstacle-Avoidance Controller
Goal: Build a reliable low-level controller that flies to a target (x, y)
 while avoiding obstacles using LiDAR.
Checklist:
Implement PD/proportional tracking toward target (x, y)
 respecting vmax,amax(Dt),ωmax
vmax​,amax​(Dt​),ωmax​.
Implement 2.5D LiDAR avoidance: climb (+vz
+vz​ up to zmax
zmax​) when front rays detect an obstacle within safety distance (since deliveries are altitude-independent).
Add lateral sidestep fallback if an obstacle reaches zmax
zmax​ or near map boundaries.
Freeze controller parameters once validated so all planners use the exact same flight controller.
Done When:
Reaches a single target without collision or boundary breach on ≥80%
≥80% of 50 easy seeds.
Short behavior summary written for the Participant Guide.
Task 2 — Mission-Level Heuristic Baselines
Goal: Build 4 high-level task-selection agents on top of C1's WaypointController
.
Checklist:
Random Valid Agent: Chooses a random unserved task (sanity check).
Nearest First Agent: Chooses the closest unserved task in (x, y)
.
Highest Urgency Agent: Prioritizes mandatory tasks first, breaking ties by priority pi
pi​ (and tension τi
τi​ if active).
Priority-to-Cost Greedy Agent: Ranks unserved tasks by task valueestimated travel cost
estimated travel costtask value​ and re-evaluates after each delivery.
Done When:
All 4 agents run cleanly over 20 seeds via run_episode
.
Ordering sanity check passes: Greedy >= Nearest > Random
 on coverage Cp
Cp​ and feasibility rate.
Task 3 — Batch Runner, Seed Splits & RL/OR Starter
Goal: Provide fast local benchmarking, official dataset splits, and starter wrappers.
Checklist:
Run baseline on DRL algorithms (SAC, TD3 and PPO)
Create configs/splits.yaml
 defining deterministic Public Train and Public Validation seeds across Easy, Medium, and Hard difficulties.
Build benchmark_runner.py
 CLI to run any agent on a seed split, save raw EpisodeRecord
 JSONs, and export a summary CSV.
Build a lightweight Gymnasium wrapper (DroneRescueGymEnv
) for RL participants.
(Stretch) Add a brute-force/branch-and-bound sequence solver on 6-task maps as an OR reference.
Done When:
Single CLI command (python benchmark_runner.py --agent greedy --split val
) runs 20 seeds, saves records, and outputs a summary table.
iguration | `30` (academic standard) |
| `--eval_factor` | Budget multiplier ($\text{evals} = \text{factor} \times D$) | `1000` |
| `--pop_size` | Population size ($NP$) | `50` |
| `--n_jobs` | Parallel processes (`-1`: all cores, `-2`: all minus 1) | `-2` |
| `--experiment` | Aim experiment grouping name | `full_benchmarks_study` |
| `--disable-aim`| Disable Aim tracking | `False` |
| `--outdir` | Output directory for raw JSON run records | `results` |

### Available Algorithms:
- `DE_rand_1_bin`: Classical exploratory Differential Evolution baseline.
- `DE_best_1_bin`: Greedy best-vector Differential Evolution baseline.
- `DE_current_to_best`: Directional Differential Evolution baseline.
- `HybridDE_alpha_0_2`: Congestion-guided DE with weak crowding penalty ($\alpha = 0.2$).
- `HybridDE_alpha_0_6`: Congestion-guided DE with balanced crowding penalty ($\alpha = 0.6$).
- `HybridDE_alpha_1_0`: Congestion-guided DE with strong crowding penalty ($\alpha = 1.0$).

### Execution Examples:

#### A. Full Academic Matrix (30 independent runs, 5 benchmarks, 10D & 30D):
```bash
.venv/bin/python3 experiments/run_benchmarks.py \
  --dims 10 30 \
  --functions Sphere Rosenbrock Rastrigin Ackley Griewank \
  --algos DE_rand_1_bin DE_best_1_bin DE_current_to_best HybridDE_alpha_0_2 HybridDE_alpha_0_6 HybridDE_alpha_1_0 \
  --runs 30 \
  --eval_factor 1000 \
  --experiment full_academic_study
```
*Outputs raw data to:* `results/benchmark_results_<timestamp>.json`

#### B. Quick Verification / Smoke Test:
```bash
.venv/bin/python3 experiments/run_benchmarks.py \
  --dims 10 \
  --functions Sphere Rastrigin \
  --algos DE_rand_1_bin HybridDE_alpha_0_6 \
  --runs 2 \
  --eval_factor 200 \
  --experiment quick_test
```

---

## 3. Interactive Web Dashboard (AimStack UI)

To inspect real-time convergence curves, diversity preservation, and game dynamics in your browser:

```bash
.venv/bin/aim up --port 43800
```
Open `http://localhost:43800`.

### Key Metrics to Explore:
- **Optimization**: `best_fitness`, `mean_fitness`, `diversity`.
- **Game Dynamics**:
  - `follower_distribution_entropy`: Measures how evenly followers spread across leaders (higher = balanced niche exploitation).
  - `strategy_switches`: Migration count between leader niches per generation.
  - `br_passes_to_nash`: Asynchronous best-response passes needed to reach Pure Strategy Nash Equilibrium.
  - `max_leader_load` / `min_leader_load`: Follower concentration levels.

---

## 4. Automated & Isolated Report Generation

To generate publication-ready tables and figures without collisions across different experiments, use the report generator:

```bash
.venv/bin/python3 analysis/generate_reports.py \
  --results results/benchmark_results_<timestamp>.json \
  --experiment <experiment_name>
```

### Example:
```bash
.venv/bin/python3 analysis/generate_reports.py \
  --results results/benchmark_results_1795541525.json \
  --experiment full_academic_study
```

### Isolated Directory Organization:
The script automatically creates an isolated report directory under `reports/<experiment>_<results_stem>/`:

```
reports/full_academic_study_benchmark_results_1795541525/
├── tables/
│   ├── summary_statistics.md    # Full table: Best, Mean ± Std, Median, Success Rate, Runtime
│   ├── summary_statistics.tex   # Formatted LaTeX tabular environment ready for paper
│   ├── wilcoxon_tests.md        # Pairwise Wilcoxon tests vs baselines (+, =, - verdicts with p-values)
│   └── wilcoxon_tests.tex       # LaTeX Wilcoxon table
├── boxplots/
│   ├── boxplot_10D_Ackley.png
│   ├── boxplot_10D_Rastrigin.png
│   ├── boxplot_30D_Sphere.png
│   └── ...                      # Distribution of final solutions across 30 runs
├── convergence/
│   ├── convergence_10D_Sphere.png
│   ├── convergence_30D_Ackley.png
│   └── ...                      # Log-fitness vs generations with shaded ±std error bands
├── diversity/
│   ├── diversity_10D_Rastrigin.png
│   └── ...                      # Mean distance to centroid over generations
└── game_dynamics/
    ├── entropy_10D_Ackley.png
    └── ...                      # Follower Shannon entropy evolution across leader niches
```

Whenever you run a new experiment (e.g., `--experiment sensitivity_alpha`), generating reports will create `reports/sensitivity_alpha_.../`, guaranteeing that figures and tables from separate studies **never overwrite each other**.

---

## 5. Statistical Analysis (Python API)

You can also run ad-hoc statistical tests or table generation directly from Python:

```python
import json
from analysis.statistical_tests import (
    compute_summary_statistics,
    compute_wilcoxon_tests,
    export_markdown_summary_table,
    export_latex_table,
)

# 1. Load results
with open("results/benchmark_results_1795541525.json") as f:
    data = json.load(f)

# 2. Compute summary metrics
summary = compute_summary_statistics(data)
print(export_markdown_summary_table(summary))

# 3. Compute Wilcoxon signed-rank tests
wilcoxon = compute_wilcoxon_tests(
    summary,
    baseline_algo="DE_rand_1_bin",
    target_algos=["HybridDE_alpha_0_2", "HybridDE_alpha_0_6", "HybridDE_alpha_1_0"],
    alpha=0.05
)

for w in wilcoxon:
    print(f"{w['dimension']}D {w['benchmark']}: {w['target']} vs {w['baseline']} -> Verdict: {w['verdict']} (p={w['p_value']:.4e})")
```

---

## 6. Direct Python API (Algorithm Usage)

To use the optimizers directly in custom scripts:

```python
import numpy as np
from optimizers.hybrid_leader_crowding_de import HybridLeaderCrowdingDE
from tracking.aim_logger import AimTrackerCallback

def objective(x):
    return float(np.sum(x**2))

bounds = (np.full(10, -5.12), np.full(10, 5.12))
cb = AimTrackerCallback(experiment_name="custom_runs")

opt = HybridLeaderCrowdingDE(
    objective_func=objective,
    bounds=bounds,
    pop_size=50,
    num_leaders=5,
    alpha=0.6,
    max_evals=10000,
    seed=42,
    callbacks=[cb],
)

result = opt.optimize()
print("Best fitness:", result.best_fitness)
print("Evaluations:", result.evaluations)
```
