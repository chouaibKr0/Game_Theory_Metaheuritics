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
| `--family` | Problem family (`continuous`, `tsp`, `all`) | `all` |
| `--dims` | Continuous dimensions (e.g., `10 30`) | `10 30` |
| `--functions` | Continuous benchmark functions | `Sphere Rosenbrock Rastrigin Ackley Griewank` |
| `--tsp_instances` | TSPLIB instances (`eil51`, `berlin52`, `st70`) | `eil51 berlin52 st70` |
| `--algos` | Algorithms to test | All configured in `experiments/configs.py` |
| `--runs` | Independent runs per configuration | `30` (academic standard) |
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
- `HybridDE_alpha_0_2`: Static rank-quality congestion DE ($\alpha = 0.2$).
- `HybridDE_alpha_0_6`: Static rank-quality congestion DE ($\alpha = 0.6$).
- `HybridDE_alpha_1_0`: Static rank-quality congestion DE ($\alpha = 1.0$).
- `HybridDynamicDE_alpha_0_2`: Dynamic realized-success EMA congestion DE ($\alpha = 0.2, \beta = 0.2$).
- `HybridDynamicDE_alpha_0_6`: Dynamic realized-success EMA congestion DE ($\alpha = 0.6, \beta = 0.2$).
- `HybridDynamicDE_alpha_1_0`: Dynamic realized-success EMA congestion DE ($\alpha = 1.0, \beta = 0.2$).
- `HybridControl_Random_K5`: No-game ablation control ($K=5$ distance-filtered leaders, uniform random follower assignment).
- `HybridControl_K1`: Single-leader ablation control ($K=1, F_{\text{lead}}=0.7, F=0.7$, reducing to `DE/current-to-best/1`).

### Execution Examples:

#### A. Full Academic Matrix (30 independent runs, Continuous + TSP):
```bash
.venv/bin/python3 experiments/run_benchmarks.py \
  --family all \
  --dims 10 30 \
  --functions Sphere Rosenbrock Rastrigin Ackley Griewank \
  --tsp_instances eil51 berlin52 st70 \
  --runs 30 \
  --eval_factor 1000 \
  --disable-aim \
  --experiment full_academic_study
```
*Outputs raw data to:* `results/benchmark_results_<timestamp>.json` and `results/trajectories_<timestamp>.json`

#### B. Parameter Sensitivity Study (30 independent runs):
```bash
.venv/bin/python3 experiments/run_sensitivity.py --runs 30 --eval_factor 1000
```
*Outputs raw data to:* `results/sensitivity_results_<timestamp>.json`

#### C. Quick Verification / Smoke Test:
```bash
.venv/bin/python3 experiments/run_benchmarks.py \
  --family all \
  --dims 10 \
  --functions Sphere Rastrigin \
  --tsp_instances eil51 \
  --algos DE_rand_1_bin HybridDE_alpha_0_6 \
  --runs 2 \
  --eval_factor 200 \
  --disable-aim \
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
  --trajectories results/trajectories_<timestamp>.json \
  --sensitivity results/sensitivity_results_<timestamp>.json \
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
