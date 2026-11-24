# Game Theory in Metaheuristics - User & Execution Guide

This guide explains how to set up the environment, run experiments, launch the AimStack tracking dashboard, and perform statistical evaluations and sensitivity sweeps.

---

## 1. Environment Setup

AimStack relies on C-extensions (`aimrocks`) which require **Python 3.10 or 3.11**. We recommend using `uv` or `venv`.

### Option A: Using the existing virtual environment
If `.venv` is already present:
```bash
source .venv/bin/activate
```

### Option B: Fresh setup with `uv` (recommended)
```bash
# 1. Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Create Python 3.11 virtual environment
uv venv .venv --python 3.11
source .venv/bin/activate

# 3. Install project dependencies
uv pip install -r requirements.txt

# 4. Initialize Aim repository
aim init
```

### Option C: Using standard `python3.11 -m venv`
```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
aim init
```

---

## 2. Quick Verification Run

Run a quick test to ensure optimizers, benchmark functions, and Aim tracking are working properly:

```bash
python3 experiments/run_benchmarks.py \
  --dims 10 \
  --functions Sphere Rastrigin \
  --algos DE_rand_1_bin HybridDE_alpha_0_6 \
  --runs 2 \
  --eval_factor 200 \
  --experiment quick_test
```

---

## 3. Launching the Aim Dashboard (AimStack UI)

To inspect convergence curves, population diversity, and game metrics (leader congestion, entropy, strategy switches) in real time:

```bash
aim up --port 43800
```
Open your browser at `http://localhost:43800`.

### Key Metrics to Explore in Aim UI:
- **Optimization Curves**:
  - `best_fitness`: Global best objective value vs generations.
  - `mean_fitness`: Average population quality.
  - `diversity`: Mean Euclidean distance to population centroid.
- **Game Dynamics**:
  - `follower_distribution_entropy`: Measures how evenly followers spread across leaders (higher = better niche coverage).
  - `strategy_switches`: Number of followers who migrated to another leader in the generation.
  - `br_passes_to_nash`: Speed of convergence to Pure Strategy Nash Equilibrium (PNE).
  - `max_leader_load` / `min_leader_load`: Level of congestion on the most and least crowded leaders.

---

## 4. Running Experiments on Different Configurations

The runner CLI (`experiments/run_benchmarks.py`) provides flexible arguments:

| Flag | Description | Default |
| :--- | :--- | :--- |
| `--dims` | Problem dimensions (e.g. `10 30 50`) | `10 30` |
| `--functions` | Benchmark functions to evaluate | `Sphere Rosenbrock Rastrigin Ackley Griewank` |
| `--algos` | Algorithms to test (defined in `configs.py`) | All configured algorithms |
| `--runs` | Independent runs per configuration | `30` (per project syllabus) |
| `--eval_factor` | Budget multiplier ($\text{evals} = \text{factor} \times D$) | `1000` |
| `--pop_size` | Population size ($NP$) | `50` |
| `--experiment` | Aim experiment grouping name | `continuous_metaheuristics_study` |
| `--disable-aim`| Disable Aim logging (runs faster in offline mode) | `False` |
| `--outdir` | Directory where raw JSON results are saved | `results` |

### Available Algorithms:
- `DE_rand_1_bin`: Classical Differential Evolution (exploratory baseline).
- `DE_best_1_bin`: Best-vector guided DE (exploitative baseline).
- `DE_current_to_best`: Direction-guided DE baseline.
- `HybridDE_alpha_0_2`: Congestion-guided DE with weak crowding penalty ($\alpha = 0.2$).
- `HybridDE_alpha_0_6`: Congestion-guided DE with balanced crowding penalty ($\alpha = 0.6$).
- `HybridDE_alpha_1_0`: Congestion-guided DE with strong crowding penalty ($\alpha = 1.0$).

---

## 5. Execution Examples

### Example 1: Full academic run (30 independent runs per setting)
```bash
python3 experiments/run_benchmarks.py \
  --dims 10 30 \
  --functions Sphere Rosenbrock Rastrigin Ackley Griewank \
  --runs 30 \
  --eval_factor 2000 \
  --experiment full_academic_evaluation
```

### Example 2: Comparing baselines against Game Hybrid on Multimodal Problems
```bash
python3 experiments/run_benchmarks.py \
  --dims 30 \
  --functions Rastrigin Ackley Griewank \
  --algos DE_rand_1_bin DE_current_to_best HybridDE_alpha_0_6 \
  --runs 30 \
  --experiment multimodal_comparison
```

### Example 3: Fast test run on low dimension (D=5)
```bash
python3 experiments/run_benchmarks.py \
  --dims 5 \
  --functions Sphere Rastrigin \
  --algos DE_rand_1_bin HybridDE_alpha_0_6 \
  --runs 5 \
  --eval_factor 500 \
  --experiment dev_test
```

---

## 6. Statistical Analysis & Paper Tables (Wilcoxon Test)

After running experiments, results are stored as JSON files under `results/`. You can analyze any results file directly:

```python
import json
from analysis.statistical_tests import (
    compute_summary_statistics,
    compute_wilcoxon_tests,
    export_markdown_summary_table,
    export_latex_table
)

# 1. Load results
with open("results/benchmark_results_<timestamp>.json") as f:
    data = json.load(f)

# 2. Compute mean, std, median, success rate
summary = compute_summary_statistics(data)

# 3. Print Markdown table
print(export_markdown_summary_table(summary))

# 4. Perform Wilcoxon signed-rank tests against baseline
wilcoxon = compute_wilcoxon_tests(
    summary,
    baseline_algo="DE_rand_1_bin",
    target_algos=["HybridDE_alpha_0_6", "HybridDE_alpha_1_0"]
)

for w in wilcoxon:
    print(f"{w['dimension']}D {w['benchmark']}: {w['target']} vs {w['baseline']} -> Verdict: {w['verdict']} (p={w['p_value']:.4e})")

# 5. Export LaTeX table for paper
with open("results/results_table.tex", "w") as f:
    f.write(export_latex_table(summary))
```

---

## 7. Python API (Custom Scripting)

You can also use the optimizers directly in Python:

```python
import numpy as np
from optimizers.hybrid_leader_crowding_de import HybridLeaderCrowdingDE
from tracking.aim_logger import AimTrackerCallback

def objective(x):
    return float(np.sum(x**2))

bounds = (np.full(10, -5.0), np.full(10, 5.0))

cb = AimTrackerCallback(experiment_name="custom_runs")

opt = HybridLeaderCrowdingDE(
    objective_func=objective,
    bounds=bounds,
    pop_size=40,
    num_leaders=5,
    alpha=0.6,
    max_evals=10000,
    seed=42,
    callbacks=[cb]
)

result = opt.optimize()
print("Best fitness:", result.best_fitness)
print("Best solution:", result.best_solution)
```
