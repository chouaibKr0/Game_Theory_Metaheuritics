# Researcher & Experimenter Guide

This guide is organized in two parts:
1. **Part 1 — Exploring & Reading the Repository:** How to read the algorithms, raw JSON results, and generated reports without needing to re-run anything first.
2. **Part 2 — Running Experiments & Generating Reports:** How to set up the environment, execute benchmarks or sensitivity sweeps, and build isolated report folders.

For the intellectual origin, design iterations, and bugs uncovered along the way, see [DESIGN_WALKTHROUGH.md](DESIGN_WALKTHROUGH.md).

---

## Part 1: How to Read the Codebase, Results, and Reports

### 1.1 Reading the Algorithms (`optimizers/` and `experiments/configs.py`)

Start with `experiments/configs.py` (`ExperimentConfig.algorithms`), which maps every experiment label to its Python class and hyperparameters. The optimizer hierarchy is:

```text
BaseOptimizer (optimizers/base_optimizer.py)
├── DifferentialEvolution (optimizers/differential_evolution.py)
│   └── Baselines: DE_rand_1_bin, DE_best_1_bin, DE_current_to_best
└── HybridLeaderCrowdingDE (optimizers/hybrid_leader_crowding_de.py)
    ├── HybridLeaderRandomAssignmentDE (optimizers/hybrid_leader_random_de.py)
    │   └── Control: HybridControl_Random_K5 (uniform random leader, alpha=0)
    └── HybridLeaderCrowdingDynamicDE (optimizers/hybrid_leader_crowding_dynamic_de.py)
        └── HybridLeaderCrowdingNicheDynamicDE (optimizers/hybrid_leader_crowding_niche_dynamic_de.py)
            └── HybridLeaderCrowdingDiscreteDE (optimizers/hybrid_leader_crowding_discrete_de.py)
                └── HybridLeaderDiscreteRandomAssignmentDE (optimizers/hybrid_leader_discrete_random_de.py)
```

**Where to look inside each class:**
- **`HybridLeaderCrowdingDE` (`optimizers/hybrid_leader_crowding_de.py`):**
  - `_compute_annealing_state()`: Exponential decay $\gamma(\tau)$ over the final 35% of budget (`anneal_start_frac=0.65`), driving $\alpha \to 0$, $K_{\text{eff}} \to 1$, and $F_{\text{lead}} \to F$.
  - `_select_leaders()`: Rank-sorted distance filtering ($\delta_{\min} = 0.05$ continuous) with best-ranked backfill if fewer than $K_{\text{eff}}$ separated leaders exist.
  - `_compute_leader_qualities()`: Scale-free rank quality $q_{k,\text{static}} = (K_{\text{eff}} - r_k + 1) / K_{\text{eff}}$.
  - `_solve_congestion_game()`: Warm-started asynchronous best-response passes ($M=10$) maximizing $u_i(k, \mathbf{s}_{-i}) = q_k / (1 + \alpha_{\text{eff}} \tilde{n}_k)$.
- **`HybridLeaderCrowdingDynamicDE` (`optimizers/hybrid_leader_crowding_dynamic_de.py`):**
  - `_prepare_dynamic_qualities()` & `_update_dynamic_qualities()`: Multiplicative rank-anchored EMA bonus $q_k^{(t)} = q_{k,\text{static}}(1 + \text{EMA}_k^{(t)})$, updated from realized follower replacement rates.
- **`HybridLeaderCrowdingNicheDynamicDE` (`optimizers/hybrid_leader_crowding_niche_dynamic_de.py`):**
  - Matches each generation-$t$ leader to its nearest generation-$(t-1)$ leader; inherits $\text{EMA}_j^{(t-1)}$ if $d_{\text{norm}} \le 0.05$, otherwise resets $\text{EMA}_k^{(t)} = 0$.
- **`HybridLeaderCrowdingDiscreteDE` (`optimizers/hybrid_leader_crowding_discrete_de.py`):**
  - `_tour_edges()` & `_edge_distance_sets()`: Permutation-invariant undirected edge dissimilarity ($\delta_{\min} = 0.15$).
  - Replaces continuous vector mutation with Enhanced Edge Recombination Crossover (ERX) + blind topological inversion/relocation mutation (`anneal_f_lead=False`, $CR=0.9$, mutation rate $0.35$).
- **Controls (`hybrid_leader_random_de.py`, `hybrid_leader_discrete_random_de.py`, and `HybridControl_K1`):**
  - Override `_solve_congestion_game()` with uniform random assignment (`s_i ~ Uniform{0..K_eff-1}`) while keeping all other niching, mutation/ERX, and annealing mechanics identical.

---

### 1.2 Reading the Raw Results (`results/`)

Each benchmark execution writes paired timestamped JSON files in `results/`:

1. **`results/benchmark_results_<ts>.json`** — One record per independent run:
   - `family` (`"continuous"` or `"tsp"`), `algo_label`, `algo_class`, `benchmark`, `dimension`, `run_idx`, `seed` (`1001..1030`).
   - `best_fitness`, `optimal_value`, `gap_percent`, `success` (boolean vs. tolerance).
   - `evaluations`, `iterations`, `evals_to_target` (budget to hit success threshold, or `null`), `convergence_auc` (normalized area under the best-fitness curve), `runtime_seconds`.
2. **`results/trajectories_<ts>.json`** — Per-run time series (subsampled to 100 checkpoints):
   - `steps`, `best_fitness`, `diversity` (mean Euclidean distance to centroid).
   - Game-theoretic runs also log `game_steps`, `entropy`, `leader_proportions`, `leader_qualities`, `br_passes`, `strategy_switches` (and `best_tour` on TSP).
3. **`results/sensitivity_results_<ts>.json`** — OFAT sweep records:
   - `param_name` (`alpha`, `num_leaders`, `f_lead`, `ema_beta`, `max_br_passes`), `param_value`, `best_fitness`, `mean_entropy`, `mean_br_passes`, `runtime_seconds`.

**Key `v2` Experiment Batches in `results/`:**
- `1796140464` (10D), `1796140867` (30D), `1796141458` (50D): Main continuous suite across 5 functions.
- `1796142121` (100D Ackley/Griewank/Rosenbrock) & `1796142628` (100D Rastrigin/Sphere).
- `1796143316`: 50D $\alpha \in \{0.2, 0.6, 1.0\}$ sweep.
- `1796143860` (30D) & `1796144288` (50D): Continuous ablation controls (`HybridControl_K1`, `HybridControl_Random_K5`).
- `1796145030` (TSPLIB `eil51`, `berlin52`, `st70`) & `1796152339` (`HybridDiscreteControl_Random_K5` on `eil51`, `berlin52`).
- `1796147087`: Complete 1,260-run OFAT sensitivity sweep (earlier `1795*` files correspond to pre-annealing `v1` fixed-schedule baselines).

---

### 1.3 Reading the Generated Reports (`reports/` and `analysis/`)

Each folder under `reports/<experiment>_<results_stem>/` is isolated and self-contained:

```text
reports/<experiment>_<results_stem>/
├── tables/
│   ├── summary_statistics.md / .tex   # Best, Mean ± Std (ddof=1), Median, SR, Conv. AUC, Runtime
│   └── wilcoxon_tests.md / .tex       # Pairwise Wilcoxon signed-rank tests vs. baselines
├── boxplots/                          # Final fitness distributions across 30 runs
├── convergence/                       # Log-fitness trajectories (mean ± std)
├── diversity/                         # Mean distance to centroid over generations
├── game_dynamics/                     # Shannon entropy H(s), leader load proportions, q_k^(t)
├── tsp_tours/                         # Best tour visualizations (when TSP data is present)
└── sensitivity/                       # 2x2 OFAT parameter sensitivity plots
```

**How to read `wilcoxon_tests.md` (`analysis/statistical_tests.py`):**
- Verdicts (`+`, `=`, `-`) are determined by **true signed-rank sum directionality** ($W^+$ vs. $W^-$) and rank-biserial correlation $r_{rb} = (W^+ - W^-) / [n(n+1)/2] \in [-1, +1]$ at $\alpha = 0.05$, avoiding mean-vs.-median sign inversions on bimodal distributions.
- `+` means the target algorithm is significantly better than the baseline; `-` means significantly worse; `=` means no statistically significant difference ($p \ge 0.05$).

---

## Part 2: How to Execute Experiments & Regenerate Reports

### 2.1 Environment Setup

The repository uses Python 3.11 in `.venv` (required for `aimrocks` if AimStack tracking is enabled).

```bash
# Using existing .venv
source .venv/bin/activate
# Or invoke directly: .venv/bin/python3 <script>

# Fresh setup with uv
~/.local/bin/uv venv .venv --python 3.11
source .venv/bin/activate
~/.local/bin/uv pip install -r requirements.txt
```

### 2.2 Running Benchmark Experiments (`experiments/run_benchmarks.py`)

| Flag | Description | Default |
| :--- | :--- | :--- |
| `--family` | Problem family (`continuous`, `tsp`, `all`) | `all` |
| `--dims` | Continuous dimensions (e.g., `10 30 50 100`) | `10 30` |
| `--functions` | Continuous functions | `Sphere Rosenbrock Rastrigin Ackley Griewank` |
| `--tsp_instances` | TSPLIB instances (`eil51`, `berlin52`, `st70`) | `eil51 berlin52 st70` |
| `--algos` | Subset of keys from `experiments/configs.py` | All configured |
| `--runs` | Independent runs per configuration | `30` |
| `--eval_factor` | Budget multiplier (`max_evals = factor * D`) | `1000` |
| `--pop_size` | Population size ($NP$) | `50` |
| `--n_jobs` | Parallel worker processes (`-2`: all cores minus 1) | `-2` |
| `--disable-aim` | Skip AimStack logging | `False` |
| `--experiment` | Experiment label | `full_benchmarks_study` |
| `--outdir` | Output directory for raw JSON files | `results` |

**Examples:**

```bash
# Quick smoke test
.venv/bin/python3 experiments/run_benchmarks.py \
  --family all --dims 10 --functions Sphere Rastrigin --tsp_instances eil51 \
  --algos DE_current_to_best HybridDE_alpha_0_6 --runs 2 --eval_factor 200 \
  --disable-aim --experiment quick_test

# Continuous 50D ablation run
.venv/bin/python3 experiments/run_benchmarks.py \
  --family continuous --dims 50 --functions Ackley Rosenbrock \
  --algos DE_current_to_best HybridControl_K1 HybridControl_Random_K5 HybridDE_alpha_0_6 HybridDynamicDE_alpha_0_6 HybridNicheDynamicDE_alpha_0_6 \
  --runs 30 --eval_factor 1000 --disable-aim --experiment ablation_d50

# Discrete TSP run (including random control)
.venv/bin/python3 experiments/run_benchmarks.py \
  --family tsp --tsp_instances eil51 berlin52 st70 \
  --algos DE_current_to_best HybridDiscreteDE_alpha_0_6 HybridDiscreteNicheDynamicDE_alpha_0_6 HybridDiscreteControl_Random_K5 \
  --runs 30 --eval_factor 1000 --disable-aim --experiment tsp_study
```

### 2.3 Running Sensitivity Sweeps (`experiments/run_sensitivity.py`)

```bash
.venv/bin/python3 experiments/run_sensitivity.py --runs 30 --eval_factor 1000
```

Outputs `results/sensitivity_results_<ts>.json` sweeping `alpha`, `num_leaders`, `f_lead`, `ema_beta`, and `max_br_passes` on 10D Rastrigin and TSP `eil51`.

### 2.4 Generating Isolated Reports (`analysis/generate_reports.py`)

```bash
.venv/bin/python3 analysis/generate_reports.py \
  --results results/benchmark_results_<ts>.json \
  --trajectories results/trajectories_<ts>.json \
  --sensitivity results/sensitivity_results_<ts>.json \
  --experiment my_study
```

### 2.5 Optional AimStack Dashboard & Direct Python API

```bash
# Interactive AimStack UI (if runs were logged without --disable-aim)
.venv/bin/aim up --port 43800
```

```python
import numpy as np
from optimizers.hybrid_leader_crowding_de import HybridLeaderCrowdingDE

opt = HybridLeaderCrowdingDE(
    objective_func=lambda x: float(np.sum(x**2)),
    bounds=(np.full(10, -5.12), np.full(10, 5.12)),
    pop_size=50,
    num_leaders=5,
    alpha=0.6,
    max_evals=10000,
    seed=42,
)
result = opt.optimize()
print(result.best_fitness, result.evaluations)
```
