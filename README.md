# Game Theory in Metaheuristics: Leader-Choice Congestion DE

Experimentation hub for the assignment in [Docs/Projet IVM2_2026.pdf](Docs/Projet%20IVM2_2026.pdf), implementing the **Follower Leader-Choice Congestion Game** within **Differential Evolution (DE)** as specified in [Docs/modeling_draft.md](Docs/modeling_draft.md).

---

## 1. Game-Theoretic Model Summary

- **Players:** $N = NP - K$ follower individuals at generation $t$.
- **Strategies:** Each follower $i$ selects a leader niche $s_i \in \{1, \dots, K\}$ from $K$ distance-filtered leaders $\mathcal{L}^{(t)} = \{L_1, \dots, L_K\}$.
- **Payoff:** Rank-normalized leader quality $q_k = \frac{K - r_k + 1}{K}$ penalized by congestion:
  $$u_i(k, \mathbf{s}_{-i}) = \frac{q_k}{1 + \alpha \, \tilde{n}_k}$$
- **Solution Concept:** Pure Strategy Nash Equilibrium (PNE) via $M$ asynchronous best-response passes.
- **Guided Mutation:** $v_i = x_i + F_{\text{lead}}(L_{s_i} - x_i) + F(x_{r_1} - x_{r_2})$, followed by standard binomial crossover and greedy selection.

---

## 2. Repository Structure

```
├── Docs/
│   ├── Projet IVM2_2026.pdf          # Official assignment specification
│   └── modeling_draft.md             # Formal congestion-game specification
├── optimizers/
│   ├── base_optimizer.py                 # Abstract BaseOptimizer, callbacks, OptimizationResult
│   ├── differential_evolution.py         # Baseline DE (rand/1, best/1, current-to-best/1)
│   ├── hybrid_leader_crowding_de.py      # Static Congestion-Game Hybrid DE (rank-based q_k)
│   ├── hybrid_leader_crowding_dynamic_de.py # Dynamic Congestion-Game Hybrid DE (realized-success EMA q_k^(t))
│   └── hybrid_leader_random_de.py        # No-Game Control (uniform random leader assignment)
├── benchmarks/
│   ├── continuous_functions.py       # Family 1: Sphere, Rosenbrock, Rastrigin, Ackley, Griewank, Schwefel
│   └── tsp_problems.py               # Family 2: TSPLIB EUC_2D (eil51, berlin52, st70) via Random-Key encoding
├── experiments/
│   ├── configs.py                    # Shared hyperparameter & benchmark configs
│   ├── run_benchmarks.py             # Parallel 30-run benchmark runner (Continuous + TSP)
│   └── run_sensitivity.py            # OFAT sensitivity sweep (alpha, K, f_lead, max_br_passes)
├── analysis/
│   ├── statistical_tests.py          # Summary stats, convergence AUC, Wilcoxon signed-rank tests
│   ├── plot_generators.py            # Convergence, boxplots, diversity, entropy, proportions, TSP, sensitivity
│   └── generate_reports.py           # Isolated report generator (Markdown, LaTeX, PNGs)
├── tracking/
│   └── aim_logger.py                 # Optional AimStack callback
├── results/                          # Raw JSON experiment outputs
└── reports/                          # Generated tables & figures per experiment
```

---

## 3. Dependencies & Justification (Partie C)

- **Python 3.11** + **NumPy** (`numpy>=1.24.0`): vectorized population/fitness/matrix operations.
- **SciPy** (`scipy>=1.10.0`): Wilcoxon signed-rank & Mann-Whitney U statistical tests (`analysis/statistical_tests.py`).
- **Matplotlib** (`matplotlib>=3.7.0`): publication-ready convergence, boxplot, diversity, game-dynamics, TSP tour, and sensitivity plots.
- **Aim** (`aim>=3.24.0`, optional): interactive run tracking (`--disable-aim` skips it cleanly).

---

## 4. Quickstart Commands

See [GUIDE.md](GUIDE.md) for all CLI flags.

```bash
# 1. Run full holistic benchmarks (Continuous 10D/30D + TSP, 30 runs each)
.venv/bin/python3 experiments/run_benchmarks.py --family all --runs 30 --eval_factor 1000 --disable-aim

# 2. Run parameter sensitivity study (alpha, K, f_lead, max_br_passes, 30 runs each)
.venv/bin/python3 experiments/run_sensitivity.py --runs 30 --eval_factor 1000

# 3. Generate isolated tables (Markdown + LaTeX + Wilcoxon) and all figures
.venv/bin/python3 analysis/generate_reports.py \
  --results results/benchmark_results_<ts>.json \
  --trajectories results/trajectories_<ts>.json \
  --sensitivity results/sensitivity_results_<ts>.json \
  --experiment full_holistic_study
```
