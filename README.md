# Game Theory in Metaheuristics: Leader-Choice Congestion DE

Experimental platform for **Hybrid Leader-Crowding Differential Evolution (`HybridDE`)**, embedding a singleton congestion game inside Differential Evolution (DE) to regulate follower allocation across $K$ spatially filtered leader niches.

- **Researcher & Experimenter Guide:** [documentation/GUIDE.md](documentation/GUIDE.md)
- **Design Walkthrough & Algorithmic Evolution:** [documentation/DESIGN_WALKTHROUGH.md](documentation/DESIGN_WALKTHROUGH.md)
- **Formal French Modeling Draft:** [documentation/modeling_draft.md](documentation/modeling_draft.md)

---

## 1. Game-Theoretic & Algorithmic Summary

- **Players & Strategies:** $N = NP - K_{\text{eff}}$ follower individuals select among $K_{\text{eff}} \le K$ distance-filtered leader exemplars $\mathcal{L}^{(t)} = \{L_1, \dots, L_{K_{\text{eff}}}\}$.
- **Congestion-Penalized Utility:**
  $$u_i(k, \mathbf{s}_{-i}) = \frac{q_k^{(t)}}{1 + \alpha(t)\,\tilde{n}_k}, \qquad \Phi(\mathbf{s}) = \sum_{k=1}^{K_{\text{eff}}} \sum_{m=1}^{n_k(\mathbf{s})} \frac{q_k^{(t)}}{1 + \alpha(t)\,m}$$
- **Leader Quality Variants:**
  - **Static (`HybridLeaderCrowdingDE`):** scale-invariant rank quality $q_{k,\text{static}} = \frac{K_{\text{eff}} - r_k + 1}{K_{\text{eff}}}$.
  - **Rank-Anchored Dynamic (`HybridLeaderCrowdingDynamicDE`):** realized-success bonus $q_k^{(t)} = q_{k,\text{static}}(1 + \text{EMA}_k^{(t)})$ preventing late-stage payoff-floor collapse.
  - **Spatial-Niche Dynamic (`HybridLeaderCrowdingNicheDynamicDE`):** inherits $\text{EMA}_j^{(t-1)}$ by spatial proximity ($d_{\text{norm}} \le 0.05$).
- **Terminal Annealing (65%–100% Budget):** Smoothly decays $\alpha(p) \to 0$, $K_{\text{eff}}(p) \to 1$, and $F_{\text{lead}}(p) \to F$ over the final 35% of evaluations to unify early basin escape with late-stage local polishing.
- **Permutation-Aware Discrete TSP (`HybridLeaderCrowdingDiscreteDE`):** Undirected edge-dissimilarity niching ($\delta_{\min} = 0.15$), Enhanced Edge Recombination Crossover (ERX), and blind topological perturbation.
- **Ablation Controls:** `HybridLeaderRandomAssignmentDE` (`HybridControl_Random_K5`), single-leader `HybridControl_K1`, and discrete `HybridLeaderDiscreteRandomAssignmentDE` (`HybridDiscreteControl_Random_K5`).

---

## 2. Repository Structure

```text
├── documentation/
│   ├── GUIDE.md                                  # Researcher & experimenter guide (read first, then run)
│   ├── DESIGN_WALKTHROUGH.md                     # Origin, design evolution, bugs fixed, & honest synthesis
│   └── modeling_draft.md                         # Formal game-theoretic specification
├── optimizers/
│   ├── base_optimizer.py                         # Abstract BaseOptimizer, callbacks, OptimizationResult
│   ├── differential_evolution.py                 # Baselines: rand/1/bin, best/1/bin, current-to-best/1/bin
│   ├── hybrid_leader_crowding_de.py              # Static congestion-game DE + terminal annealing
│   ├── hybrid_leader_crowding_dynamic_de.py      # Rank-anchored dynamic EMA congestion-game DE
│   ├── hybrid_leader_crowding_niche_dynamic_de.py# Spatial-niche EMA inheritance variant
│   ├── hybrid_leader_crowding_discrete_de.py     # Permutation-space ERX + edge-dissimilarity TSP hybrid
│   ├── hybrid_leader_random_de.py                # Continuous no-game control (uniform random leader)
│   └── hybrid_leader_discrete_random_de.py       # Discrete no-game control (uniform random leader)
├── benchmarks/
│   ├── continuous_functions.py                   # Sphere, Rosenbrock, Rastrigin, Ackley, Griewank, Schwefel
│   └── tsp_problems.py                           # Embedded TSPLIB EUC_2D (eil51, berlin52, st70)
├── experiments/
│   ├── configs.py                                # Centralized algorithm & hyperparameter registry
│   ├── run_benchmarks.py                         # Parallel 30-run benchmark runner (Continuous + TSP)
│   └── run_sensitivity.py                        # OFAT sensitivity sweeps (alpha, K, f_lead, ema_beta, M)
├── analysis/
│   ├── statistical_tests.py                      # Summary stats, AUC, signed-rank Wilcoxon & r_rb
│   ├── plot_generators.py                        # Convergence, boxplots, diversity, entropy, TSP, sensitivity
│   └── generate_reports.py                       # Isolated report generator (Markdown, LaTeX, PNGs)
├── tracking/
│   └── aim_logger.py                             # Optional AimStack run-tracking callback
├── scripts/
│   └── recover_missing_histories.py              # Utility for recovering trajectory histories
├── results/                                      # Raw JSON benchmark, trajectory, and sensitivity outputs
└── reports/                                      # Generated tables & figures per experiment (gitignored)
```

---

## 3. Quickstart

See [documentation/GUIDE.md](documentation/GUIDE.md) for full details on reading the codebase, interpreting JSON outputs/reports, and running custom experiments.

```bash
# 1. Run benchmarks (Continuous 10D/30D + TSP, 30 runs each)
.venv/bin/python3 experiments/run_benchmarks.py --family all --runs 30 --eval_factor 1000 --disable-aim

# 2. Run OFAT parameter sensitivity sweep
.venv/bin/python3 experiments/run_sensitivity.py --runs 30 --eval_factor 1000

# 3. Generate isolated tables (Markdown + LaTeX + Wilcoxon) and figures
.venv/bin/python3 analysis/generate_reports.py \
  --results results/benchmark_results_<ts>.json \
  --trajectories results/trajectories_<ts>.json \
  --sensitivity results/sensitivity_results_<ts>.json \
  --experiment <experiment_name>
```
