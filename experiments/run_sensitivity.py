"""
Parameter Sensitivity Study Runner (Partie E requirement).

Performs a one-factor-at-a-time (OFAT) sweep around the default
HybridLeaderCrowdingDE configuration across four game/hybrid parameters:
  - alpha (congestion penalty):        [0.0, 0.2, 0.6, 1.0, 2.0]
  - num_leaders (K):                   [3, 5, 8, 10]
  - f_lead (leader attraction step):   [0.2, 0.5, 0.8]
  - max_br_passes (M, BR iterations):  [1, 3, 5, 10]

Note: alpha = 0.0 serves as the "no-congestion" ablation baseline where
followers greedily collapse onto the highest-ranked leader.
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Any, List
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks.continuous_functions import get_benchmark
from benchmarks.tsp_problems import get_tsp_benchmark
from optimizers.hybrid_leader_crowding_de import HybridLeaderCrowdingDE
from optimizers.hybrid_leader_crowding_dynamic_de import HybridLeaderCrowdingDynamicDE
from optimizers.hybrid_leader_crowding_niche_dynamic_de import HybridLeaderCrowdingNicheDynamicDE
from experiments.configs import ExperimentConfig
from experiments.run_benchmarks import resolve_n_jobs


DEFAULT_HYBRID_PARAMS = {
    "num_leaders": 5,
    "alpha": 0.6,
    "f_lead": 0.5,
    "max_br_passes": 10,
    "mutation_factor": 0.7,
    "crossover_rate": 0.8,
}

SENSITIVITY_GRID_STATIC = {
    "alpha": [0.0, 0.2, 0.6, 1.0, 2.0],
    "num_leaders": [3, 5, 8, 10],
    "f_lead": [0.2, 0.5, 0.8],
    "max_br_passes": [1, 3, 5, 10],
}

SENSITIVITY_GRID_DYNAMIC = {
    **SENSITIVITY_GRID_STATIC,
    "ema_beta": [0.05, 0.1, 0.2, 0.5, 0.8],
}


def _run_sensitivity_task(
    variant: str,
    param_name: str,
    param_value: Any,
    family: str,
    bench_name: str,
    dim: int,
    run_idx: int,
    seed: int,
    max_evals: int,
    pop_size: int,
) -> Dict[str, Any]:
    """Executes one sensitivity run and records fitness, entropy, and runtime."""
    if family == "continuous":
        bench = get_benchmark(bench_name)
        bounds = bench.get_bounds(dim)
        obj_func = bench.func
    else:
        tsp = get_tsp_benchmark(bench_name)
        bounds = tsp.get_bounds()
        dim = tsp.num_cities
        obj_func = tsp.func

    kwargs = DEFAULT_HYBRID_PARAMS.copy()
    if variant in ("dynamic", "niche_dynamic"):
        kwargs["ema_beta"] = 0.2
    kwargs[param_name] = param_value

    if variant == "niche_dynamic":
        opt_cls = HybridLeaderCrowdingNicheDynamicDE
    elif variant == "dynamic":
        opt_cls = HybridLeaderCrowdingDynamicDE
    else:
        opt_cls = HybridLeaderCrowdingDE
    optimizer = opt_cls(
        objective_func=obj_func,
        bounds=bounds,
        pop_size=pop_size,
        max_evals=max_evals,
        max_iters=None,
        seed=seed,
        **kwargs,
    )

    t0 = time.perf_counter()
    result = optimizer.optimize()
    elapsed = time.perf_counter() - t0

    extra = result.extra_metrics or {}
    mean_entropy = float(np.mean(extra["history_entropy"])) if extra.get("history_entropy") else 0.0
    mean_br_passes = float(np.mean(extra["history_br_passes"])) if extra.get("history_br_passes") else 0.0

    return {
        "param_name": param_name,
        "param_value": param_value,
        "family": family,
        "benchmark": bench_name,
        "dimension": dim,
        "run_idx": run_idx,
        "seed": seed,
        "best_fitness": float(result.best_fitness),
        "mean_entropy": mean_entropy,
        "mean_br_passes": mean_br_passes,
        "runtime_seconds": float(elapsed),
    }


def _worker(args_tuple: tuple) -> Dict[str, Any]:
    return _run_sensitivity_task(*args_tuple)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run parameter sensitivity study for HybridDE variants.")
    parser.add_argument("--variant", choices=["static", "dynamic", "niche_dynamic"], default="static", help="HybridDE variant (default: static)")
    parser.add_argument("--runs", type=int, default=30, help="Independent runs per setting (default: 30)")
    parser.add_argument("--eval_factor", type=int, default=1000, help="Max evals factor: evals = factor * D")
    parser.add_argument("--pop_size", type=int, default=50, help="Population size NP")
    parser.add_argument("--outdir", type=str, default="results", help="Output directory")
    parser.add_argument("--n_jobs", type=int, default=-2, help="Parallel workers (default: -2)")
    args = parser.parse_args()

    config = ExperimentConfig()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    num_workers = resolve_n_jobs(args.n_jobs)
    grid = SENSITIVITY_GRID_DYNAMIC if args.variant in ("dynamic", "niche_dynamic") else SENSITIVITY_GRID_STATIC

    # Representative targets: 1 continuous multimodal (Rastrigin 10D) + 1 TSP (eil51)
    targets = [
        ("continuous", "Rastrigin", 10),
        ("tsp", "eil51", 51),
    ]

    tasks = []
    for param_name, values in grid.items():
        for val in values:
            for family, bench_name, dim in targets:
                max_evals = args.eval_factor * dim
                for r in range(1, args.runs + 1):
                    seed = config.base_seed + r
                    tasks.append((
                        args.variant, param_name, val, family, bench_name, dim, r, seed, max_evals, args.pop_size
                    ))

    print(f"=== Starting Sensitivity Study ({args.variant}, {len(tasks)} total runs, {num_workers} workers) ===")
    records: List[Dict[str, Any]] = []
    completed = 0

    if num_workers == 1:
        for t in tasks:
            rec = _worker(t)
            records.append(rec)
            completed += 1
            if completed % 50 == 0 or completed == len(tasks):
                print(f"[{completed}/{len(tasks)}] {rec['param_name']}={rec['param_value']} on {rec['benchmark']} -> {rec['best_fitness']:.4e}")
    else:
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            futures = [executor.submit(_worker, t) for t in tasks]
            for f in as_completed(futures):
                rec = f.result()
                records.append(rec)
                completed += 1
                if completed % 50 == 0 or completed == len(tasks):
                    print(f"[{completed}/{len(tasks)}] {rec['param_name']}={rec['param_value']} on {rec['benchmark']} -> {rec['best_fitness']:.4e}")

    records.sort(key=lambda x: (x["param_name"], str(x["param_value"]), x["benchmark"], x["run_idx"]))
    timestamp = int(time.time())
    out_file = outdir / f"sensitivity_results_{timestamp}.json"
    with open(out_file, "w") as f:
        json.dump(records, f, indent=2)

    print(f"\nSensitivity study complete! Saved {len(records)} records to {out_file}")


if __name__ == "__main__":
    main()
