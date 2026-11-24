"""
Experiment Runner CLI for Game-Theoretic Metaheuristics.

Executes 30 independent runs per algorithm across benchmark functions.
Supports multi-core parallel execution (--n_jobs).
Tracks all metrics, hyperparameters, and convergence curves in AimStack.
Also outputs summary JSON files for statistical analysis.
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

# Ensure root directory in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks.continuous_functions import get_benchmark, BENCHMARKS
from optimizers.differential_evolution import DifferentialEvolution
from optimizers.hybrid_leader_crowding_de import HybridLeaderCrowdingDE
from tracking.aim_logger import AimTrackerCallback
from experiments.configs import ExperimentConfig


OPTIMIZER_CLASSES = {
    "DifferentialEvolution": DifferentialEvolution,
    "HybridLeaderCrowdingDE": HybridLeaderCrowdingDE,
}


def resolve_n_jobs(n_jobs: int) -> int:
    """
    Resolves n_jobs value like scikit-learn / joblib:
    - 1: sequential (single process)
    - -1: all available CPUs
    - -2: all CPUs minus 1
    - -k: all CPUs minus (k - 1)
    - positive integer: exact worker count
    """
    total_cpus = os.cpu_count() or 1
    if n_jobs == 0:
        raise ValueError("n_jobs cannot be 0.")
    elif n_jobs < 0:
        workers = total_cpus + 1 + n_jobs
        return max(1, workers)
    else:
        return min(n_jobs, total_cpus)


def run_single_instance(
    algo_label: str,
    algo_meta: Dict[str, Any],
    bench_name: str,
    dim: int,
    run_idx: int,
    seed: int,
    max_evals: int,
    pop_size: int,
    experiment_name: str,
    enable_aim: bool = True,
    log_freq: int = 10,
) -> Dict[str, Any]:
    """Runs a single optimization instance and returns summary results."""
    benchmark = get_benchmark(bench_name)
    bounds = benchmark.get_bounds(dim)

    callbacks = []
    if enable_aim:
        aim_cb = AimTrackerCallback(
            experiment_name=experiment_name,
            hparams={
                "algo_label": algo_label,
                "benchmark": bench_name,
                "dimension": dim,
                "run_idx": run_idx,
                "seed": seed,
            },
            log_frequency=log_freq,
        )
        callbacks.append(aim_cb)

    # Instantiate optimizer
    cls_name = algo_meta["class"]
    optimizer_cls = OPTIMIZER_CLASSES[cls_name]
    kwargs = algo_meta.get("kwargs", {}).copy()

    optimizer = optimizer_cls(
        objective_func=benchmark.func,
        bounds=bounds,
        pop_size=pop_size,
        max_evals=max_evals,
        max_iters=None,
        seed=seed,
        callbacks=callbacks,
        **kwargs,
    )

    t0 = time.perf_counter()
    result = optimizer.optimize()
    elapsed = time.perf_counter() - t0

    is_success = benchmark.is_success(result.best_fitness)

    record = {
        "algo_label": algo_label,
        "algo_class": cls_name,
        "benchmark": bench_name,
        "dimension": dim,
        "run_idx": run_idx,
        "seed": seed,
        "best_fitness": float(result.best_fitness),
        "evaluations": int(result.evaluations),
        "iterations": int(result.iterations),
        "runtime_seconds": float(elapsed),
        "success": bool(is_success),
    }

    return record


def _worker_wrapper(task_args: tuple) -> Dict[str, Any]:
    """Helper unpacking args for process pool."""
    return run_single_instance(*task_args)


def main():
    parser = argparse.ArgumentParser(description="Run metaheuristic benchmark experiments.")
    parser.add_argument("--dims", nargs="+", type=int, default=[10, 30], help="Dimensions to evaluate (e.g. 10 30)")
    parser.add_argument("--functions", nargs="+", type=str, default=None, help="Benchmark functions to run")
    parser.add_argument("--algos", nargs="+", type=str, default=None, help="Algorithm labels to run")
    parser.add_argument("--runs", type=int, default=30, help="Number of runs per config (default: 30)")
    parser.add_argument("--eval_factor", type=int, default=1000, help="Max evals factor: evals = factor * D")
    parser.add_argument("--pop_size", type=int, default=50, help="Population size NP")
    parser.add_argument("--experiment", type=str, default="full_benchmarks_study", help="Aim experiment name")
    parser.add_argument("--disable-aim", action="store_true", help="Disable Aim tracking")
    parser.add_argument("--outdir", type=str, default="results", help="Directory to save raw json results")
    parser.add_argument(
        "--n_jobs",
        type=int,
        default=-2,
        help="Number of parallel workers. -1 uses all CPUs, -2 uses all CPUs except 1 (default: -2).",
    )

    args = parser.parse_args()
    config = ExperimentConfig()

    dims = args.dims
    functions = args.functions or config.functions
    num_runs = args.runs
    enable_aim = not args.disable_aim
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    num_workers = resolve_n_jobs(args.n_jobs)

    available_algos = config.algorithms
    selected_algos = args.algos or list(available_algos.keys())

    print(f"=== Starting Experiment Suite: {args.experiment} ===")
    print(f"Dimensions: {dims}")
    print(f"Benchmarks: {functions}")
    print(f"Algorithms: {selected_algos}")
    print(f"Runs per setting: {num_runs}")
    print(f"Parallel workers (n_jobs={args.n_jobs}): {num_workers} active processes (Total system CPUs: {os.cpu_count()})")
    print(f"Aim tracking: {'Enabled' if enable_aim else 'Disabled'}")

    # Build task list
    tasks = []
    for d in dims:
        max_evals = args.eval_factor * d
        pop_size = args.pop_size
        for f_name in functions:
            for algo_lbl in selected_algos:
                algo_meta = available_algos[algo_lbl]
                for r in range(1, num_runs + 1):
                    seed = config.base_seed + r
                    task_args = (
                        algo_lbl,
                        algo_meta,
                        f_name,
                        d,
                        r,
                        seed,
                        max_evals,
                        pop_size,
                        args.experiment,
                        enable_aim,
                        10,
                    )
                    tasks.append(task_args)

    total_tasks = len(tasks)
    print(f"Total tasks to execute: {total_tasks}")

    all_records = []
    completed = 0

    if num_workers == 1:
        # Sequential execution
        for task in tasks:
            rec = _worker_wrapper(task)
            all_records.append(rec)
            completed += 1
            if completed % 10 == 0 or completed == total_tasks:
                print(f"[{completed}/{total_tasks}] Finished (D={rec['dimension']}, {rec['benchmark']}, {rec['algo_label']}, run={rec['run_idx']}) - Best: {rec['best_fitness']:.4e}")
    else:
        # Parallel execution across process pool
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            futures = [executor.submit(_worker_wrapper, task) for task in tasks]
            for future in as_completed(futures):
                rec = future.result()
                all_records.append(rec)
                completed += 1
                if completed % 10 == 0 or completed == total_tasks:
                    print(f"[{completed}/{total_tasks}] Finished (D={rec['dimension']}, {rec['benchmark']}, {rec['algo_label']}, run={rec['run_idx']}) - Best: {rec['best_fitness']:.4e}")

    # Sort records consistently
    all_records.sort(key=lambda x: (x["dimension"], x["benchmark"], x["algo_label"], x["run_idx"]))

    # Save complete records to JSON
    timestamp = int(time.time())
    out_file = outdir / f"benchmark_results_{timestamp}.json"
    with open(out_file, "w") as f:
        json.dump(all_records, f, indent=2)

    print(f"\nExperiment complete! Saved {len(all_records)} run records to {out_file}")


if __name__ == "__main__":
    main()
