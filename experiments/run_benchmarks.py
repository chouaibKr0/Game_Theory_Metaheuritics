"""
Experiment Runner CLI for Game-Theoretic Metaheuristics.

Executes 30 independent runs per algorithm across two problem families:
  1. Continuous benchmark functions (Sphere, Rosenbrock, Rastrigin, Ackley, Griewank, Schwefel)
  2. Traveling Salesman Problem (TSPLIB EUC_2D instances via Random-Key encoding)

Supports multi-core parallel execution (--n_jobs), AimStack tracking, and saves:
  - results/benchmark_results_<timestamp>.json  (per-run summary metrics)
  - results/trajectories_<timestamp>.json       (downsampled curves & game dynamics for all runs)
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import numpy as np

# Ensure root directory in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks.continuous_functions import get_benchmark
from benchmarks.tsp_problems import get_tsp_benchmark
from optimizers.differential_evolution import DifferentialEvolution
from optimizers.hybrid_leader_crowding_de import HybridLeaderCrowdingDE
from optimizers.hybrid_leader_crowding_dynamic_de import HybridLeaderCrowdingDynamicDE
from optimizers.hybrid_leader_crowding_niche_dynamic_de import HybridLeaderCrowdingNicheDynamicDE
from optimizers.hybrid_leader_crowding_discrete_de import HybridLeaderCrowdingDiscreteDE
from optimizers.hybrid_leader_discrete_random_de import HybridLeaderDiscreteRandomAssignmentDE
from optimizers.hybrid_leader_random_de import HybridLeaderRandomAssignmentDE
from tracking.aim_logger import AimTrackerCallback
from experiments.configs import ExperimentConfig


OPTIMIZER_CLASSES = {
    "DifferentialEvolution": DifferentialEvolution,
    "HybridLeaderCrowdingDE": HybridLeaderCrowdingDE,
    "HybridLeaderCrowdingDynamicDE": HybridLeaderCrowdingDynamicDE,
    "HybridLeaderCrowdingNicheDynamicDE": HybridLeaderCrowdingNicheDynamicDE,
    "HybridLeaderCrowdingDiscreteDE": HybridLeaderCrowdingDiscreteDE,
    "HybridLeaderDiscreteRandomAssignmentDE": HybridLeaderDiscreteRandomAssignmentDE,
    "HybridLeaderRandomAssignmentDE": HybridLeaderRandomAssignmentDE,
}


def resolve_n_jobs(n_jobs: int) -> int:
    """
    Resolves n_jobs value like scikit-learn / joblib:
    - 1: sequential (single process)
    - -1: all available CPUs
    - -2: all CPUs minus 1
    - positive integer: exact worker count
    """
    total_cpus = os.cpu_count() or 1
    if n_jobs == 0:
        raise ValueError("n_jobs cannot be 0.")
    if n_jobs < 0:
        return max(1, total_cpus + 1 + n_jobs)
    return min(n_jobs, total_cpus)


def _downsample_indices(length: int, max_points: int = 100) -> np.ndarray:
    """Returns evenly spaced indices to keep trajectory JSONs compact."""
    if length <= max_points:
        return np.arange(length, dtype=int)
    return np.unique(np.linspace(0, length - 1, num=max_points, dtype=int))


def _compute_convergence_speed(
    history_best: List[float],
    pop_size: int,
    max_evals: int,
    target_fitness: float,
) -> Tuple[Optional[int], float]:
    """
    Computes two complementary convergence speed metrics:
      1. evals_to_target: approximate evaluations needed to first reach target_fitness
         (None if never reached).
      2. convergence_auc: normalized area under the best-fitness curve relative to the
         initial best fitness (lower = faster convergence).
    """
    arr = np.asarray(history_best, dtype=float)
    evals_to_target: Optional[int] = None
    hits = np.where(arr <= target_fitness)[0]
    if len(hits) > 0:
        first_iter = int(hits[0])
        evals_to_target = min(max_evals, (first_iter + 1) * pop_size)

    denom = max(abs(arr[0]), 1e-12)
    normalized = np.clip(arr / denom, 0.0, 1.0)
    auc = float(np.mean(normalized))
    return evals_to_target, auc


def run_single_instance(
    family: str,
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
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Runs a single optimization instance and returns (summary_record, trajectory_record)."""
    if family == "continuous":
        benchmark = get_benchmark(bench_name)
        bounds = benchmark.get_bounds(dim)
        obj_func = benchmark.func
        target_val = benchmark.global_optimum_val + benchmark.success_threshold
        opt_val = benchmark.global_optimum_val
    elif family == "tsp":
        tsp = get_tsp_benchmark(bench_name)
        bounds = tsp.get_bounds()
        dim = tsp.num_cities
        obj_func = tsp.func
        target_val = tsp.optimal_tour_length * (1.0 + tsp.success_gap_threshold)
        opt_val = tsp.optimal_tour_length
    else:
        raise ValueError(f"Unknown problem family: {family}")

    callbacks = []
    if enable_aim:
        aim_cb = AimTrackerCallback(
            experiment_name=experiment_name,
            hparams={
                "family": family,
                "algo_label": algo_label,
                "benchmark": bench_name,
                "dimension": dim,
                "run_idx": run_idx,
                "seed": seed,
            },
            log_frequency=log_freq,
        )
        callbacks.append(aim_cb)

    cls_name = algo_meta["class"]
    optimizer_cls = OPTIMIZER_CLASSES[cls_name]
    kwargs = algo_meta.get("kwargs", {}).copy()

    optimizer = optimizer_cls(
        objective_func=obj_func,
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

    if family == "continuous":
        is_success = benchmark.is_success(result.best_fitness)
        gap_percent = float(abs(result.best_fitness - opt_val))
    else:
        is_success = tsp.is_success(result.best_fitness)
        gap_percent = float(tsp.relative_gap(result.best_fitness) * 100.0)

    evals_to_target, conv_auc = _compute_convergence_speed(
        result.history_best_fitness,
        pop_size=pop_size,
        max_evals=max_evals,
        target_fitness=target_val,
    )

    record = {
        "family": family,
        "algo_label": algo_label,
        "algo_class": cls_name,
        "benchmark": bench_name,
        "dimension": dim,
        "run_idx": run_idx,
        "seed": seed,
        "best_fitness": float(result.best_fitness),
        "optimal_value": float(opt_val),
        "gap_percent": gap_percent,
        "evaluations": int(result.evaluations),
        "iterations": int(result.iterations),
        "evals_to_target": evals_to_target,
        "convergence_auc": conv_auc,
        "runtime_seconds": float(elapsed),
        "success": bool(is_success),
    }

    # Build compact trajectory record for plotting without requiring Aim
    idx = _downsample_indices(len(result.history_best_fitness), max_points=100)
    traj: Dict[str, Any] = {
        "family": family,
        "algo_label": algo_label,
        "benchmark": bench_name,
        "dimension": dim,
        "run_idx": run_idx,
        "steps": idx.tolist(),
        "best_fitness": [float(result.history_best_fitness[i]) for i in idx],
        "diversity": [float(result.history_diversity[i]) for i in idx],
    }

    extra = result.extra_metrics or {}
    if "history_entropy" in extra and extra["history_entropy"]:
        ent = extra["history_entropy"]
        ent_idx = _downsample_indices(len(ent), max_points=100)
        traj["game_steps"] = (ent_idx + 1).tolist()
        traj["entropy"] = [float(ent[i]) for i in ent_idx]
        traj["leader_proportions"] = [extra["history_leader_proportions"][i] for i in ent_idx]
        if "history_leader_qualities" in extra and extra["history_leader_qualities"]:
            traj["leader_qualities"] = [extra["history_leader_qualities"][i] for i in ent_idx]
        traj["br_passes"] = [int(extra["history_br_passes"][i]) for i in ent_idx]
        traj["strategy_switches"] = [int(extra["history_strategy_switches"][i]) for i in ent_idx]

    if family == "tsp" and result.best_solution is not None:
        traj["best_tour"] = tsp.decode_tour(result.best_solution).tolist()

    return record, traj


def _worker_wrapper(task_args: tuple) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Helper unpacking args for process pool."""
    return run_single_instance(*task_args)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run metaheuristic benchmark experiments.")
    parser.add_argument(
        "--family",
        choices=["continuous", "tsp", "all"],
        default="all",
        help="Problem family to evaluate (default: all)",
    )
    parser.add_argument("--dims", nargs="+", type=int, default=[10, 30], help="Continuous dimensions (e.g. 10 30)")
    parser.add_argument("--functions", nargs="+", type=str, default=None, help="Continuous benchmark functions")
    parser.add_argument("--tsp_instances", nargs="+", type=str, default=None, help="TSPLIB instances (e.g. eil51 berlin52)")
    parser.add_argument("--algos", nargs="+", type=str, default=None, help="Algorithm labels to run")
    parser.add_argument("--runs", type=int, default=30, help="Independent runs per config (default: 30)")
    parser.add_argument("--eval_factor", type=int, default=1000, help="Max evals factor: evals = factor * D")
    parser.add_argument("--pop_size", type=int, default=50, help="Population size NP")
    parser.add_argument("--experiment", type=str, default="full_benchmarks_study", help="Experiment name")
    parser.add_argument("--disable-aim", action="store_true", help="Disable Aim tracking")
    parser.add_argument("--outdir", type=str, default="results", help="Directory to save JSON results")
    parser.add_argument(
        "--n_jobs",
        type=int,
        default=-2,
        help="Parallel workers (-1: all CPUs, -2: all except 1, default: -2)",
    )

    args = parser.parse_args()
    config = ExperimentConfig()

    functions = args.functions or config.functions
    tsp_instances = args.tsp_instances or config.tsp_instances
    num_runs = args.runs
    enable_aim = not args.disable_aim
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    num_workers = resolve_n_jobs(args.n_jobs)

    available_algos = config.algorithms
    selected_algos = args.algos or list(available_algos.keys())

    print(f"=== Starting Experiment Suite: {args.experiment} ===")
    print(f"Family: {args.family}")
    if args.family in ("continuous", "all"):
        print(f"Continuous: dims={args.dims}, functions={functions}")
    if args.family in ("tsp", "all"):
        print(f"TSP instances: {tsp_instances}")
    print(f"Algorithms: {selected_algos}")
    print(f"Runs per setting: {num_runs} | Parallel workers: {num_workers} | Aim: {'Enabled' if enable_aim else 'Disabled'}")

    tasks = []
    if args.family in ("continuous", "all"):
        for d in args.dims:
            max_evals = args.eval_factor * d
            for f_name in functions:
                for algo_lbl in selected_algos:
                    algo_meta = available_algos[algo_lbl]
                    if "continuous" not in algo_meta.get("families", ["continuous", "tsp"]):
                        continue
                    for r in range(1, num_runs + 1):
                        seed = config.base_seed + r
                        tasks.append((
                            "continuous", algo_lbl, algo_meta, f_name, d, r, seed,
                            max_evals, args.pop_size, args.experiment, enable_aim, 10,
                        ))

    if args.family in ("tsp", "all"):
        for tsp_name in tsp_instances:
            tsp_obj = get_tsp_benchmark(tsp_name)
            d = tsp_obj.num_cities
            max_evals = args.eval_factor * d
            for algo_lbl in selected_algos:
                algo_meta = available_algos[algo_lbl]
                if "tsp" not in algo_meta.get("families", ["continuous", "tsp"]):
                    continue
                for r in range(1, num_runs + 1):
                    seed = config.base_seed + r
                    tasks.append((
                        "tsp", algo_lbl, algo_meta, tsp_name, d, r, seed,
                        max_evals, args.pop_size, args.experiment, enable_aim, 10,
                    ))

    total_tasks = len(tasks)
    print(f"Total tasks to execute: {total_tasks}")

    all_records: List[Dict[str, Any]] = []
    all_trajectories: List[Dict[str, Any]] = []
    completed = 0

    if num_workers == 1:
        for task in tasks:
            rec, traj = _worker_wrapper(task)
            all_records.append(rec)
            all_trajectories.append(traj)
            completed += 1
            if completed % 25 == 0 or completed == total_tasks:
                print(f"[{completed}/{total_tasks}] ({rec['family']}, D={rec['dimension']}, {rec['benchmark']}, {rec['algo_label']}, run={rec['run_idx']}) - Best: {rec['best_fitness']:.4e}")
    else:
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            futures = [executor.submit(_worker_wrapper, task) for task in tasks]
            for future in as_completed(futures):
                rec, traj = future.result()
                all_records.append(rec)
                all_trajectories.append(traj)
                completed += 1
                if completed % 25 == 0 or completed == total_tasks:
                    print(f"[{completed}/{total_tasks}] ({rec['family']}, D={rec['dimension']}, {rec['benchmark']}, {rec['algo_label']}, run={rec['run_idx']}) - Best: {rec['best_fitness']:.4e}")

    all_records.sort(key=lambda x: (x["family"], x["dimension"], x["benchmark"], x["algo_label"], x["run_idx"]))
    all_trajectories.sort(key=lambda x: (x["family"], x["dimension"], x["benchmark"], x["algo_label"], x["run_idx"]))

    timestamp = int(time.time())
    out_file = outdir / f"benchmark_results_{timestamp}.json"
    traj_file = outdir / f"trajectories_{timestamp}.json"

    with open(out_file, "w") as f:
        json.dump(all_records, f, indent=2)
    with open(traj_file, "w") as f:
        json.dump(all_trajectories, f)

    print(f"\nExperiment complete!")
    print(f"  Summary records ({len(all_records)}): {out_file}")
    print(f"  Trajectories ({len(all_trajectories)}):   {traj_file}")


if __name__ == "__main__":
    main()
