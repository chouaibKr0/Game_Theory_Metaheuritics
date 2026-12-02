"""
Report & Analysis Orchestrator.

Processes experimental results JSON files (and optional trajectory / sensitivity
JSONs or Aim tracking data) to generate isolated report folders under
reports/<experiment_id>/:
  - Summary statistical tables (Markdown & LaTeX)
  - Pairwise Wilcoxon tests against baselines (+/=/- verdicts with p-values)
  - Final fitness distribution boxplots across 30 runs
  - Convergence curves with std error bands
  - Diversity and game-theoretic follower entropy + strategy proportion figures
  - Best TSP tour visualizations & parameter sensitivity plots
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Any, Optional
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks.tsp_problems import TSP_BENCHMARKS
from analysis.statistical_tests import (
    compute_summary_statistics,
    compute_wilcoxon_tests,
    export_markdown_summary_table,
    export_latex_table,
)
from analysis.plot_generators import (
    plot_convergence_curves,
    plot_final_fitness_boxplots,
    plot_diversity_curves,
    plot_game_entropy_evolution,
    plot_leader_load_proportions,
    plot_leader_quality_evolution,
    plot_tsp_tour,
    plot_sensitivity_analysis,
)

try:
    import aim
    AIM_AVAILABLE = True
except ImportError:
    AIM_AVAILABLE = False


def extract_json_trajectories(traj_path: Path) -> Dict[tuple, Dict[str, Dict[str, Any]]]:
    """
    Aggregates full-run trajectories directly from trajectories_<ts>.json
    across all 30 runs per (dimension, benchmark, algo_label).
    """
    with open(traj_path) as f:
        traj_records = json.load(f)

    grouped = defaultdict(lambda: defaultdict(list))
    for rec in traj_records:
        key = (int(rec["dimension"]), str(rec["benchmark"]))
        grouped[key][rec["algo_label"]].append(rec)

    aggregated: Dict[tuple, Dict[str, Dict[str, Any]]] = defaultdict(lambda: defaultdict(dict))
    for key, algos in grouped.items():
        for algo, runs in algos.items():
            min_len = min(len(r["best_fitness"]) for r in runs)
            steps = np.asarray(runs[0]["steps"][:min_len])
            fit_mat = np.array([r["best_fitness"][:min_len] for r in runs], dtype=float)
            div_mat = np.array([r["diversity"][:min_len] for r in runs], dtype=float)

            aggregated[key][algo]["best_fitness"] = {
                "steps": steps,
                "mean": np.mean(fit_mat, axis=0),
                "std": np.std(fit_mat, axis=0),
            }
            aggregated[key][algo]["diversity"] = {
                "steps": steps,
                "mean": np.mean(div_mat, axis=0),
                "std": np.std(div_mat, axis=0),
            }

            ent_runs = [r for r in runs if "entropy" in r and r["entropy"]]
            if ent_runs:
                min_g = min(len(r["entropy"]) for r in ent_runs)
                g_steps = np.asarray(ent_runs[0]["game_steps"][:min_g])
                ent_mat = np.array([r["entropy"][:min_g] for r in ent_runs], dtype=float)
                prop_mat = np.array([r["leader_proportions"][:min_g] for r in ent_runs], dtype=float)
                aggregated[key][algo]["follower_distribution_entropy"] = {
                    "steps": g_steps,
                    "mean": np.mean(ent_mat, axis=0),
                    "std": np.std(ent_mat, axis=0),
                }
                aggregated[key][algo]["leader_proportions"] = {
                    "steps": g_steps,
                    "mean": np.mean(prop_mat, axis=0),
                }

                qual_runs = [r for r in ent_runs if "leader_qualities" in r and r["leader_qualities"]]
                if qual_runs:
                    min_q = min(len(r["leader_qualities"]) for r in qual_runs)
                    qual_mat = np.array([r["leader_qualities"][:min_q] for r in qual_runs], dtype=float)
                    aggregated[key][algo]["leader_qualities"] = {
                        "steps": np.asarray(qual_runs[0]["game_steps"][:min_q]),
                        "mean": np.mean(qual_mat, axis=0),
                    }

            tsp_runs = [r for r in runs if "best_tour" in r]
            if tsp_runs:
                best_run = min(tsp_runs, key=lambda r: r["best_fitness"][-1])
                aggregated[key][algo]["best_tsp"] = {
                    "tour": best_run["best_tour"],
                    "length": float(best_run["best_fitness"][-1]),
                }

    return aggregated


def extract_aim_trajectories_sampled(
    experiment_name: Optional[str] = None,
    repo_path: str = ".",
    max_runs_per_config: int = 5,
) -> Dict[tuple, Dict[str, Dict[str, Any]]]:
    """Fallback trajectory extraction from AimStack when no trajectories JSON is given."""
    if not AIM_AVAILABLE:
        return {}
    try:
        repo = aim.Repo(repo_path)
    except Exception as e:
        print(f"[Warning] Could not access Aim repo at {repo_path}: {e}")
        return {}

    base_query = f"run.experiment == '{experiment_name}'" if experiment_name else "True"
    metrics_to_query = ["best_fitness", "diversity", "follower_distribution_entropy"]
    aggregated = defaultdict(lambda: defaultdict(dict))

    for m_name in metrics_to_query:
        query = f"{base_query} and metric.name == '{m_name}'"
        try:
            metric_seqs = repo.query_metrics(query)
        except Exception:
            continue

        grouped_series = defaultdict(lambda: defaultdict(list))
        run_counts = defaultdict(int)

        for m in metric_seqs.iter():
            hparams = m.run.get("hparams")
            if not hparams:
                continue
            algo = hparams.get("algo_label") or hparams.get("algorithm")
            dim = hparams.get("dimension")
            bench = hparams.get("benchmark")
            if not (algo and dim and bench):
                continue

            key = (int(dim), str(bench))
            config_id = (key, algo)
            if run_counts[config_id] >= max_runs_per_config:
                continue

            try:
                df = m.dataframe()
                if df is not None and not df.empty:
                    grouped_series[key][algo].append((df["step"].values, df["value"].values))
                    run_counts[config_id] += 1
            except Exception:
                continue

        for key, algos in grouped_series.items():
            for algo, series_list in algos.items():
                min_len = min(len(v) for _, v in series_list)
                if min_len == 0:
                    continue
                steps = series_list[0][0][:min_len]
                vals_matrix = np.array([v[:min_len] for _, v in series_list])
                aggregated[key][algo][m_name] = {
                    "steps": steps,
                    "mean": np.mean(vals_matrix, axis=0),
                    "std": np.std(vals_matrix, axis=0),
                }

    return aggregated


def export_wilcoxon_markdown(wilcoxon_results: List[Dict[str, Any]]) -> str:
    """Exports clean Wilcoxon Markdown table."""
    lines = [
        "| Dim | Benchmark | Baseline | Target Algorithm | Baseline Mean | Target Mean | p-value | Verdict |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :---: |",
    ]
    for w in sorted(wilcoxon_results, key=lambda x: (x["dimension"], x["benchmark"], x["baseline"], x["target"])):
        lines.append(
            f"| {w['dimension']} | {w['benchmark']} | {w['baseline']} | {w['target']} | "
            f"{w['base_mean']:.2e} | {w['target_mean']:.2e} | {w['p_value']:.2e} | **{w['verdict']}** |"
        )
    return "\n".join(lines)


def export_wilcoxon_latex(wilcoxon_results: List[Dict[str, Any]]) -> str:
    """Exports clean Wilcoxon LaTeX table."""
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{llllcccc}",
        r"\hline",
        r"Dim & Benchmark & Baseline & Target & Base Mean & Target Mean & $p$-value & Verdict \\",
        r"\hline",
    ]
    for w in sorted(wilcoxon_results, key=lambda x: (x["dimension"], x["benchmark"], x["baseline"], x["target"])):
        base_esc = w["baseline"].replace("_", r"\_")
        target_esc = w["target"].replace("_", r"\_")
        lines.append(
            f"{w['dimension']} & {w['benchmark']} & {base_esc} & {target_esc} & "
            f"{w['base_mean']:.2e} & {w['target_mean']:.2e} & {w['p_value']:.2e} & {w['verdict']} \\\\"
        )
    lines.extend([
        r"\hline",
        r"\end{tabular}",
        r"\caption{Wilcoxon signed-rank test results against baselines (+: target better, =: equivalent, -: worse).}",
        r"\label{tab:wilcoxon_tests}",
        r"\end{table}",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate experiment-isolated reports, tables and figures.")
    parser.add_argument("--results", type=str, required=True, help="Path to raw JSON results file")
    parser.add_argument("--trajectories", type=str, default=None, help="Path to trajectories_*.json file")
    parser.add_argument("--sensitivity", type=str, default=None, help="Path to sensitivity_results_*.json file")
    parser.add_argument("--experiment", type=str, default=None, help="Experiment name")
    parser.add_argument(
        "--baselines",
        nargs="+",
        default=["DE_rand_1_bin", "DE_current_to_best"],
        help="Baseline algorithm names for Wilcoxon tests",
    )
    parser.add_argument("--outdir", type=str, default="reports", help="Root directory for reports")
    parser.add_argument("--skip-trajectories", action="store_true", help="Skip trajectory plotting")

    args = parser.parse_args()

    results_path = Path(args.results)
    if not results_path.exists():
        raise FileNotFoundError(f"Results file not found: {results_path}")

    stem = results_path.stem
    report_name = f"{args.experiment}_{stem}" if args.experiment else stem
    target_dir = Path(args.outdir) / report_name

    tables_dir = target_dir / "tables"
    boxplots_dir = target_dir / "boxplots"
    convergence_dir = target_dir / "convergence"
    diversity_dir = target_dir / "diversity"
    game_dir = target_dir / "game_dynamics"
    tsp_dir = target_dir / "tsp_tours"
    sens_dir = target_dir / "sensitivity"

    for d in (tables_dir, boxplots_dir, convergence_dir, diversity_dir, game_dir, tsp_dir, sens_dir):
        d.mkdir(parents=True, exist_ok=True)

    print(f"=== Generating Analysis Report in Isolated Directory ===")
    print(f"Target Directory: {target_dir.resolve()}\n")

    with open(results_path) as f:
        data = json.load(f)

    summary = compute_summary_statistics(data)
    with open(tables_dir / "summary_statistics.md", "w") as f:
        f.write(export_markdown_summary_table(summary))
    with open(tables_dir / "summary_statistics.tex", "w") as f:
        f.write(export_latex_table(summary))

    all_algos = sorted(list(set(r["algo_label"] for r in data)))
    wilcoxon_records = []
    for base in args.baselines:
        targets = [a for a in all_algos if a != base and not a.startswith("DE_")]
        if not targets:
            targets = [a for a in all_algos if a != base]
        wilcoxon_records.extend(compute_wilcoxon_tests(summary, baseline_algo=base, target_algos=targets))

    with open(tables_dir / "wilcoxon_tests.md", "w") as f:
        f.write(export_wilcoxon_markdown(wilcoxon_records))
    with open(tables_dir / "wilcoxon_tests.tex", "w") as f:
        f.write(export_wilcoxon_latex(wilcoxon_records))

    cases = sorted(list(set((r["dimension"], r["benchmark"]) for r in data)))
    for dim, bench in cases:
        grouped_box = defaultdict(list)
        for r in data:
            if r["dimension"] == dim and r["benchmark"] == bench:
                grouped_box[r["algo_label"]].append(r["best_fitness"])
        plot_final_fitness_boxplots(grouped_box, dim, bench, boxplots_dir)

    if not args.skip_trajectories:
        trajectories = {}
        if args.trajectories and Path(args.trajectories).exists():
            print(f"Loading full trajectories from {args.trajectories}...")
            trajectories = extract_json_trajectories(Path(args.trajectories))
        elif AIM_AVAILABLE:
            print("Extracting trajectory curves from AimStack...")
            trajectories = extract_aim_trajectories_sampled(experiment_name=args.experiment, max_runs_per_config=5)

        for (dim, bench), algo_dict in trajectories.items():
            conv_data = {a: m["best_fitness"] for a, m in algo_dict.items() if "best_fitness" in m}
            if conv_data:
                plot_convergence_curves(conv_data, dim, bench, convergence_dir)

            div_data = {a: m["diversity"] for a, m in algo_dict.items() if "diversity" in m}
            if div_data:
                plot_diversity_curves(div_data, dim, bench, diversity_dir)

            entropy_data = {a: m["follower_distribution_entropy"] for a, m in algo_dict.items() if "follower_distribution_entropy" in m}
            if entropy_data:
                plot_game_entropy_evolution(entropy_data, dim, bench, game_dir)

            for a, m in algo_dict.items():
                if "leader_proportions" in m:
                    plot_leader_load_proportions(
                        m["leader_proportions"]["steps"],
                        m["leader_proportions"]["mean"],
                        a, dim, bench, game_dir,
                    )
                if "leader_qualities" in m:
                    plot_leader_quality_evolution(
                        m["leader_qualities"]["steps"],
                        m["leader_qualities"]["mean"],
                        a, dim, bench, game_dir,
                    )

            if bench in TSP_BENCHMARKS:
                tsp_plot_algos = {
                    "DE_rand_1_bin",
                    "HybridDE_alpha_0_6",
                    "HybridDynamicDE_alpha_0_6",
                    "HybridNicheDynamicDE_alpha_0_6",
                    "HybridDiscreteDE_alpha_0_6",
                    "HybridDiscreteNicheDynamicDE_alpha_0_6",
                }
                tours_to_plot = {
                    a: m["best_tsp"]
                    for a, m in algo_dict.items()
                    if "best_tsp" in m and a in tsp_plot_algos
                }
                if tours_to_plot:
                    tsp_inst = TSP_BENCHMARKS[bench]
                    plot_tsp_tour(tsp_inst.coords, tours_to_plot, bench, tsp_inst.optimal_tour_length, tsp_dir)

    if args.sensitivity and Path(args.sensitivity).exists():
        print(f"Generating sensitivity plots from {args.sensitivity}...")
        with open(args.sensitivity) as f:
            sens_data = json.load(f)
        for bench in sorted(list(set(r["benchmark"] for r in sens_data))):
            plot_sensitivity_analysis(sens_data, bench, sens_dir)

    print("\n=== Analysis & Plot Generation Complete! ===")
    print(f"Report root: {target_dir}")


if __name__ == "__main__":
    main()
