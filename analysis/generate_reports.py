"""
Report & Analysis Orchestrator.

Processes experimental results JSON files and Aim tracking data to generate:
- Isolated report folders per experiment (under reports/<experiment_id>/)
- Summary statistical tables (Markdown & LaTeX)
- Pairwise Wilcoxon tests against baselines (+/=/- verdicts with p-values)
- Final fitness distribution boxplots across 30 runs
- Convergence curves with std error bands
- Diversity and game-theoretic follower entropy evolution figures
"""

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Any, Optional
import numpy as np

# Ensure root directory in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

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
)

try:
    import aim
    AIM_AVAILABLE = True
except ImportError:
    AIM_AVAILABLE = False


def extract_aim_trajectories_sampled(
    experiment_name: Optional[str] = None,
    repo_path: str = ".",
    max_runs_per_config: int = 5,
) -> Dict[tuple, Dict[str, Dict[str, Any]]]:
    """
    Extracts trajectory curves (best_fitness, diversity, follower_distribution_entropy)
    from AimStack using query_metrics with sampled runs per configuration for fast plotting.
    """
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
                    steps = df["step"].values
                    vals = df["value"].values
                    grouped_series[key][algo].append((steps, vals))
                    run_counts[config_id] += 1
            except Exception:
                continue

        # Aggregate for this metric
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


def main():
    parser = argparse.ArgumentParser(description="Generate experiment-isolated reports, tables and figures.")
    parser.add_argument("--results", type=str, required=True, help="Path to raw JSON results file")
    parser.add_argument("--experiment", type=str, default=None, help="Aim experiment name (optional, defaults to results tag)")
    parser.add_argument(
        "--baselines",
        nargs="+",
        default=["DE_rand_1_bin", "DE_current_to_best"],
        help="Baseline algorithm names to compare against in Wilcoxon tests",
    )
    parser.add_argument("--outdir", type=str, default="reports", help="Root directory for reports (default: reports)")
    parser.add_argument("--skip-trajectories", action="store_true", help="Skip Aim trajectory extraction")

    args = parser.parse_args()

    results_path = Path(args.results)
    if not results_path.exists():
        raise FileNotFoundError(f"Results file not found: {results_path}")

    # Determine isolated report directory name based on results filename / experiment
    stem = results_path.stem  # e.g., benchmark_results_1795541525
    report_name = f"{args.experiment}_{stem}" if args.experiment else stem
    target_dir = Path(args.outdir) / report_name

    # Create isolated subdirectories
    tables_dir = target_dir / "tables"
    boxplots_dir = target_dir / "boxplots"
    convergence_dir = target_dir / "convergence"
    diversity_dir = target_dir / "diversity"
    game_dir = target_dir / "game_dynamics"

    for d in (tables_dir, boxplots_dir, convergence_dir, diversity_dir, game_dir):
        d.mkdir(parents=True, exist_ok=True)

    print(f"=== Generating Analysis Report in Isolated Directory ===")
    print(f"Target Directory: {target_dir.resolve()}\n")

    # 1. Load results JSON
    with open(results_path) as f:
        data = json.load(f)

    # 2. Compute Summary Statistics
    summary = compute_summary_statistics(data)

    # Write Markdown & LaTeX summary tables
    md_summary = export_markdown_summary_table(summary)
    tex_summary = export_latex_table(summary)

    with open(tables_dir / "summary_statistics.md", "w") as f:
        f.write(md_summary)
    with open(tables_dir / "summary_statistics.tex", "w") as f:
        f.write(tex_summary)

    # 3. Compute Wilcoxon Tests
    all_algos = sorted(list(set(r["algo_label"] for r in data)))
    wilcoxon_records = []

    for base in args.baselines:
        targets = [a for a in all_algos if a != base and not a.startswith("DE_")]
        if not targets:
            targets = [a for a in all_algos if a != base]
        w_tests = compute_wilcoxon_tests(summary, baseline_algo=base, target_algos=targets)
        wilcoxon_records.extend(w_tests)

    md_wilcoxon = export_wilcoxon_markdown(wilcoxon_records)
    tex_wilcoxon = export_wilcoxon_latex(wilcoxon_records)

    with open(tables_dir / "wilcoxon_tests.md", "w") as f:
        f.write(md_wilcoxon)
    with open(tables_dir / "wilcoxon_tests.tex", "w") as f:
        f.write(tex_wilcoxon)

    # 4. Generate Final Fitness Boxplots
    cases = sorted(list(set((r["dimension"], r["benchmark"]) for r in data)))
    for dim, bench in cases:
        grouped_box = defaultdict(list)
        for r in data:
            if r["dimension"] == dim and r["benchmark"] == bench:
                grouped_box[r["algo_label"]].append(r["best_fitness"])
        plot_final_fitness_boxplots(grouped_box, dim, bench, boxplots_dir)

    # 5. Extract Aim trajectories (if enabled)
    if not args.skip_trajectories and AIM_AVAILABLE:
        print("Extracting trajectory curves from AimStack...")
        aim_trajectories = extract_aim_trajectories_sampled(
            experiment_name=args.experiment,
            max_runs_per_config=5,
        )
        if aim_trajectories:
            for (dim, bench), algo_dict in aim_trajectories.items():
                conv_data = {a: m["best_fitness"] for a, m in algo_dict.items() if "best_fitness" in m}
                if conv_data:
                    plot_convergence_curves(conv_data, dim, bench, convergence_dir)

                div_data = {a: m["diversity"] for a, m in algo_dict.items() if "diversity" in m}
                if div_data:
                    plot_diversity_curves(div_data, dim, bench, diversity_dir)

                entropy_data = {a: m["follower_distribution_entropy"] for a, m in algo_dict.items() if "follower_distribution_entropy" in m}
                if entropy_data:
                    plot_game_entropy_evolution(entropy_data, dim, bench, game_dir)

    print("\n=== Analysis & Plot Generation Complete! ===")
    print(f"Tables:      {tables_dir}")
    print(f"Boxplots:    {boxplots_dir}")
    print(f"Convergence: {convergence_dir}")
    print(f"Diversity:   {diversity_dir}")
    print(f"Game Dynamics: {game_dir}")


if __name__ == "__main__":
    main()
