"""
Statistical analysis tools for Metaheuristic benchmarks.

Computes:
- Summary tables (Best, Worst, Mean, Median, Std, Success Rate, Average Runtime)
- Pairwise Wilcoxon signed-rank / rank-sum tests with p-values and significance symbols (+, =, -)
- Exports formatted Markdown and LaTeX tables ready for academic paper insertion.
"""

from typing import Dict, Any, List, Optional
import numpy as np
from scipy import stats
import json


def compute_summary_statistics(results: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """
    Groups run records by (dimension, benchmark, algo_label) and computes descriptive statistics.
    """
    grouped = {}
    for r in results:
        key = (r["dimension"], r["benchmark"], r["algo_label"])
        if key not in grouped:
            grouped[key] = {
                "fitness": [],
                "evaluations": [],
                "runtime": [],
                "success": [],
                "auc": [],
                "evals_to_target": [],
            }
        grouped[key]["fitness"].append(r["best_fitness"])
        grouped[key]["evaluations"].append(r["evaluations"])
        grouped[key]["runtime"].append(r["runtime_seconds"])
        grouped[key]["success"].append(r["success"])
        if "convergence_auc" in r and r["convergence_auc"] is not None:
            grouped[key]["auc"].append(r["convergence_auc"])
        if "evals_to_target" in r and r["evals_to_target"] is not None:
            grouped[key]["evals_to_target"].append(r["evals_to_target"])

    stats_summary = {}
    for key, data in grouped.items():
        fits = np.array(data["fitness"])
        evals_hit = data["evals_to_target"]
        stats_summary[key] = {
            "count": len(fits),
            "best": float(np.min(fits)),
            "worst": float(np.max(fits)),
            "mean": float(np.mean(fits)),
            "median": float(np.median(fits)),
            "std": float(np.std(fits, ddof=1)) if len(fits) > 1 else 0.0,
            "success_rate": float(np.mean(data["success"])),
            "avg_evals": float(np.mean(data["evaluations"])),
            "avg_conv_auc": float(np.mean(data["auc"])) if data["auc"] else float("nan"),
            "avg_evals_to_target": float(np.mean(evals_hit)) if evals_hit else None,
            "avg_runtime": float(np.mean(data["runtime"])),
            "raw_fitness": fits,
        }

    return stats_summary


def compute_wilcoxon_tests(
    stats_summary: Dict[Any, Dict[str, Any]],
    baseline_algo: str,
    target_algos: List[str],
    alpha: float = 0.05,
) -> List[Dict[str, Any]]:
    """
    Performs Wilcoxon signed-rank test comparing target algorithms against a baseline.
    Uses signed-rank sum directionality (W+ vs W-) and rank-biserial correlation r_rb:
      '+': target is significantly better than baseline (p < alpha and W+ > W-)
      '-': target is significantly worse than baseline (p < alpha and W+ < W-)
      '=': no statistically significant difference (p >= alpha)
    """
    # Extract available dimensions and benchmarks
    keys = list(stats_summary.keys())
    cases = sorted(list(set((k[0], k[1]) for k in keys)))

    test_results = []

    for dim, bench in cases:
        base_key = (dim, bench, baseline_algo)
        if base_key not in stats_summary:
            continue
        base_data = stats_summary[base_key]["raw_fitness"]

        for target in target_algos:
            target_key = (dim, bench, target)
            if target_key not in stats_summary:
                continue
            target_data = stats_summary[target_key]["raw_fitness"]

            # Paired test if equal length, otherwise Mann-Whitney U
            if len(base_data) == len(target_data):
                d = base_data - target_data  # positive => target < base (target better)
                d_nz = d[d != 0]
                if len(d_nz) == 0:
                    p_val = 1.0
                    stat = 0.0
                    r_rb = 0.0
                else:
                    ranks = stats.rankdata(np.abs(d_nz))
                    w_plus = float(np.sum(ranks[d_nz > 0]))
                    w_minus = float(np.sum(ranks[d_nz < 0]))
                    total_rank = len(d_nz) * (len(d_nz) + 1) / 2.0
                    r_rb = (w_plus - w_minus) / total_rank
                    try:
                        res = stats.wilcoxon(target_data, base_data)
                        stat = float(res.statistic)
                        p_val = float(res.pvalue)
                    except Exception:
                        p_val = 1.0
                        stat = 0.0
            else:
                res = stats.mannwhitneyu(target_data, base_data)
                stat = float(res.statistic)
                p_val = float(res.pvalue)
                n_prod = len(target_data) * len(base_data)
                r_rb = (n_prod - 2.0 * stat) / n_prod if n_prod > 0 else 0.0

            target_mean = stats_summary[target_key]["mean"]
            base_mean = stats_summary[base_key]["mean"]

            if p_val < alpha:
                if r_rb > 0:
                    sign = "+"
                elif r_rb < 0:
                    sign = "-"
                else:
                    sign = "="
            else:
                sign = "="

            test_results.append({
                "dimension": dim,
                "benchmark": bench,
                "baseline": baseline_algo,
                "target": target,
                "target_mean": target_mean,
                "target_std": stats_summary[target_key]["std"],
                "target_median": stats_summary[target_key]["median"],
                "base_mean": base_mean,
                "base_std": stats_summary[base_key]["std"],
                "base_median": stats_summary[base_key]["median"],
                "p_value": p_val,
                "statistic": stat,
                "r_rb": r_rb,
                "verdict": sign,
            })

    return test_results


def export_markdown_summary_table(stats_summary: Dict[Any, Dict[str, Any]]) -> str:
    """Generates a clean Markdown table comparing all algorithms."""
    lines = [
        "| Dim | Benchmark | Algorithm | Best | Mean ± Std | Median | Success Rate | Conv. AUC | Avg Runtime (s) |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for (dim, bench, algo), s in sorted(stats_summary.items(), key=lambda x: (x[0][0], x[0][1], x[0][2])):
        auc_str = f"{s['avg_conv_auc']:.3f}" if not np.isnan(s.get("avg_conv_auc", float("nan"))) else "N/A"
        lines.append(
            f"| {dim} | {bench} | {algo} | {s['best']:.2e} | "
            f"{s['mean']:.2e} ± {s['std']:.2e} | {s['median']:.2e} | "
            f"{s['success_rate']*100:.1f}% | {auc_str} | {s['avg_runtime']:.3f} |"
        )
    return "\n".join(lines)


def export_latex_table(stats_summary: Dict[Any, Dict[str, Any]]) -> str:
    """Exports LaTeX tabular snippet ready for the final report."""
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lllcccc}",
        r"\hline",
        r"Dim & Benchmark & Algorithm & Best & Mean $\pm$ Std & Median & Succ. (\%) \\",
        r"\hline",
    ]
    for (dim, bench, algo), s in sorted(stats_summary.items(), key=lambda x: (x[0][0], x[0][1], x[0][2])):
        algo_escaped = algo.replace("_", r"\_")
        lines.append(
            f"{dim} & {bench} & {algo_escaped} & {s['best']:.2e} & "
            f"{s['mean']:.2e} $\\pm$ {s['std']:.2e} & {s['median']:.2e} & "
            f"{s['success_rate']*100:.1f} \\\\"
        )
    lines.extend([
        r"\hline",
        r"\end{tabular}",
        r"\caption{Experimental benchmark results (30 independent runs).}",
        r"\label{tab:benchmark_results}",
        r"\end{table}",
    ])
    return "\n".join(lines)
