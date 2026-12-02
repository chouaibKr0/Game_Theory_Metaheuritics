"""
Plot generators for Metaheuristics benchmarking and game-theoretic analysis.

Generates publication-ready figures using matplotlib:
- Convergence curves with shaded standard deviation error bands
- Final fitness distribution boxplots across independent runs
- Population diversity curves over generations
- Game dynamics: follower entropy and leader load distribution over time
"""

from pathlib import Path
from typing import Dict, List, Any, Optional
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt


# Consistent palette & styling
ALGO_COLORS = {
    "DE_rand_1_bin": "#1f77b4",           # Blue
    "DE_best_1_bin": "#ff7f0e",           # Orange
    "DE_current_to_best": "#2ca02c",      # Green
    "HybridDE_alpha_0_2": "#9467bd",      # Purple
    "HybridDE_alpha_0_6": "#d62728",      # Red
    "HybridDE_alpha_1_0": "#8c564b",      # Brown
    "HybridDynamicDE_alpha_0_2": "#e377c2",  # Pink
    "HybridDynamicDE_alpha_0_6": "#17becf",  # Cyan
    "HybridDynamicDE_alpha_1_0": "#bcbd22",  # Olive
    "HybridNicheDynamicDE_alpha_0_2": "#c5b0d5",  # Lavender
    "HybridNicheDynamicDE_alpha_0_6": "#008080",  # Teal
    "HybridNicheDynamicDE_alpha_1_0": "#808000",  # Dark Olive
    "HybridDiscreteDE_alpha_0_6": "#e6550d",      # Burnt Orange
    "HybridDiscreteNicheDynamicDE_alpha_0_6": "#31a354",  # Emerald
    "HybridDiscreteControl_Random_K5": "#525252",  # Slate Gray
    "HybridControl_Random_K5": "#7f7f7f",    # Gray
    "HybridControl_K1": "#1a1a1a",           # Dark Charcoal
}

ALGO_STYLES = {
    "DE_rand_1_bin": "--",
    "DE_best_1_bin": ":",
    "DE_current_to_best": "-.",
    "HybridDE_alpha_0_2": "-",
    "HybridDE_alpha_0_6": "-",
    "HybridDE_alpha_1_0": "-",
    "HybridDynamicDE_alpha_0_2": "-",
    "HybridDynamicDE_alpha_0_6": "-",
    "HybridDynamicDE_alpha_1_0": "-",
    "HybridNicheDynamicDE_alpha_0_2": "-",
    "HybridNicheDynamicDE_alpha_0_6": "-",
    "HybridNicheDynamicDE_alpha_1_0": "-",
    "HybridDiscreteDE_alpha_0_6": "-",
    "HybridDiscreteNicheDynamicDE_alpha_0_6": "-",
    "HybridDiscreteControl_Random_K5": "--",
    "HybridControl_Random_K5": "--",
    "HybridControl_K1": ":",
}


def _setup_figure_style():
    """Sets clean academic plotting styles."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 13,
        "legend.fontsize": 10,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "figure.autolayout": True,
        "grid.alpha": 0.3,
    })


def plot_convergence_curves(
    aggregated_trajectories: Dict[str, Dict[str, Any]],
    dim: int,
    benchmark_name: str,
    output_dir: Path,
) -> Path:
    """
    Plots mean log-fitness convergence curves with shaded std error bands.
    aggregated_trajectories format:
      {
         algo_label: {
             "steps": np.ndarray,
             "mean": np.ndarray,
             "std": np.ndarray,
             "median": np.ndarray,
         }
      }
    """
    _setup_figure_style()
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)

    for algo_lbl, data in sorted(aggregated_trajectories.items()):
        steps = data["steps"]
        mean_vals = np.maximum(data["mean"], 1e-18)  # prevent log(0)
        std_vals = data["std"]

        color = ALGO_COLORS.get(algo_lbl, None)
        linestyle = ALGO_STYLES.get(algo_lbl, "-")

        ax.semilogy(
            steps,
            mean_vals,
            label=algo_lbl.replace("_", " "),
            color=color,
            linestyle=linestyle,
            linewidth=2.0,
        )

        lower_bound = np.maximum(mean_vals - std_vals, 1e-18)
        upper_bound = mean_vals + std_vals
        ax.fill_between(steps, lower_bound, upper_bound, color=color, alpha=0.15)

    ax.set_title(f"Convergence Comparison: {benchmark_name} ({dim}D)")
    ax.set_xlabel("Iteration / Generation")
    ax.set_ylabel("Best Objective Value (Log Scale)")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)

    out_file = output_dir / f"convergence_{dim}D_{benchmark_name}.png"
    fig.savefig(out_file, bbox_inches="tight")
    plt.close(fig)
    return out_file


def plot_final_fitness_boxplots(
    grouped_results: Dict[str, List[float]],
    dim: int,
    benchmark_name: str,
    output_dir: Path,
) -> Path:
    """
    Plots boxplots of final fitness across all independent runs.
    grouped_results: { algo_label: [final_fitness_run1, ...] }
    """
    _setup_figure_style()
    fig, ax = plt.subplots(figsize=(9, 5), dpi=300)

    labels = sorted(list(grouped_results.keys()))
    data_points = [grouped_results[lbl] for lbl in labels]
    clean_labels = [lbl.replace("_", "\n") for lbl in labels]

    bp = ax.boxplot(
        data_points,
        tick_labels=clean_labels,
        patch_artist=True,
        showmeans=True,
        meanline=True,
        medianprops={"color": "black", "linewidth": 1.5},
        meanprops={"color": "blue", "linestyle": "--", "linewidth": 1.5},
    )

    for patch, lbl in zip(bp["boxes"], labels):
        patch.set_facecolor(ALGO_COLORS.get(lbl, "#cccccc"))
        patch.set_alpha(0.6)

    ax.set_yscale("log")
    ax.set_title(f"Final Solution Distribution (30 Runs): {benchmark_name} ({dim}D)")
    ax.set_ylabel("Final Best Objective Value (Log Scale)")
    ax.grid(True, axis="y", linestyle="--", alpha=0.5)

    out_file = output_dir / f"boxplot_{dim}D_{benchmark_name}.png"
    fig.savefig(out_file, bbox_inches="tight")
    plt.close(fig)
    return out_file


def plot_diversity_curves(
    aggregated_diversity: Dict[str, Dict[str, Any]],
    dim: int,
    benchmark_name: str,
    output_dir: Path,
) -> Path:
    """
    Plots mean population diversity over generations.
    """
    _setup_figure_style()
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)

    for algo_lbl, data in sorted(aggregated_diversity.items()):
        steps = data["steps"]
        mean_div = data["mean"]
        color = ALGO_COLORS.get(algo_lbl, None)
        linestyle = ALGO_STYLES.get(algo_lbl, "-")

        ax.plot(
            steps,
            mean_div,
            label=algo_lbl.replace("_", " "),
            color=color,
            linestyle=linestyle,
            linewidth=2.0,
        )

    ax.set_title(f"Population Diversity Evolution: {benchmark_name} ({dim}D)")
    ax.set_xlabel("Iteration / Generation")
    ax.set_ylabel("Mean Euclidean Distance to Centroid")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper right", frameon=True)

    out_file = output_dir / f"diversity_{dim}D_{benchmark_name}.png"
    fig.savefig(out_file, bbox_inches="tight")
    plt.close(fig)
    return out_file


def plot_game_entropy_evolution(
    aggregated_entropy: Dict[str, Dict[str, Any]],
    dim: int,
    benchmark_name: str,
    output_dir: Path,
) -> Path:
    """
    Plots Shannon entropy of follower allocation across leaders over generations.
    Higher entropy indicates balanced follower spreading across leader niches.
    """
    _setup_figure_style()
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)

    for algo_lbl, data in sorted(aggregated_entropy.items()):
        steps = data["steps"]
        mean_entropy = data["mean"]
        std_entropy = data.get("std", np.zeros_like(mean_entropy))
        color = ALGO_COLORS.get(algo_lbl, None)

        ax.plot(
            steps,
            mean_entropy,
            label=algo_lbl.replace("_", " "),
            color=color,
            linewidth=2.0,
        )
        ax.fill_between(
            steps,
            mean_entropy - std_entropy,
            mean_entropy + std_entropy,
            color=color,
            alpha=0.15,
        )

    ax.set_title(f"Follower Distribution Entropy (Leader Niche Coverage): {benchmark_name} ({dim}D)")
    ax.set_xlabel("Iteration / Generation")
    ax.set_ylabel("Shannon Entropy $H(s)$")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="lower right", frameon=True)

    out_file = output_dir / f"entropy_{dim}D_{benchmark_name}.png"
    fig.savefig(out_file, bbox_inches="tight")
    plt.close(fig)
    return out_file


def plot_leader_load_proportions(
    steps: np.ndarray,
    mean_proportions: np.ndarray,
    algo_label: str,
    dim: int,
    benchmark_name: str,
    output_dir: Path,
) -> Path:
    """
    Plots stacked area chart of follower strategy proportions (n_k / N) across
    leaders k = 1..K over generations (Partie F requirement).
    mean_proportions shape: (num_steps, K)
    """
    _setup_figure_style()
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=300)

    num_leaders = mean_proportions.shape[1]
    labels = [f"Leader {k + 1} (rank {k + 1})" for k in range(num_leaders)]
    ax.stackplot(steps, mean_proportions.T, labels=labels, alpha=0.8)

    ax.set_title(f"Follower Strategy Proportions ({algo_label.replace('_', ' ')}): {benchmark_name} ({dim}D)")
    ax.set_xlabel("Iteration / Generation")
    ax.set_ylabel("Follower Proportion $n_k / N$")
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.9)

    out_file = output_dir / f"proportions_{algo_label}_{dim}D_{benchmark_name}.png"
    fig.savefig(out_file, bbox_inches="tight")
    plt.close(fig)
    return out_file


def plot_leader_quality_evolution(
    steps: np.ndarray,
    mean_qualities: np.ndarray,
    algo_label: str,
    dim: int,
    benchmark_name: str,
    output_dir: Path,
) -> Path:
    """
    Plots dynamic EMA leader qualities q_k^(t) over generations for each leader k=1..K.
    mean_qualities shape: (num_steps, K)
    """
    _setup_figure_style()
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=300)

    num_leaders = mean_qualities.shape[1]
    for k in range(num_leaders):
        ax.plot(steps, mean_qualities[:, k], label=f"Leader {k + 1}", linewidth=1.8)

    ax.set_title(f"Dynamic Leader Quality $q_k^{{(t)}}$ ({algo_label.replace('_', ' ')}): {benchmark_name} ({dim}D)")
    ax.set_xlabel("Iteration / Generation")
    ax.set_ylabel("Anchored Dynamic Quality $q_k^{(t)}$")
    y_max = max(1.05, float(np.max(mean_qualities)) * 1.08)
    ax.set_ylim(0.0, y_max)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.9)

    out_file = output_dir / f"qualities_{algo_label}_{dim}D_{benchmark_name}.png"
    fig.savefig(out_file, bbox_inches="tight")
    plt.close(fig)
    return out_file


def plot_tsp_tour(
    coords: np.ndarray,
    tours_by_algo: Dict[str, Dict[str, Any]],
    benchmark_name: str,
    optimal_length: float,
    output_dir: Path,
) -> Path:
    """
    Plots best TSP tours side-by-side for selected algorithms.
    tours_by_algo: { algo_label: {"tour": np.ndarray, "length": float} }
    """
    _setup_figure_style()
    n_algos = len(tours_by_algo)
    fig, axes = plt.subplots(1, n_algos, figsize=(5.5 * n_algos, 5), dpi=300)
    if n_algos == 1:
        axes = [axes]

    for ax, (algo_lbl, info) in zip(axes, sorted(tours_by_algo.items())):
        tour = np.asarray(info["tour"], dtype=int)
        ordered = coords[np.append(tour, tour[0])]
        ax.plot(ordered[:, 0], ordered[:, 1], "-o", markersize=4, linewidth=1.3,
                color=ALGO_COLORS.get(algo_lbl, "#1f77b4"))
        gap = (info["length"] - optimal_length) / optimal_length * 100.0
        ax.set_title(f"{algo_lbl.replace('_', ' ')}\nLength={info['length']:.0f} (Gap={gap:.1f}%)")
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.grid(True, linestyle="--", alpha=0.3)

    fig.suptitle(f"Best TSP Tours on {benchmark_name} (Optimal = {optimal_length:.0f})", fontsize=13)
    out_file = output_dir / f"tsp_tour_{benchmark_name}.png"
    fig.savefig(out_file, bbox_inches="tight")
    plt.close(fig)
    return out_file


def plot_sensitivity_analysis(
    sensitivity_records: List[Dict[str, Any]],
    benchmark_name: str,
    output_dir: Path,
) -> Path:
    """
    Plots 2x2 parameter sensitivity curves (mean +/- std fitness & mean entropy)
    for alpha, num_leaders, f_lead, and max_br_passes on a given benchmark.
    """
    _setup_figure_style()
    params = ["alpha", "num_leaders", "f_lead", "max_br_passes"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), dpi=300)
    axes_flat = axes.ravel()

    for ax, param in zip(axes_flat, params):
        subset = [r for r in sensitivity_records if r["param_name"] == param and r["benchmark"] == benchmark_name]
        if not subset:
            ax.set_visible(False)
            continue

        vals = sorted(list(set(r["param_value"] for r in subset)))
        means = [np.mean([r["best_fitness"] for r in subset if r["param_value"] == v]) for v in vals]
        stds = [np.std([r["best_fitness"] for r in subset if r["param_value"] == v], ddof=1) for v in vals]
        entropies = [np.mean([r["mean_entropy"] for r in subset if r["param_value"] == v]) for v in vals]

        ax.errorbar(vals, means, yerr=stds, marker="o", capsize=4, linewidth=2, color="#d62728", label="Final Fitness")
        ax.set_xlabel(param)
        ax.set_ylabel("Final Best Fitness", color="#d62728")
        ax.tick_params(axis="y", labelcolor="#d62728")
        ax.grid(True, linestyle="--", alpha=0.4)

        ax2 = ax.twinx()
        ax2.plot(vals, entropies, marker="s", linestyle="--", linewidth=1.5, color="#1f77b4", label="Mean Entropy")
        ax2.set_ylabel("Mean Shannon Entropy", color="#1f77b4")
        ax2.tick_params(axis="y", labelcolor="#1f77b4")
        ax.set_title(f"Sensitivity to {param}")

    fig.suptitle(f"Parameter Sensitivity Analysis: {benchmark_name}", fontsize=14)
    out_file = output_dir / f"sensitivity_{benchmark_name}.png"
    fig.savefig(out_file, bbox_inches="tight")
    plt.close(fig)
    return out_file
