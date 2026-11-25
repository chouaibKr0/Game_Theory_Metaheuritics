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
    "DE_rand_1_bin": "#1f77b4",       # Blue
    "DE_best_1_bin": "#ff7f0e",       # Orange
    "DE_current_to_best": "#2ca02c",   # Green
    "HybridDE_alpha_0_2": "#9467bd",   # Purple
    "HybridDE_alpha_0_6": "#d62728",   # Red
    "HybridDE_alpha_1_0": "#8c564b",   # Brown
}

ALGO_STYLES = {
    "DE_rand_1_bin": "--",
    "DE_best_1_bin": ":",
    "DE_current_to_best": "-.",
    "HybridDE_alpha_0_2": "-",
    "HybridDE_alpha_0_6": "-",
    "HybridDE_alpha_1_0": "-",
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
