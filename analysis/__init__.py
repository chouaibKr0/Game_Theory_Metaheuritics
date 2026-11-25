"""Analysis package for statistical tests, visualization, and automated report generation."""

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

__all__ = [
    "compute_summary_statistics",
    "compute_wilcoxon_tests",
    "export_markdown_summary_table",
    "export_latex_table",
    "plot_convergence_curves",
    "plot_final_fitness_boxplots",
    "plot_diversity_curves",
    "plot_game_entropy_evolution",
]
