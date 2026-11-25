import json
from analysis.statistical_tests import (
    compute_summary_statistics,
    compute_wilcoxon_tests,
    export_markdown_summary_table,
    export_latex_table
)

# 1. Load results
with open("results/benchmark_results_1795541525.json") as f:
    data = json.load(f)

# 2. Compute mean, std, median, success rate
summary = compute_summary_statistics(data)

# 3. Print Markdown table
print(export_markdown_summary_table(summary))

# 4. Perform Wilcoxon signed-rank tests against baseline
wilcoxon = compute_wilcoxon_tests(
    summary,
    baseline_algo="DE_rand_1_bin",
    target_algos=["HybridDE_alpha_0_6", "HybridDE_alpha_1_0"]
)

for w in wilcoxon:
    print(f"{w['dimension']}D {w['benchmark']}: {w['target']} vs {w['baseline']} -> Verdict: {w['verdict']} (p={w['p_value']:.4e})")

# 5. Export LaTeX table for paper
with open("results/results_table.tex", "w") as f:
    f.write(export_latex_table(summary))