"""
Reproducible Wilke-style figure generator for the HybridDE technical report.
Reads directly from the repository's ground-truth JSON result files in ../results/.
"""

from collections import defaultdict
from pathlib import Path
import json
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUT = Path(__file__).resolve().parent

# Colorblind-safe Okabe-Ito palette (Wilke, Ch. 19)
OKABE_ITO = {
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "orange": "#E69F00",
    "skyblue": "#56B4E9",
    "yellow": "#F0E442",
    "black": "#1A1A1A",
    "gray": "#7F7F7F",
}

ALGO_STYLE = {
    "DE_rand_1_bin":       {"label": "DE/rand/1/bin",        "color": OKABE_ITO["gray"],      "ls": ":",  "marker": "o"},
    "DE_best_1_bin":       {"label": "DE/best/1/bin",        "color": OKABE_ITO["orange"],    "ls": "-.", "marker": "^"},
    "DE_current_to_best":  {"label": "DE/current-to-best/1", "color": OKABE_ITO["blue"],      "ls": "-",  "marker": "s"},
    "HybridDE_alpha_0_2":  {"label": "HybridDE (α=0.2)",     "color": OKABE_ITO["green"],     "ls": "-",  "marker": "o"},
    "HybridDE_alpha_0_6":  {"label": "HybridDE Static (α=0.6)", "color": OKABE_ITO["vermilion"], "ls": "-", "marker": "D"},
    "HybridDE_alpha_1_0":  {"label": "HybridDE (α=1.0)",     "color": "#8C3F00",               "ls": "--", "marker": "P"},
    "HybridDynamicDE_alpha_0_6": {"label": "HybridDE Dynamic (α=0.6)", "color": OKABE_ITO["purple"], "ls": "--", "marker": "v"},
    "HybridControl_Random_K5":   {"label": "Control Rand K=5", "color": OKABE_ITO["gray"],    "ls": "--", "marker": "x"},
    "HybridControl_K1":          {"label": "Control K=1",      "color": OKABE_ITO["skyblue"], "ls": ":",  "marker": "d"},
}


def set_wilke_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.9,
        "grid.color": "#DCDCDC",
        "grid.linestyle": "-",
        "grid.linewidth": 0.6,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
    })


def load_grouped(path: Path):
    with open(path) as f:
        data = json.load(f)
    g = defaultdict(list)
    for r in data:
        g[(r["dimension"], r["benchmark"], r["algo_label"])].append(r)
    return g


def holm_bonferroni(pvals):
    m = len(pvals)
    idx = np.argsort(pvals)
    adj = np.empty(m)
    prev = 0.0
    for rank, i in enumerate(idx):
        val = min(1.0, (m - rank) * pvals[i])
        val = max(val, prev)
        adj[i] = val
        prev = val
    return adj


def wilcoxon_rrb(target, base):
    d = base - target
    d_nz = d[d != 0]
    n = len(d_nz)
    if n == 0:
        return 1.0, 0.0
    p = float(stats.wilcoxon(target, base).pvalue)
    ranks = stats.rankdata(np.abs(d_nz))
    w_plus = float(np.sum(ranks[d_nz > 0]))
    w_minus = float(np.sum(ranks[d_nz < 0]))
    r_rb = (w_plus - w_minus) / (n * (n + 1) / 2.0)
    return p, r_rb


# ---------------------------------------------------------------------------
# Figure 2: Dimensional Scaling (10D -> 30D -> 50D -> 100D)
# ---------------------------------------------------------------------------
def make_fig2(g10_30, g50, g100):
    set_wilke_style()
    dims = [10, 30, 50, 100]
    sources = {10: g10_30, 30: g10_30, 50: g50, 100: g100}

    algos = [
        "DE_rand_1_bin",
        "DE_best_1_bin",
        "DE_current_to_best",
        "HybridDE_alpha_0_2",
        "HybridDE_alpha_0_6",
        "HybridDynamicDE_alpha_0_6",
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5))
    x = np.arange(len(dims))
    dim_labels = [f"{d}D" for d in dims]

    # Panel A: Ackley median
    ax = axes[0]
    for a in algos:
        st = ALGO_STYLE[a]
        meds = [np.median([r["best_fitness"] for r in sources[d][(d, "Ackley", a)]]) for d in dims]
        ax.semilogy(x, meds, color=st["color"], ls=st["ls"], marker=st["marker"], lw=2.0, ms=6, label=st["label"])
    ax.axhline(1e-4, color="#666666", ls=":", lw=1.0)
    ax.text(0.05, 1.35e-4, "Success threshold (1e-4)", fontsize=8, color="#555555")
    med_ctb_100 = np.median([r["best_fitness"] for r in g100[(100, "Ackley", "DE_current_to_best")]])
    med_hyb_100 = np.median([r["best_fitness"] for r in g100[(100, "Ackley", "HybridDE_alpha_0_6")]])
    ax.annotate(
        f"Greedy DE collapses at D≥50\n(100D median: {med_ctb_100:.2f})",
        xy=(3, med_ctb_100), xytext=(1.15, 0.25),
        fontsize=8.2, color=OKABE_ITO["blue"],
        bbox=dict(boxstyle="round,pad=0.25", fc="#F0F6FA", ec=OKABE_ITO["blue"], lw=0.8),
        arrowprops=dict(arrowstyle="->", color=OKABE_ITO["blue"], lw=1.0),
    )
    ax.annotate(
        f"Hybrids stay ~{med_hyb_100:.1e}\n(19,700× lower at 100D)",
        xy=(3, med_hyb_100), xytext=(0.65, 2.5e-6),
        fontsize=8.2, color=OKABE_ITO["vermilion"],
        bbox=dict(boxstyle="round,pad=0.25", fc="#FDF3EE", ec=OKABE_ITO["vermilion"], lw=0.8),
        arrowprops=dict(arrowstyle="->", color=OKABE_ITO["vermilion"], lw=1.0),
    )
    ax.set_title("A. Ackley Dimensional Crossover")
    ax.set_xticks(x, dim_labels)
    ax.set_xlabel("Problem Dimension D")
    ax.set_ylabel("Median Final Fitness (Log Scale)")
    ax.grid(True, which="major", axis="y")

    # Panel B: Griewank Success Rate
    ax = axes[1]
    for a in algos:
        if a == "DE_rand_1_bin":
            continue
        st = ALGO_STYLE[a]
        srs = [100.0 * np.mean([r["success"] for r in sources[d][(d, "Griewank", a)]]) for d in dims]
        ax.plot(x, srs, color=st["color"], ls=st["ls"], marker=st["marker"], lw=2.0, ms=6, label=st["label"])
    sr_a02_100 = 100.0 * np.mean([r["success"] for r in g100[(100, "Griewank", "HybridDE_alpha_0_2")]])
    sr_ctb_100 = 100.0 * np.mean([r["success"] for r in g100[(100, "Griewank", "DE_current_to_best")]])
    ax.annotate(
        f"{sr_a02_100:.1f}% at 100D (α=0.2)\nvs. {sr_ctb_100:.1f}% baseline",
        xy=(3, sr_a02_100), xytext=(1.05, 18),
        fontsize=8.2, color=OKABE_ITO["green"],
        bbox=dict(boxstyle="round,pad=0.25", fc="#EFF9F5", ec=OKABE_ITO["green"], lw=0.8),
        arrowprops=dict(arrowstyle="->", color=OKABE_ITO["green"], lw=1.0),
    )
    ax.set_title("B. Griewank Reliability Scaling")
    ax.set_xticks(x, dim_labels)
    ax.set_ylim(-5, 108)
    ax.set_xlabel("Problem Dimension D")
    ax.set_ylabel("Success Rate (% runs ≤ 1e-4)")
    ax.grid(True, axis="y")

    # Panel C: Rosenbrock Mean Error / D
    ax = axes[2]
    for a in algos:
        if a == "DE_rand_1_bin":
            continue
        st = ALGO_STYLE[a]
        errs = [np.mean([r["best_fitness"] for r in sources[d][(d, "Rosenbrock", a)]]) / d for d in dims]
        ax.plot(x, errs, color=st["color"], ls=st["ls"], marker=st["marker"], lw=2.0, ms=6, label=st["label"])
    ax.annotate(
        "Crossover between\n30D and 50D",
        xy=(1.45, 0.78), xytext=(1.35, 0.22),
        fontsize=8.2, color="#333333",
        arrowprops=dict(arrowstyle="->", color="#444444", lw=1.0),
    )
    ax.set_title("C. Rosenbrock Valley Scaling (Error/D)")
    ax.set_xticks(x, dim_labels)
    ax.set_ylim(0, 2.25)
    ax.set_xlabel("Problem Dimension D")
    ax.set_ylabel("Mean Rosenbrock Error / D")
    ax.grid(True, axis="y")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.93), ncol=3, frameon=False)
    fig.suptitle(
        "Dimensional Scaling (10D → 30D → 50D → 100D): Congestion-Regulated Niching Overcomes High-D Trapping",
        fontsize=12.5, fontweight="bold", y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.83])
    fig.savefig(OUT / "fig2_dimensional_scaling_10d_100d.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: Complete 100D Benchmark Distributions
# ---------------------------------------------------------------------------
def make_fig3(g100):
    set_wilke_style()
    algos = [
        ("DE_best_1_bin", "DE/best", OKABE_ITO["orange"]),
        ("DE_current_to_best", "DE/ctb", OKABE_ITO["blue"]),
        ("DE_rand_1_bin", "DE/rand", OKABE_ITO["gray"]),
        ("HybridDE_alpha_0_6", "Hyb.Stat", OKABE_ITO["vermilion"]),
        ("HybridDynamicDE_alpha_0_6", "Hyb.Dyn", OKABE_ITO["purple"]),
    ]
    panels = [
        ("Ackley", "A. 100D Ackley\n(Hybrids ~19,700× lower)", True),
        ("Griewank", "B. 100D Griewank\n(90–96.7% vs 53.3% SR)", True),
        ("Rosenbrock", "C. 100D Rosenbrock\n(Medians 94–95 vs 183)", True),
        ("Rastrigin", "D. 100D Rastrigin\n(Honest loss vs DE/ctb & DE/best)", False),
        ("Sphere", "E. 100D Sphere\n(Slower local precision)", True),
    ]

    fig, axes = plt.subplots(1, 5, figsize=(15.0, 4.3))
    rng = np.random.default_rng(42)

    for ax, (bench, title, logy) in zip(axes, panels):
        for i, (akey, short, col) in enumerate(algos):
            vals = np.array([r["best_fitness"] for r in g100[(100, bench, akey)]])
            q25, med, q75 = np.percentile(vals, [25, 50, 75])
            jit = rng.uniform(-0.16, 0.16, size=len(vals))
            ax.scatter(np.full_like(vals, i) + jit, vals, color=col, alpha=0.45, s=18, edgecolors="none", zorder=2)
            ax.plot([i, i], [q25, q75], color=col, lw=4.5, alpha=0.45, solid_capstyle="round", zorder=3)
            ax.plot([i - 0.25, i + 0.25], [med, med], color="#111111", lw=2.2, zorder=4)

        if logy:
            ax.set_yscale("log")
        else:
            ax.set_ylim(0, 1080)
        ax.set_title(title, fontsize=10.5)
        ax.set_xticks(range(len(algos)), [a[1] for a in algos], rotation=30, ha="right")
        ax.grid(True, axis="y", which="major")

    axes[0].set_ylabel("Final Best Fitness f(x*) across 30 Runs")
    fig.suptitle(
        "Complete 100D Benchmark Distributions (30 Runs, 100,000 Evals): High-D Gains vs. Separable/Unimodal Trade-Offs",
        fontsize=12.5, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    fig.savefig(OUT / "fig3_100d_complete_distributions.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 5: Effect Size & Sign Audit
# ---------------------------------------------------------------------------
def make_fig5(g30_abl, g50_abl):
    set_wilke_style()
    cases = [
        (30, "Ackley", g30_abl, "30D Ackley"),
        (30, "Rosenbrock", g30_abl, "30D Rosenbrock"),
        (50, "Ackley", g50_abl, "50D Ackley"),
        (50, "Rosenbrock", g50_abl, "50D Rosenbrock"),
    ]
    panelA_targets = [
        ("HybridDE_alpha_0_6", "HybridDE Static (α=0.6, K=5)", OKABE_ITO["vermilion"]),
        ("HybridDynamicDE_alpha_0_6", "HybridDE Dynamic (α=0.6, β=0.2)", OKABE_ITO["purple"]),
        ("HybridControl_Random_K5", "Control Rand K=5 (No Game)", OKABE_ITO["gray"]),
        ("HybridControl_K1", "Control K=1 (Single Leader)", OKABE_ITO["skyblue"]),
    ]
    panelB_targets = [
        ("HybridDE_alpha_0_6", OKABE_ITO["vermilion"]),
        ("HybridDynamicDE_alpha_0_6", OKABE_ITO["purple"]),
    ]

    # Compute 7-unique-pair Holm adjustments per case
    holm_lookup = {}
    for dim, bench, g, _ in cases:
        pairs = [
            ("DE_current_to_best", "HybridControl_Random_K5"),
            ("HybridControl_K1", "HybridControl_Random_K5"),
            ("HybridDE_alpha_0_6", "HybridControl_Random_K5"),
            ("HybridDynamicDE_alpha_0_6", "HybridControl_Random_K5"),
            ("HybridControl_K1", "DE_current_to_best"),
            ("HybridDE_alpha_0_6", "DE_current_to_best"),
            ("HybridDynamicDE_alpha_0_6", "DE_current_to_best"),
        ]
        pvals, rrbs = [], []
        for t, b in pairs:
            tf = np.array([r["best_fitness"] for r in g[(dim, bench, t)]])
            bf = np.array([r["best_fitness"] for r in g[(dim, bench, b)]])
            p, rrb = wilcoxon_rrb(tf, bf)
            pvals.append(p)
            rrbs.append(rrb)
        padjs = holm_bonferroni(pvals)
        for (t, b), rrb, pa in zip(pairs, rrbs, padjs):
            holm_lookup[(dim, bench, t, b)] = (rrb, pa)
        # Mirror Rand_K5 vs DE_ctb
        rrb_cr, pa_cr = holm_lookup[(dim, bench, "DE_current_to_best", "HybridControl_Random_K5")]
        holm_lookup[(dim, bench, "HybridControl_Random_K5", "DE_current_to_best")] = (-rrb_cr, pa_cr)

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0), sharey=True)
    y_centers = np.arange(len(cases))[::-1]

    for ax in axes:
        ax.axvspan(-1.12, 0.0, color="#FDECEC", alpha=0.45, zorder=0)
        ax.axvspan(0.0, 1.12, color="#ECF7EE", alpha=0.45, zorder=0)
        ax.axvline(0.0, color="#333333", ls="--", lw=1.1, zorder=1)
        ax.set_xlim(-1.12, 1.12)
        ax.set_xlabel("Rank-Biserial Correlation $r_{rb}$ (← Baseline Better | Target Better →)")
        ax.grid(True, axis="x")

    # Panel A
    ax = axes[0]
    offsets_a = [0.24, 0.08, -0.08, -0.24]
    for ci, (dim, bench, _, lbl) in enumerate(cases):
        yc = y_centers[ci]
        for (t, _, col), off in zip(panelA_targets, offsets_a):
            rrb, pa = holm_lookup[(dim, bench, t, "DE_current_to_best")]
            y = yc + off
            ax.plot([0, rrb], [y, y], color=col, lw=1.8, zorder=2)
            sig = pa < 0.05
            ax.scatter(
                [rrb], [y],
                facecolor=col if sig else "white",
                edgecolor=col, s=62, lw=1.8, zorder=3,
            )
    ax.annotate(
        "Naive mean-sign script flagged '+'\n(true rank-sum $r_{rb} = -0.63$)",
        xy=(-0.626, y_centers[0] + 0.24), xytext=(-1.05, y_centers[0] - 0.55),
        fontsize=8.2, color="#8B0000",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#B22222", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#B22222", lw=1.1),
    )
    ax.set_yticks(y_centers, [c[3] for c in cases], fontweight="bold")
    ax.set_title("A. Target vs. Fair Baseline (DE/current-to-best/1)")

    # Panel B
    ax = axes[1]
    offsets_b = [0.12, -0.12]
    for ci, (dim, bench, _, lbl) in enumerate(cases):
        yc = y_centers[ci]
        for (t, col), off in zip(panelB_targets, offsets_b):
            rrb, pa = holm_lookup[(dim, bench, t, "HybridControl_Random_K5")]
            y = yc + off
            ax.plot([0, rrb], [y, y], color=col, lw=2.0, zorder=2)
            sig = pa < 0.05
            ax.scatter(
                [rrb], [y],
                facecolor=col if sig else "white",
                edgecolor=col, s=68, lw=1.9, zorder=3,
            )
            tag = f"{rrb:+.2f}*" if sig else f"{rrb:+.2f} (n.s.)"
            dx = 0.05 if rrb >= 0 else -0.05
            ha = "left" if rrb >= 0 else "right"
            ax.text(rrb + dx, y, tag, va="center", ha=ha, fontsize=8.8, color="#222222")
    ax.set_title("B. Target vs. No-Game Control (Random K=5)")

    legend_handles = [
        Line2D([0], [0], color=col, marker="o", ms=7, lw=1.8, label=lbl)
        for _, lbl, col in panelA_targets
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.93), ncol=4, frameon=False)
    fig.suptitle(
        "Nonparametric Effect Sizes (Paired Wilcoxon $r_{rb}$): Filled = Holm–Bonferroni $p_{\\mathrm{adj}} < 0.05$, Hollow = Non-Significant",
        fontsize=11.8, fontweight="bold", y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.87])
    fig.savefig(OUT / "fig5_effect_size_and_sign_audit.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 6: OFAT Parameter Sensitivity
# ---------------------------------------------------------------------------
def make_fig6():
    set_wilke_style()
    with open(RESULTS / "sensitivity_results_1795798147.json") as f:
        s_stat = json.load(f)
    with open(RESULTS / "sensitivity_results_1795812536.json") as f:
        s_dyn = json.load(f)

    def agg(records, bench, pname):
        vals = sorted(set(r["param_value"] for r in records if r["benchmark"] == bench and r["param_name"] == pname))
        meds, q25s, q75s, ents = [], [], [], []
        for v in vals:
            sub = [r for r in records if r["benchmark"] == bench and r["param_name"] == pname and r["param_value"] == v]
            fits = [r["best_fitness"] for r in sub]
            meds.append(np.median(fits))
            q25s.append(np.percentile(fits, 25))
            q75s.append(np.percentile(fits, 75))
            ents.append(np.mean([r["mean_entropy"] for r in sub]))
        return np.array(vals), np.array(meds), np.array(q25s), np.array(q75s), np.array(ents)

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.8), sharex="col")

    # Col 0: alpha on 10D Rastrigin
    x_s, m_s, q25_s, q75_s, e_s = agg(s_stat, "Rastrigin", "alpha")
    x_d, m_d, q25_d, q75_d, e_d = agg(s_dyn, "Rastrigin", "alpha")
    axes[0, 0].plot(x_s, m_s, color=OKABE_ITO["vermilion"], marker="o", lw=2.1, label="Static HybridDE")
    axes[0, 0].fill_between(x_s, q25_s, q75_s, color=OKABE_ITO["vermilion"], alpha=0.18)
    axes[0, 0].plot(x_d, m_d, color=OKABE_ITO["purple"], marker="s", ls="--", lw=2.0, label="Dynamic HybridDE")
    axes[0, 0].fill_between(x_d, q25_d, q75_d, color=OKABE_ITO["purple"], alpha=0.14)
    axes[0, 0].set_title("A. Congestion Penalty α (10D Rastrigin)")
    axes[0, 0].set_ylabel("Median Best Fitness (±IQR)")
    axes[0, 0].set_ylim(20, 42)
    axes[0, 0].legend(loc="lower right", frameon=False)
    axes[0, 0].grid(True, axis="y")

    axes[1, 0].plot(x_s, e_s, color=OKABE_ITO["vermilion"], marker="o", lw=2.1)
    axes[1, 0].plot(x_d, e_d, color=OKABE_ITO["purple"], marker="s", ls="--", lw=2.0)
    axes[1, 0].axhline(np.log(5), color="#555555", ls=":", lw=1.0)
    axes[1, 0].text(1.38, np.log(5) + 0.04, "Max ln(5)=1.61", fontsize=8.3, color="#444444")
    axes[1, 0].set_ylabel("Mean Shannon Entropy H (nats)")
    axes[1, 0].set_xlabel("Congestion Sensitivity α")
    axes[1, 0].set_ylim(-0.06, 1.78)
    axes[1, 0].grid(True, axis="y")

    # Col 1: F_lead on TSP eil51
    x_s, m_s, q25_s, q75_s, e_s = agg(s_stat, "eil51", "f_lead")
    x_d, m_d, q25_d, q75_d, e_d = agg(s_dyn, "eil51", "f_lead")
    axes[0, 1].plot(x_s, m_s, color=OKABE_ITO["vermilion"], marker="o", lw=2.1)
    axes[0, 1].fill_between(x_s, q25_s, q75_s, color=OKABE_ITO["vermilion"], alpha=0.18)
    axes[0, 1].plot(x_d, m_d, color=OKABE_ITO["purple"], marker="s", ls="--", lw=2.0)
    axes[0, 1].fill_between(x_d, q25_d, q75_d, color=OKABE_ITO["purple"], alpha=0.14)
    axes[0, 1].axhline(672, color=OKABE_ITO["blue"], ls="-.", lw=1.2)
    axes[0, 1].text(0.21, 640, "DE/curr-to-best median (672)", fontsize=8.3, color=OKABE_ITO["blue"])
    axes[0, 1].set_title("B. Leader Step $F_{\\mathrm{lead}}$ (TSP eil51)")
    axes[0, 1].set_ylabel("Median Tour Length (±IQR)")
    axes[0, 1].set_ylim(540, 1080)
    axes[0, 1].grid(True, axis="y")

    axes[1, 1].plot(x_s, e_s, color=OKABE_ITO["vermilion"], marker="o", lw=2.1)
    axes[1, 1].plot(x_d, e_d, color=OKABE_ITO["purple"], marker="s", ls="--", lw=2.0)
    axes[1, 1].set_xlabel("Leader Attraction Factor $F_{\\mathrm{lead}}$")
    axes[1, 1].set_ylim(-0.06, 1.78)
    axes[1, 1].grid(True, axis="y")

    # Col 2: Dynamic EMA beta
    xb_r, mb_r, _, _, eb_r = agg(s_dyn, "Rastrigin", "ema_beta")
    xb_e, mb_e, _, _, eb_e = agg(s_dyn, "eil51", "ema_beta")
    axes[0, 2].plot(xb_r, mb_r / mb_r.min(), color=OKABE_ITO["green"], marker="o", lw=2.1, label="10D Rastrigin (rel. to min)")
    axes[0, 2].plot(xb_e, mb_e / mb_e.min(), color=OKABE_ITO["orange"], marker="D", ls="--", lw=2.0, label="TSP eil51 (rel. to min)")
    axes[0, 2].set_title("C. Dynamic EMA Decay β (Dynamic Variant)")
    axes[0, 2].set_ylabel("Relative Median Fitness (1.0 = Best)")
    axes[0, 2].set_ylim(0.95, 1.18)
    axes[0, 2].legend(loc="upper left", frameon=False)
    axes[0, 2].grid(True, axis="y")

    axes[1, 2].plot(xb_r, eb_r, color=OKABE_ITO["green"], marker="o", lw=2.1)
    axes[1, 2].plot(xb_e, eb_e, color=OKABE_ITO["orange"], marker="D", ls="--", lw=2.0)
    axes[1, 2].axvline(0.2, color="#444444", ls=":", lw=1.1)
    axes[1, 2].text(0.22, 1.32, "Default β=0.20\n(entropy collapsed on TSP)", fontsize=8.3, color="#333333")
    axes[1, 2].set_xlabel("EMA Smoothing Rate β")
    axes[1, 2].set_ylim(-0.06, 1.78)
    axes[1, 2].grid(True, axis="y")

    fig.suptitle(
        "OFAT Sensitivity Decoupling: Congestion α Governs Entropy Without Moving Fitness, While $F_{\\mathrm{lead}}$ Drives Performance",
        fontsize=12.0, fontweight="bold", y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(OUT / "fig6_sensitivity_static_vs_dynamic.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 7 (NEW Part F): Mean Convergence Curves Over Evaluations
# ---------------------------------------------------------------------------
def make_fig7_convergence():
    set_wilke_style()
    with open(RESULTS / "trajectories_1795811522.json") as f:
        t10_30_tsp = json.load(f)
    with open(RESULTS / "trajectories_1795815607.json") as f:
        t50 = json.load(f)
    with open(RESULTS / "trajectories_1795891750.json") as f:
        t100 = json.load(f)

    def get_traj(data, dim, bench, algo):
        runs = [r for r in data if r["dimension"] == dim and r["benchmark"] == bench and r["algo_label"] == algo]
        ml = min(len(r["best_fitness"]) for r in runs)
        # Normalized evaluation progress 0..100%
        prog = np.linspace(0, 100, ml)
        mat = np.array([r["best_fitness"][:ml] for r in runs], dtype=float)
        mean = np.mean(mat, axis=0)
        se = np.std(mat, axis=0, ddof=1) / np.sqrt(mat.shape[0])
        med = np.median(mat, axis=0)
        return prog, mean, se, med

    panels = [
        (t50, 50, "Ackley", "A. 50D Ackley (50k Evals)", True, ["DE_rand_1_bin", "DE_best_1_bin", "DE_current_to_best", "HybridDE_alpha_0_6", "HybridDynamicDE_alpha_0_6"]),
        (t100, 100, "Ackley", "B. 100D Ackley (100k Evals)", True, ["DE_rand_1_bin", "DE_best_1_bin", "DE_current_to_best", "HybridDE_alpha_0_6", "HybridDynamicDE_alpha_0_6"]),
        (t50, 50, "Rosenbrock", "C. 50D Rosenbrock (50k Evals)", True, ["DE_rand_1_bin", "DE_best_1_bin", "DE_current_to_best", "HybridDE_alpha_0_6", "HybridDynamicDE_alpha_0_6"]),
        (t10_30_tsp, 51, "eil51", "D. TSP eil51 (51k Evals)", False, ["DE_rand_1_bin", "DE_best_1_bin", "DE_current_to_best", "HybridDE_alpha_0_6", "HybridDynamicDE_alpha_0_6"]),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 7.6), sharex=True)
    axes_flat = axes.ravel()

    for ax, (data, dim, bench, title, logy, algos) in zip(axes_flat, panels):
        for a in algos:
            st = ALGO_STYLE[a]
            prog, mean, se, med = get_traj(data, dim, bench, a)
            ax.plot(prog, mean, color=st["color"], ls=st["ls"], lw=2.0, label=st["label"])
            lo = np.maximum(mean - se, 1e-12) if logy else (mean - se)
            hi = mean + se
            ax.fill_between(prog, lo, hi, color=st["color"], alpha=0.14)
        if bench == "eil51":
            ax.axhline(426, color="#333333", ls=":", lw=1.1)
            ax.text(2, 460, "TSPLIB Optimum (426)", fontsize=8.3, color="#333333")
            ax.set_ylim(400, 1800)
        if logy:
            ax.set_yscale("log")
        ax.set_title(title)
        ax.grid(True, which="major", axis="y")

    axes[0, 0].set_ylabel("Mean Best Fitness ± SE (Log Scale)")
    axes[1, 0].set_ylabel("Mean Best Fitness ± SE (Log Scale)")
    axes[1, 0].set_xlabel("Evaluation Budget Consumed (%)")
    axes[1, 1].set_xlabel("Evaluation Budget Consumed (%)")
    axes[0, 1].set_ylabel("Mean Best Fitness ± SE (Log Scale)")
    axes[1, 1].set_ylabel("Mean Tour Length ± SE")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=5, frameon=False)
    fig.suptitle(
        "Mean Convergence Trajectories Across 30 Runs (Part F Requirement): High-D Escapes vs. Combinatorial Lag",
        fontsize=12.5, fontweight="bold", y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(OUT / "fig7_convergence_curves.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 8 (NEW Part F): Strategy Proportions & Entropy Over Generations
# ---------------------------------------------------------------------------
def make_fig8_game_dynamics():
    set_wilke_style()
    with open(RESULTS / "trajectories_1795811522.json") as f:
        t10_30_tsp = json.load(f)
    with open(RESULTS / "trajectories_1795815607.json") as f:
        t50 = json.load(f)

    cases = [
        (t50, 50, "Ackley", "50D Ackley"),
        (t50, 50, "Rastrigin", "50D Rastrigin"),
        (t10_30_tsp, 51, "eil51", "TSP eil51"),
    ]
    leader_cols = [
        OKABE_ITO["blue"],
        OKABE_ITO["skyblue"],
        OKABE_ITO["green"],
        OKABE_ITO["orange"],
        OKABE_ITO["vermilion"],
    ]

    fig, axes = plt.subplots(3, 3, figsize=(13.8, 8.8), sharex=True)

    for col_idx, (data, dim, bench, cname) in enumerate(cases):
        stat_runs = [r for r in data if r["dimension"] == dim and r["benchmark"] == bench and r["algo_label"] == "HybridDE_alpha_0_6"]
        dyn_runs = [r for r in data if r["dimension"] == dim and r["benchmark"] == bench and r["algo_label"] == "HybridDynamicDE_alpha_0_6"]

        # Row 0: Static proportions (30-run mean = exact equilibrium)
        ax0 = axes[0, col_idx]
        ml_s = min(len(r["leader_proportions"]) for r in stat_runs)
        prog_s = np.linspace(0, 100, ml_s)
        props_s = np.mean([r["leader_proportions"][:ml_s] for r in stat_runs], axis=0) * 100.0
        ax0.stackplot(prog_s, props_s.T, colors=leader_cols, alpha=0.88, labels=[f"$L_{k+1}$" for k in range(5)])
        ax0.set_ylim(0, 100)
        ax0.set_title(f"{cname}\nStatic HybridDE (α=0.6) — Exact PNE")

        # Row 1: Dynamic proportions (representative run #1 to expose individual-run stampede, without averaging out)
        ax1 = axes[1, col_idx]
        r0 = dyn_runs[0]
        prog_d0 = np.linspace(0, 100, len(r0["leader_proportions"]))
        props_d0 = np.array(r0["leader_proportions"]) * 100.0
        ax1.stackplot(prog_d0, props_d0.T, colors=leader_cols, alpha=0.88)
        ax1.set_ylim(0, 100)
        ax1.set_title("Dynamic HybridDE (Run 1 Proportions)")

        # Row 2: 30-run Mean Shannon Entropy H(t) (±IQR)
        ax2 = axes[2, col_idx]
        ent_s = np.array([r["entropy"][:ml_s] for r in stat_runs])
        ml_d = min(len(r["entropy"]) for r in dyn_runs)
        prog_d = np.linspace(0, 100, ml_d)
        ent_d = np.array([r["entropy"][:ml_d] for r in dyn_runs])

        ax2.axhline(np.log(5), color="#666666", ls=":", lw=1.0, label="Uniform max ln(5)=1.61")
        ax2.plot(prog_s, np.mean(ent_s, axis=0), color=OKABE_ITO["vermilion"], lw=2.2, label="Static HybridDE (α=0.6)")
        med_d = np.mean(ent_d, axis=0)
        q25_d = np.percentile(ent_d, 25, axis=0)
        q75_d = np.percentile(ent_d, 75, axis=0)
        ax2.plot(prog_d, med_d, color=OKABE_ITO["purple"], lw=2.2, ls="-", label="Dynamic HybridDE (mean & IQR)")
        ax2.fill_between(prog_d, q25_d, q75_d, color=OKABE_ITO["purple"], alpha=0.18)
        ax2.set_ylim(-0.08, 1.75)
        ax2.set_xlabel("Evaluation Budget Consumed (%)")
        ax2.set_title("Shannon Entropy H(t) (30 Runs)")
        ax2.grid(True, axis="y")

    axes[0, 0].set_ylabel("Static Follower Share (%)")
    axes[1, 0].set_ylabel("Dynamic Follower Share (%)")
    axes[2, 0].set_ylabel("Entropy H (nats)")

    h_top, l_top = axes[0, 0].get_legend_handles_labels()
    h_bot, l_bot = axes[2, 0].get_legend_handles_labels()
    fig.legend(h_top + h_bot, l_top + l_bot, loc="upper center", bbox_to_anchor=(0.5, 0.95), ncol=4, frameon=False)
    fig.suptitle(
        "Evolution of Strategy Proportions & Follower Entropy Over Generations: Static Equilibrium vs. Dynamic Stampede",
        fontsize=12.2, fontweight="bold", y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(OUT / "fig8_game_dynamics_over_time.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 9 (Recreated Fig. 7): Complete Cost-Benefit Audit (All 23 Cases)
# ---------------------------------------------------------------------------
def make_fig9_cost_benefit(g10_30, g50, g100):
    set_wilke_style()
    points = []

    datasets = [
        ("10D Cont.", g10_30, [10], ["Ackley", "Griewank", "Rastrigin", "Rosenbrock", "Sphere"], OKABE_ITO["blue"], "o"),
        ("30D Cont.", g10_30, [30], ["Ackley", "Griewank", "Rastrigin", "Rosenbrock", "Sphere"], OKABE_ITO["orange"], "s"),
        ("50D Cont.", g50,    [50], ["Ackley", "Griewank", "Rastrigin", "Rosenbrock", "Sphere"], OKABE_ITO["green"], "^"),
        ("100D Cont.", g100,  [100], ["Ackley", "Griewank", "Rastrigin", "Rosenbrock", "Sphere"], OKABE_ITO["vermilion"], "*"),
        ("TSP",       g10_30, [51, 52, 70], ["eil51", "berlin52", "st70"], OKABE_ITO["purple"], "D"),
    ]

    for fam, g, dims, benches, col, mk in datasets:
        for d in dims:
            for b in benches:
                if (d, b, "HybridDE_alpha_0_6") not in g:
                    continue
                hyb = g[(d, b, "HybridDE_alpha_0_6")]
                ctb = g[(d, b, "DE_current_to_best")]
                t_hyb = np.mean([r["runtime_seconds"] for r in hyb])
                t_ctb = np.mean([r["runtime_seconds"] for r in ctb])
                oh = (t_hyb / t_ctb - 1.0) * 100.0
                m_hyb = np.median([r["best_fitness"] for r in hyb])
                m_ctb = np.median([r["best_fitness"] for r in ctb])
                log_ratio = np.log10(m_hyb / m_ctb)
                lbl = f"{d}D {b}" if fam != "TSP" else f"TSP {b}"
                points.append((fam, lbl, oh, log_ratio, col, mk))

    fig, ax = plt.subplots(figsize=(12.2, 6.4))
    ax.axhspan(0, 8.6, color="#FDECEC", alpha=0.35, zorder=0)
    ax.axhspan(-8.6, 0, color="#ECF7EE", alpha=0.35, zorder=0)
    ax.axhline(0, color="#333333", ls="--", lw=1.1, zorder=1)
    ax.axvline(65, color="#888888", ls=":", lw=1.0, zorder=1)

    plotted_fams = set()
    for fam, lbl, oh, lr, col, mk in points:
        sz = 135 if mk == "*" else 72
        ax.scatter(
            [oh], [lr], color=col, marker=mk, s=sz,
            edgecolors="#222222", linewidths=0.7, zorder=3,
            label=fam if fam not in plotted_fams else None,
        )
        plotted_fams.add(fam)

    # Carefully placed non-overlapping direct annotations (exact xy -> xytext)
    label_pos = {
        "30D Rastrigin":  (26.4, 1.35, "left"),
        "30D Rosenbrock": (33.5, 0.85, "right"),
        "10D Rastrigin":  (38.0, -1.15, "right"),
        "TSP eil51":      (36.0, -2.05, "right"),
        "TSP st70":       (42.5, -2.75, "center"),
        "TSP berlin52":   (38.5, 1.80, "right"),
        "10D Griewank":   (57.5, 0.90, "left"),
        "10D Rosenbrock": (57.5, 1.70, "left"),
        "10D Ackley":     (53.0, 2.55, "left"),
        "10D Sphere":     (38.0, 4.35, "right"),
        "30D Ackley":     (58.5, 3.65, "left"),
        "30D Sphere":     (58.5, 6.45, "left"),
        "50D Griewank":   (44.5, 7.15, "right"),
        "50D Sphere":     (64.0, 7.60, "left"),
        "50D Rastrigin":  (59.0, 0.25, "left"),
        "50D Rosenbrock": (58.5, -0.85, "left"),
        "30D Griewank":   (44.0, -2.15, "right"),
        "50D Ackley":     (36.0, -3.55, "right"),
        "100D Sphere":    (95.3, 4.75, "center"),
        "100D Griewank":  (91.5, 3.25, "left"),
        "100D Rastrigin": (85.0, 0.95, "left"),
        "100D Rosenbrock":(105.0, -1.05, "center"),
        "100D Ackley":    (69.0, -4.35, "right"),
    }
    display_text = {
        "50D Griewank": "50D Griewank\n(med; SR 87% vs 53%)",
        "100D Griewank": "100D Griewank\n(med; SR 90% vs 53%)",
    }
    for fam, lbl, oh, lr, col, mk in points:
        tx, ty, ha = label_pos[lbl]
        txt = display_text.get(lbl, lbl)
        ax.annotate(
            txt, xy=(oh, lr), xytext=(tx, ty),
            ha=ha, va="center", fontsize=7.8, color="#222222",
            arrowprops=dict(arrowstyle="-", color="#888888", lw=0.65, shrinkA=1, shrinkB=3),
            zorder=4,
        )

    ax.text(113, 7.7, "Baseline Better\n(Unimodal Sphere, D≤30, TSP, Rastrigin)", ha="right", va="top", fontsize=9.2, fontweight="bold", color="#8B0000")
    ax.text(113, -7.7, "HybridDE Better\n(High-D Non-Separable: 50D/100D Ackley, Griewank, Rosenbrock)", ha="right", va="bottom", fontsize=9.2, fontweight="bold", color="#006644")
    ax.text(44, 8.2, "10D–50D & TSP (+26% to +63%)", ha="center", fontsize=8.6, color="#555555")
    ax.text(90, 8.2, "100D (+73% to +108%)", ha="center", fontsize=8.6, color="#555555")

    ax.set_xlim(22, 116)
    ax.set_ylim(-8.6, 8.6)
    ax.set_xlabel("Wall-Clock Runtime Overhead of Static HybridDE (α=0.6) vs. DE/current-to-best/1 (%)")
    ax.set_ylabel("$\\log_{10}$ (Median HybridDE / Median DE/current-to-best/1)\n(Negative = Hybrid Better | Positive = Baseline Better)")
    ax.set_title(
        "Complete Cost–Benefit Audit Across All 23 Benchmarks (10D–100D Continuous + TSP)",
        fontsize=12.2, fontweight="bold", pad=12,
    )
    ax.legend(title="Problem Family", loc="upper left", frameon=True, framealpha=0.92, edgecolor="#CCCCCC")
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(OUT / "fig9_cost_benefit_audit.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    g10_30 = load_grouped(RESULTS / "benchmark_results_1795811522.json")
    g50 = load_grouped(RESULTS / "benchmark_results_1795815607.json")
    g100 = load_grouped(RESULTS / "benchmark_results_1795891750.json")
    g30_abl = load_grouped(RESULTS / "benchmark_results_1795886692.json")
    g50_abl = load_grouped(RESULTS / "benchmark_results_1795891476.json")

    make_fig2(g10_30, g50, g100)
    make_fig3(g100)
    make_fig5(g30_abl, g50_abl)
    make_fig6()
    make_fig7_convergence()
    make_fig8_game_dynamics()
    make_fig9_cost_benefit(g10_30, g50, g100)
    print("Successfully generated all 7 updated/new figures in", OUT)
