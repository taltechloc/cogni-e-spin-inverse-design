"""Figures for the worked example and the parameter-recovery study.

Usage (after worked_example.py and recovery_study.py):
    python paper/extension/make_figures.py
Writes PDF and PNG files to paper/extension/figures/.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
RES, FIG = HERE / "results", HERE / "figures"
ROOT = HERE.parents[1]

BLUE, ORANGE = "#257de0", "#f47230"          # categorical slots 1 and 2
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e3e3e3"
Z90 = 1.645

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "font.family": "DejaVu Sans", "pdf.fonttype": 42,
})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def worked_example():
    df = pd.read_csv(RES / "worked_example.csv")
    dev = pd.read_csv(ROOT / "data" / "dev.csv")
    axes_spec = [("distance", "Tip-collector\ndistance (cm)"), ("voltage", "Voltage (kV)"),
                 ("flow_rate", "Flow rate (mL/h)")]
    orig = df[df.method.str.startswith("single")]
    rec = df[~df.method.str.startswith("single")].reset_index(drop=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw={"width_ratios": [1.5, 1]})
    # Panel a: parallel coordinates of the free parameters
    xs = np.arange(len(axes_spec))
    for x, (col, label) in zip(xs, axes_spec):
        ax1.axvline(x, color=GRID, lw=1, zorder=0)
        lo, hi = dev[col].min(), dev[col].max()
        ax1.text(x, -0.1, f"{lo:g}", ha="center", va="top", color=MUTED, fontsize=7)
        ax1.text(x, 1.1, f"{hi:g}", ha="center", va="bottom", color=MUTED, fontsize=7)

    def norm(row):
        return [(row[c] - dev[c].min()) / (dev[c].max() - dev[c].min()) for c, _ in axes_spec]

    for i, row in rec.iterrows():
        ax1.plot(xs, norm(row), color=BLUE, lw=1.6, marker="o", ms=4.5, alpha=0.9,
                 label="Cogni-e-SpinID recipe set (5 recipes)" if i == 0 else None, zorder=2)
    for _, row in orig.iterrows():
        ax1.plot(xs, norm(row), color=ORANGE, lw=2.0, marker="s", ms=5, ls="--",
                 label="single PSO answer (original workflow)", zorder=3)
    ax1.set_xticks(xs, [lab for _, lab in axes_spec])
    ax1.set_yticks([])
    ax1.spines["left"].set_visible(False)
    ax1.set_ylim(-0.25, 1.25)
    ax1.set_xlim(-0.25, xs[-1] + 0.25)
    ax1.set_title("a  Recipes for 250 nm at 10 wt% (fixed)", loc="left")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2, frameon=False)

    # Panel b: predicted diameter with 90 % interval
    labels = [f"R{i + 1}" for i in range(len(rec))] + ["PSO"]
    y = np.arange(len(labels))[::-1]
    ax2.axvline(250, color=MUTED, lw=1, ls=":", zorder=0)
    ax2.text(250, y[0] + 0.7, "target 250 nm", ha="center", fontsize=7, color=MUTED)
    ax2.errorbar(rec.predicted, y[:-1], xerr=Z90 * rec.predicted_std, fmt="o", color=BLUE, ms=5, lw=1.4,
                 capsize=2.5)
    ax2.plot(orig.predicted, [y[-1]], "s", color=ORANGE, ms=5.5)
    ax2.text(252, y[-1], "single model:\nno uncertainty estimate", va="center", ha="left",
             fontsize=6.5, color=MUTED)
    ax2.set_yticks(y, labels)
    ax2.set_xlabel("Predicted diameter (nm), 90% interval")
    ax2.set_ylim(-0.7, len(labels) - 0.1)
    ax2.grid(axis="x", color=GRID, lw=0.6)
    ax2.set_title("b  Predicted outcome", loc="left")
    fig.tight_layout()
    save(fig, "fig_worked_example")


def recovery():
    s = pd.read_csv(RES / "recovery_summary.csv")
    base = pd.read_csv(RES / "recovery_baselines.csv").mean()
    s = s[s.optimizer != "RANDOM_RECIPES"]
    order = s[s.objective == "SURROGATE"].sort_values("abs_error_mean").optimizer.tolist()
    names = {"PSO": "PSO", "DE": "DE", "BO": "BO", "GRID_SEARCH": "Grid search", "GA": "GA",
             "RANDOM_SEARCH": "Random search", "SA": "SA"}
    per = pd.read_csv(RES / "recovery_per_sample.csv")

    def ci(opt, obj, col):
        v = per[(per.optimizer == opt) & (per.objective == obj)][col].to_numpy(float)
        rng = np.random.default_rng(0)
        m = rng.choice(v, size=(5000, len(v))).mean(axis=1)
        return np.percentile(m, [2.5, 97.5])

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), sharey=True)
    panels = [("abs_error", "a  Prediction error of\nbest recipe (nm)", []),
              ("d_min", "b  Nearest of 5 recipes to\nexperimental settings",
               [(base["random5"], "5 random\nrecipes"), (base["lookup5"], "5 closest\npast runs")]),
              ("data_distance", "c  Best recipe to nearest\ntraining point", [])]
    y = np.arange(len(order))[::-1]
    labels = {"SURROGATE": "squared error, single model", "ROBUST": "robust objective, 20-model ensemble"}
    for ax, (col, title, refs) in zip(axes, panels):
        for obj, color, marker, dy in (("SURROGATE", ORANGE, "s", 0.13), ("ROBUST", BLUE, "o", -0.13)):
            sub = s[s.objective == obj].set_index("optimizer").loc[order]
            means = sub[f"{col}_mean"].to_numpy()
            cis = np.array([ci(o, obj, col) for o in order])
            ax.errorbar(means, y + dy, xerr=[means - cis[:, 0], cis[:, 1] - means], fmt=marker, color=color, ms=4.5,
                        lw=1.1, capsize=0, label=labels[obj])
        low = min(v for v, _ in refs) if refs else None
        for k, (val, text) in enumerate(refs):
            ax.axvline(val, color=MUTED, lw=1, ls=":" if k == 0 else "--")
            left = val == low
            ax.text(val + (-0.004 if left else 0.004), len(order) - 0.35, text, fontsize=6.3, color=MUTED,
                    va="bottom", ha="right" if left else "left")
        ax.set_title(title, loc="left")
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_ylim(-0.6, len(order) + 0.75)
    axes[1].set_xlabel("normalised distance (0-1)")
    axes[2].set_xlabel("normalised distance (0-1)")
    axes[0].set_xlabel("nm")
    axes[0].set_yticks(y, [names[o] for o in order])
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.75, -0.3), ncol=2, frameon=False)
    fig.tight_layout()
    save(fig, "fig_recovery")


if __name__ == "__main__":
    worked_example()
    if (RES / "recovery_baselines.csv").exists():
        recovery()
    print(f"Figures written to {FIG}")
