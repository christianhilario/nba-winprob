"""Ablation figure: skill vs. baseline for full LR vs. LR without Elo, per subset,
against (a) the plain score+time baseline and (b) a Stern-style score+time baseline.

Reads reports/tables/baselines_val_metrics.csv and
reports/tables/robustness_stern_baseline_val.csv (both written by models/baselines.py).
Writes reports/figures/real/ablation_skill.png.
Plotting script written with AI assistance (Claude).

Run: python scripts/plot_ablation.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TABLES = Path("reports/tables")
OUT = Path("reports/figures/real/ablation_skill.png")

SUBSETS = [("all", "All events"), ("contested", "Contested"),
           ("close_late", "Close-late"), ("early", "Early game")]
SERIES = [("lr", "Full LR (with Elo)", "#257de0"),
          ("lr_no_elo", "LR without Elo", "#f47230")]
PANELS = [("baselines_val_metrics.csv", "(a) vs. score+time baseline"),
          ("robustness_stern_baseline_val.csv", "(b) vs. Stern-style baseline (+ score_diff/$\\sqrt{t}$)")]


def skill_with_ci(df: pd.DataFrame, model: str, subset: str):
    """Skill = 1 - LL_model/LL_base = -diff/LL_base, so the paired diff CI maps to a skill CI."""
    row = df[(df.model == model) & (df.subset == subset)].iloc[0]
    base = df[(df.model == "score_time_lr") & (df.subset == subset)].iloc[0]["log_loss"]
    skill = 100 * row["skill_vs_baseline"]
    lo = -100 * row["ll_diff_hi"] / base
    hi = -100 * row["ll_diff_lo"] / base
    return skill, skill - lo, hi - skill


def main() -> None:
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    x = np.arange(len(SUBSETS))
    width = 0.38

    for ax, (fname, title) in zip(axes, PANELS):
        df = pd.read_csv(TABLES / fname)
        for i, (model, label, color) in enumerate(SERIES):
            vals = [skill_with_ci(df, model, s) for s, _ in SUBSETS]
            y = [v[0] for v in vals]
            err = np.array([[v[1] for v in vals], [v[2] for v in vals]])
            pos = x + (i - 0.5) * (width + 0.02)
            ax.bar(pos, y, width, color=color, label=label, zorder=2)
            ax.errorbar(pos, y, yerr=err, fmt="none", ecolor="#444444", elinewidth=1, capsize=3, zorder=3)
            for px, py, up in zip(pos, y, err[1]):
                # label sits above the top of the error bar so they never collide
                ax.text(px, py + up + 0.3, f"{py:.1f}", ha="center", va="bottom",
                        fontsize=8, color="#222222")
        ax.axhline(0, color="#888888", linewidth=0.8, zorder=1)
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.6, zorder=0)
        ax.set_xticks(x, [name for _, name in SUBSETS])
        ax.set_title(title, fontsize=10, loc="left")
    axes[0].set_ylabel("Skill vs. baseline (% lower log loss)")
    axes[0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
