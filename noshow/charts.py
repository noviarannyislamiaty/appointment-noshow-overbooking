"""Matplotlib charts (static PNG)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", color=TEXT, fontsize=12, fontweight="bold")
    ax.set_xlabel(xlabel, color=TEXT2)
    ax.set_ylabel(ylabel, color=TEXT2)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT2)


def calibration_chart(metrics: dict, path: Path, model_name: str) -> Path:
    cc = metrics["calibration_curve"]
    fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=130)
    hi = max(max(cc["mean_predicted"]), max(cc["observed_rate"])) * 1.1
    ax.plot([0, hi], [0, hi], color="#9c9c9c", linestyle="--", linewidth=1.2, label="Perfect calibration")
    ax.plot(cc["mean_predicted"], cc["observed_rate"], color=BLUE, linewidth=2, marker="o", markersize=8,
            markeredgecolor="white", markeredgewidth=2, label=f"{model_name} (test)")
    _style(ax, "Calibration on held-out weeks", "Mean predicted no-show probability (decile bins)", "Observed no-show rate")
    ax.text(0.02, 0.97, f"AUC {metrics['auc']:.3f}   Brier {metrics['brier']:.4f}   ECE {metrics['ece']:.4f}\n"
            f"n = {metrics['n']} appointments", transform=ax.transAxes, va="top", color=TEXT, fontsize=9)
    ax.set_xlim(0, hi)
    ax.set_ylim(0, hi)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return Path(path)


def frontier_chart(front: pd.DataFrame, flats: pd.DataFrame, chosen: dict, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7.2, 5.2), dpi=130)
    ax.plot(front["exp_overtime"], front["exp_utilization"] * 100, color=BLUE, linewidth=2, marker="o",
            markersize=8, markeredgecolor="white", markeredgewidth=2, label="Model optimizer (overtime cost swept)")
    ax.plot(flats["exp_overtime"], flats["exp_utilization"] * 100, color=ORANGE, linewidth=2, marker="s",
            markersize=8, markeredgecolor="white", markeredgewidth=2, label="Flat rule: +k bookings per session")
    for _, r in flats.iterrows():
        ax.annotate(f"+{int(r.flat_extra)}", (r.exp_overtime, r.exp_utilization * 100), textcoords="offset points",
                    xytext=(8, -12), color=TEXT2, fontsize=8)
    ax.scatter([chosen["exp_overtime"]], [chosen["exp_utilization"] * 100], s=160, color=AQUA, edgecolor="white",
               linewidth=2, zorder=5, label=f"Default costs (overtime {chosen['overtime_cost']:.0f})")
    _style(ax, "Utilization vs overtime frontier (held-out sessions)",
           "Expected overtime patients per session", "Expected slot utilization (%)")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return Path(path)


def reminder_chart(rem: pd.DataFrame, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7.2, 5.2), dpi=130)
    styles = {"random": (ORANGE, "Random calls"), "top_risk": (AQUA, "Highest predicted risk"),
              "top_uplift": (BLUE, "Highest predicted uplift")}
    for pol, (color, label) in styles.items():
        d = rem[rem.policy == pol]
        ax.plot(d["budget_per_group"], d["noshows_prevented"], color=color, linewidth=2, marker="o", markersize=8,
                markeredgecolor="white", markeredgewidth=2, label=label)
    d = rem[rem.policy == "oracle_uplift"]
    ax.plot(d["budget_per_group"], d["noshows_prevented"], color="#9c9c9c", linestyle="--", linewidth=1.4,
            label="Oracle uplift (upper bound)")
    _style(ax, "Reminder targeting with limited staff", "Reminder calls per clinic-day (24 appointments)",
           "Expected no-shows prevented (test period)")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return Path(path)
