from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pandas as pd

# Use writable cache directories in sandboxed environments.
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib-cache"))
os.environ.setdefault("XDG_CACHE_HOME", tempfile.gettempdir())

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _save_empty_chart(path: Path, title: str, message: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.axis("off")
    ax.set_title(title)
    ax.text(0.5, 0.5, message, ha="center", va="center")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_pnl_by_sentiment(daily_metrics: pd.DataFrame, output_path: Path) -> None:
    labels = ["Fear", "Greed"]
    values = [
        daily_metrics.loc[daily_metrics["classification"] == label, "daily_pnl"].dropna().values for label in labels
    ]
    if all(len(v) == 0 for v in values):
        _save_empty_chart(output_path, "Daily PnL by Sentiment", "No Fear/Greed rows available.")
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    bp = ax.boxplot(values, labels=labels, patch_artist=True, showmeans=True)
    colors = ["#F4A261", "#2A9D8F"]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)

    ax.set_title("Daily PnL Distribution by Sentiment")
    ax.set_ylabel("Daily PnL")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=140)
    plt.close(fig)


def plot_behavior_bars(daily_metrics: pd.DataFrame, output_path: Path) -> None:
    compare = (
        daily_metrics[daily_metrics["classification"].isin(["Fear", "Greed"])]
        .groupby("classification", as_index=False)
        .agg(mean_win_rate=("win_rate", "mean"), mean_trades_per_day=("trades_per_day", "mean"))
    )
    if compare.empty:
        _save_empty_chart(output_path, "Behavior by Sentiment", "No Fear/Greed rows available.")
        return

    compare = compare.set_index("classification").reindex(["Fear", "Greed"]).fillna(0).reset_index()
    x = np.arange(len(compare))
    width = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].bar(x, compare["mean_win_rate"], color="#264653", width=width)
    axes[0].set_title("Average Win Rate")
    axes[0].set_xticks(x, compare["classification"])
    axes[0].set_ylim(0, 1)
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(x, compare["mean_trades_per_day"], color="#E76F51", width=width)
    axes[1].set_title("Average Trades per Day")
    axes[1].set_xticks(x, compare["classification"])
    axes[1].grid(axis="y", alpha=0.3)

    fig.suptitle("Behavior Change Between Fear and Greed")
    fig.tight_layout()
    fig.savefig(output_path, dpi=140)
    plt.close(fig)


def plot_segment_comparison(segment_summary: pd.DataFrame, output_path: Path) -> None:
    subset = segment_summary[segment_summary["classification"].isin(["Fear", "Greed"])].copy()
    if subset.empty:
        _save_empty_chart(output_path, "Segment Comparison", "No segment rows for Fear/Greed.")
        return

    subset["segment_key"] = subset["segment_type"] + ":" + subset["segment_label"]
    pnl = subset.pivot_table(
        index="segment_key", columns="classification", values="mean_daily_pnl", aggfunc="mean"
    ).fillna(0)
    trades = subset.pivot_table(
        index="segment_key", columns="classification", values="mean_trades_per_day", aggfunc="mean"
    ).fillna(0)

    order = sorted(set(pnl.index) | set(trades.index))
    pnl = pnl.reindex(order).fillna(0)
    trades = trades.reindex(order).fillna(0)

    x = np.arange(len(order))
    width = 0.38

    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)

    axes[0].bar(x - width / 2, pnl.get("Fear", pd.Series(0, index=order)), width=width, label="Fear", color="#F4A261")
    axes[0].bar(x + width / 2, pnl.get("Greed", pd.Series(0, index=order)), width=width, label="Greed", color="#2A9D8F")
    axes[0].set_ylabel("Mean Daily PnL")
    axes[0].set_title("Segment vs Sentiment: Performance")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(
        x - width / 2,
        trades.get("Fear", pd.Series(0, index=order)),
        width=width,
        label="Fear",
        color="#F4A261",
    )
    axes[1].bar(
        x + width / 2,
        trades.get("Greed", pd.Series(0, index=order)),
        width=width,
        label="Greed",
        color="#2A9D8F",
    )
    axes[1].set_ylabel("Mean Trades/Day")
    axes[1].set_title("Segment vs Sentiment: Behavior")
    axes[1].set_xticks(x, order, rotation=35, ha="right")
    axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=140)
    plt.close(fig)
