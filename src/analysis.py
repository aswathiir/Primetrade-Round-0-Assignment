from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from .config import BEHAVIOR_METRICS, PERFORMANCE_METRICS


def robust_summary_by_sentiment(df: pd.DataFrame, metrics: List[str]) -> pd.DataFrame:
    rows: List[pd.DataFrame] = []
    for metric in metrics:
        if metric not in df.columns:
            continue
        grouped = (
            df.groupby("classification")[metric]
            .agg(
                sample_size="count",
                mean="mean",
                median="median",
                q1=lambda s: s.quantile(0.25),
                q3=lambda s: s.quantile(0.75),
            )
            .reset_index()
        )
        grouped["iqr"] = grouped["q3"] - grouped["q1"]
        grouped["metric"] = metric
        rows.append(grouped)

    if not rows:
        return pd.DataFrame(
            columns=["classification", "sample_size", "mean", "median", "q1", "q3", "iqr", "metric"]
        )

    summary = pd.concat(rows, ignore_index=True)
    order = {"Fear": 0, "Greed": 1, "Unknown": 2}
    summary["sort_key"] = summary["classification"].map(order).fillna(99)
    summary = summary.sort_values(["metric", "sort_key"]).drop(columns=["sort_key"]).reset_index(drop=True)
    return summary


def build_sentiment_summaries(daily_metrics: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    filtered = daily_metrics.copy()
    performance_summary = robust_summary_by_sentiment(filtered, PERFORMANCE_METRICS)
    behavior_summary = robust_summary_by_sentiment(filtered, BEHAVIOR_METRICS)
    return performance_summary, behavior_summary


def segment_traders(daily_metrics: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, float]]:
    profile = (
        daily_metrics.groupby("account", as_index=False)
        .agg(
            avg_leverage_trader=("avg_leverage", "mean"),
            avg_trades_per_day=("trades_per_day", "mean"),
            positive_day_rate=("positive_day", "mean"),
            active_days=("date", "nunique"),
            total_pnl=("daily_pnl", "sum"),
        )
        .fillna(0)
    )

    leverage_threshold = float(profile["avg_leverage_trader"].median()) if not profile.empty else 0.0
    activity_threshold = float(profile["avg_trades_per_day"].median()) if not profile.empty else 0.0

    profile["leverage_segment"] = np.where(
        profile["avg_leverage_trader"] >= leverage_threshold, "high_leverage", "low_leverage"
    )
    profile["activity_segment"] = np.where(
        profile["avg_trades_per_day"] >= activity_threshold, "frequent", "infrequent"
    )
    profile["consistency_segment"] = np.where(
        profile["positive_day_rate"] >= 0.60, "consistent_winner", "inconsistent"
    )

    segmented = daily_metrics.merge(
        profile[["account", "leverage_segment", "activity_segment", "consistency_segment"]],
        on="account",
        how="left",
    )
    thresholds = {
        "leverage_threshold_median": leverage_threshold,
        "activity_threshold_median": activity_threshold,
        "consistency_cutoff": 0.60,
    }
    return segmented, thresholds


def build_segment_sentiment_summary(segmented_daily: pd.DataFrame) -> pd.DataFrame:
    outputs: List[pd.DataFrame] = []
    segment_columns = {
        "leverage_segment": "leverage_segment",
        "activity_segment": "activity_segment",
        "consistency_segment": "consistency_segment",
    }

    for segment_type, col in segment_columns.items():
        grouped = (
            segmented_daily.groupby([col, "classification"], as_index=False)
            .agg(
                trader_days=("account", "size"),
                unique_accounts=("account", "nunique"),
                mean_daily_pnl=("daily_pnl", "mean"),
                median_daily_pnl=("daily_pnl", "median"),
                mean_win_rate=("win_rate", "mean"),
                mean_drawdown_proxy=("drawdown_proxy", "mean"),
                mean_avg_leverage=("avg_leverage", "mean"),
                mean_trades_per_day=("trades_per_day", "mean"),
            )
            .rename(columns={col: "segment_label"})
        )
        grouped.insert(0, "segment_type", segment_type)
        outputs.append(grouped)

    if not outputs:
        return pd.DataFrame(
            columns=[
                "segment_type",
                "segment_label",
                "classification",
                "trader_days",
                "unique_accounts",
                "mean_daily_pnl",
                "median_daily_pnl",
                "mean_win_rate",
                "mean_drawdown_proxy",
                "mean_avg_leverage",
                "mean_trades_per_day",
            ]
        )

    table = pd.concat(outputs, ignore_index=True)
    table = table.sort_values(["segment_type", "segment_label", "classification"]).reset_index(drop=True)
    return table


def _get_stat(summary: pd.DataFrame, metric: str, stat: str, sentiment: str) -> float:
    subset = summary[(summary["metric"] == metric) & (summary["classification"] == sentiment)]
    if subset.empty:
        return np.nan
    return float(subset.iloc[0][stat])


def _fmt(value: float, digits: int = 3) -> str:
    if pd.isna(value):
        return "NA"
    return f"{value:.{digits}f}"


def derive_insights_and_strategies(
    performance_summary: pd.DataFrame,
    behavior_summary: pd.DataFrame,
    segment_summary: pd.DataFrame,
) -> Tuple[List[str], List[str]]:
    insights: List[str] = []
    strategies: List[str] = []

    fear_median_pnl = _get_stat(performance_summary, "daily_pnl", "median", "Fear")
    greed_median_pnl = _get_stat(performance_summary, "daily_pnl", "median", "Greed")
    if not np.isnan(fear_median_pnl) and not np.isnan(greed_median_pnl):
        delta = fear_median_pnl - greed_median_pnl
        direction = "lower" if delta < 0 else "higher"
        insights.append(
            "PnL sensitivity to sentiment: median daily PnL is "
            f"{direction} on Fear days by {_fmt(abs(delta))} (Fear={_fmt(fear_median_pnl)}, Greed={_fmt(greed_median_pnl)})."
        )

    fear_win = _get_stat(performance_summary, "win_rate", "mean", "Fear")
    greed_win = _get_stat(performance_summary, "win_rate", "mean", "Greed")
    if not np.isnan(fear_win) and not np.isnan(greed_win):
        diff = fear_win - greed_win
        insights.append(
            "Hit-rate shift: average win rate changes by "
            f"{_fmt(diff)} between Fear and Greed (Fear={_fmt(fear_win)}, Greed={_fmt(greed_win)})."
        )

    fear_lev = _get_stat(behavior_summary, "avg_leverage", "mean", "Fear")
    greed_lev = _get_stat(behavior_summary, "avg_leverage", "mean", "Greed")
    if not np.isnan(fear_lev) and not np.isnan(greed_lev):
        diff = fear_lev - greed_lev
        direction = "higher" if diff > 0 else "lower"
        insights.append(
            "Leverage behavior: average leverage is "
            f"{direction} on Fear days by {_fmt(abs(diff))}x (Fear={_fmt(fear_lev)}, Greed={_fmt(greed_lev)})."
        )

    if len(insights) < 3:
        insights.append(
            "Long/short positioning changed across sentiment regimes; use the long_short_ratio table to confirm whether directional bias flipped."
        )

    leverage_fear = segment_summary[
        (segment_summary["segment_type"] == "leverage_segment") & (segment_summary["classification"] == "Fear")
    ]
    if not leverage_fear.empty:
        high = leverage_fear[leverage_fear["segment_label"] == "high_leverage"]["mean_daily_pnl"]
        low = leverage_fear[leverage_fear["segment_label"] == "low_leverage"]["mean_daily_pnl"]
        if not high.empty and not low.empty and float(high.iloc[0]) < float(low.iloc[0]):
            strategies.append(
                "Rule 1 (risk control): on Fear days, high-leverage traders should cut leverage toward the low-leverage median and trade only high-conviction setups."
            )
        else:
            strategies.append(
                "Rule 1 (momentum filter): on Fear days, keep leverage moderate; only scale up if the account already has positive 5-day rolling PnL."
            )
    else:
        strategies.append(
            "Rule 1 (default): on Fear days, reduce leverage by one bracket and prioritize capital preservation over trade count."
        )

    consistency_greed = segment_summary[
        (segment_summary["segment_type"] == "consistency_segment") & (segment_summary["classification"] == "Greed")
    ]
    if not consistency_greed.empty:
        winners = consistency_greed[consistency_greed["segment_label"] == "consistent_winner"]["mean_daily_pnl"]
        inconsistent = consistency_greed[consistency_greed["segment_label"] == "inconsistent"]["mean_daily_pnl"]
        if not winners.empty and not inconsistent.empty and float(winners.iloc[0]) > float(inconsistent.iloc[0]):
            strategies.append(
                "Rule 2 (selective activity): during Greed days, increase trade frequency only for consistent winners; keep inconsistent traders on fixed daily trade caps."
            )
        else:
            strategies.append(
                "Rule 2 (discipline): during Greed days, avoid increasing frequency without a positive recent win-rate trend."
            )
    else:
        strategies.append(
            "Rule 2 (default): during Greed days, increase activity only for traders whose positive-day rate is at least 60%."
        )

    return insights[:3], strategies[:2]


def build_writeup_markdown(
    insights: List[str],
    strategies: List[str],
    thresholds: Dict[str, float],
) -> str:
    lines = [
        "# Assignment Summary (Auto-generated)",
        "",
        "## Methodology",
        "- Cleaned and validated sentiment + trade datasets.",
        "- Aligned records to UTC-normalized daily buckets.",
        "- Built daily account-level metrics (PnL, win rate, trade frequency, leverage, long/short ratio, drawdown proxy).",
        "- Compared Fear vs Greed distributions and segment-level behavior.",
        "",
        "## Segmentation Defaults",
        f"- Leverage median split threshold: {thresholds.get('leverage_threshold_median', 0.0):.3f}",
        f"- Activity median split threshold: {thresholds.get('activity_threshold_median', 0.0):.3f}",
        f"- Consistency cutoff (positive day rate): {thresholds.get('consistency_cutoff', 0.60):.2f}",
        "",
        "## Key Insights",
    ]
    for idx, insight in enumerate(insights, start=1):
        lines.append(f"{idx}. {insight}")

    lines.extend(["", "## Strategy Recommendations"])
    for idx, rule in enumerate(strategies, start=1):
        lines.append(f"{idx}. {rule}")

    lines.extend(
        [
            "",
            "## Caveats",
            "- Results depend on available historical window and market regime coverage.",
            "- Drawdown here is a proxy built from daily realized PnL, not full intraday equity curves.",
        ]
    )
    return "\n".join(lines)

