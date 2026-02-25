#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analysis import (
    build_segment_sentiment_summary,
    build_sentiment_summaries,
    build_writeup_markdown,
    derive_insights_and_strategies,
    segment_traders,
)
from src.config import (
    DEFAULT_OUTPUT_DIR,
    DEFAULT_PROCESSED_DIR,
    DEFAULT_SENTIMENT_PATH,
    DEFAULT_TABLES_DIRNAME,
    DEFAULT_CHARTS_DIRNAME,
    DEFAULT_TRADES_PATH,
)
from src.data_prep import (
    align_by_date,
    create_daily_metrics,
    diagnostics_to_table,
    prepare_sentiment,
    prepare_trades,
    read_csv,
    summarize_quality,
)
from src.plotting import plot_behavior_bars, plot_pnl_by_sentiment, plot_segment_comparison


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Primetrade Round-0 sentiment vs trader behavior pipeline")
    parser.add_argument(
        "--sentiment",
        type=str,
        default=str(DEFAULT_SENTIMENT_PATH),
        help="Path to fear/greed CSV",
    )
    parser.add_argument(
        "--trades",
        type=str,
        default=str(DEFAULT_TRADES_PATH),
        help="Path to Hyperliquid trader CSV",
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
        help="Output root for charts/tables",
    )
    return parser.parse_args()


def ensure_dirs(outdir: Path, processed_dir: Path) -> tuple[Path, Path]:
    tables_dir = outdir / DEFAULT_TABLES_DIRNAME
    charts_dir = outdir / DEFAULT_CHARTS_DIRNAME
    tables_dir.mkdir(parents=True, exist_ok=True)
    charts_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    return tables_dir, charts_dir


def save_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def main() -> int:
    args = parse_args()
    sentiment_path = Path(args.sentiment)
    trades_path = Path(args.trades)
    outdir = Path(args.outdir)
    processed_dir = DEFAULT_PROCESSED_DIR

    try:
        tables_dir, charts_dir = ensure_dirs(outdir, processed_dir)

        sentiment_raw = read_csv(str(sentiment_path))
        trades_raw = read_csv(str(trades_path))

        quality_parts = [
            summarize_quality(sentiment_raw, dataset_name="sentiment", stage="raw"),
            summarize_quality(trades_raw, dataset_name="trades", stage="raw"),
        ]

        sentiment_clean, sentiment_diag = prepare_sentiment(sentiment_raw)
        trades_clean, trades_diag = prepare_trades(trades_raw)

        quality_parts.extend(
            [
                summarize_quality(sentiment_clean, dataset_name="sentiment", stage="cleaned"),
                summarize_quality(trades_clean, dataset_name="trades", stage="cleaned"),
                diagnostics_to_table("sentiment", "cleaning_diagnostics", sentiment_diag),
                diagnostics_to_table("trades", "cleaning_diagnostics", trades_diag),
            ]
        )

        merged, unmatched_dates = align_by_date(trades_clean, sentiment_clean)
        daily_metrics = create_daily_metrics(merged)
        segmented_daily, thresholds = segment_traders(daily_metrics)

        performance_summary, behavior_summary = build_sentiment_summaries(segmented_daily)
        segment_summary = build_segment_sentiment_summary(segmented_daily)
        insights, strategies = derive_insights_and_strategies(
            performance_summary=performance_summary,
            behavior_summary=behavior_summary,
            segment_summary=segment_summary,
        )
        writeup_md = build_writeup_markdown(insights=insights, strategies=strategies, thresholds=thresholds)

        quality_summary = pd.concat(quality_parts, ignore_index=True)
        quality_summary = quality_summary.sort_values(["dataset", "stage", "metric", "column"]).reset_index(drop=True)

        save_csv(quality_summary, tables_dir / "data_quality_summary.csv")
        save_csv(unmatched_dates, tables_dir / "unmatched_sentiment_dates.csv")
        save_csv(performance_summary, tables_dir / "sentiment_performance_summary.csv")
        save_csv(behavior_summary, tables_dir / "sentiment_behavior_summary.csv")
        save_csv(segment_summary, tables_dir / "segment_sentiment_summary.csv")

        save_csv(daily_metrics, processed_dir / "trader_daily_metrics.csv")
        save_csv(segmented_daily, processed_dir / "trader_daily_segmented_metrics.csv")

        (tables_dir / "insights_and_recommendations.md").write_text(writeup_md, encoding="utf-8")

        plot_pnl_by_sentiment(segmented_daily, charts_dir / "daily_pnl_by_sentiment.png")
        plot_behavior_bars(segmented_daily, charts_dir / "behavior_by_sentiment.png")
        plot_segment_comparison(segment_summary, charts_dir / "segment_comparison_by_sentiment.png")

        print("Pipeline completed successfully.")
        print(f"Processed data: {processed_dir}")
        print(f"Tables: {tables_dir}")
        print(f"Charts: {charts_dir}")
        return 0

    except Exception as exc:
        print(f"Pipeline failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

