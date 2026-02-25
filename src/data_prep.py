from __future__ import annotations

import re
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd

from .config import (
    SENTIMENT_COLUMN_ALIASES,
    SENTIMENT_REQUIRED_COLUMNS,
    TRADER_COLUMN_ALIASES,
    TRADER_REQUIRED_COLUMNS,
)


def normalize_column_name(name: str) -> str:
    text = re.sub(r"[^a-zA-Z0-9]+", "_", str(name).strip().lower())
    text = re.sub(r"_+", "_", text).strip("_")
    return text


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    renamed = {col: normalize_column_name(col) for col in df.columns}
    return df.rename(columns=renamed)


def apply_aliases(df: pd.DataFrame, alias_map: Dict[str, List[str]]) -> pd.DataFrame:
    rename_map: Dict[str, str] = {}
    present = set(df.columns)
    for canonical, aliases in alias_map.items():
        if canonical in present:
            continue
        for alias in aliases:
            if alias in present:
                rename_map[alias] = canonical
                break
    if rename_map:
        df = df.rename(columns=rename_map)
    return df


def validate_required_columns(df: pd.DataFrame, required: Iterable[str], dataset_name: str) -> None:
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f"{dataset_name} missing required columns: {missing}")


def read_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path, low_memory=False)


def summarize_quality(df: pd.DataFrame, dataset_name: str, stage: str) -> pd.DataFrame:
    rows = [
        {"dataset": dataset_name, "stage": stage, "metric": "row_count", "column": "ALL", "value": float(len(df))},
        {
            "dataset": dataset_name,
            "stage": stage,
            "metric": "column_count",
            "column": "ALL",
            "value": float(df.shape[1]),
        },
        {
            "dataset": dataset_name,
            "stage": stage,
            "metric": "duplicate_rows",
            "column": "ALL",
            "value": float(df.duplicated().sum()),
        },
    ]

    for col, missing in df.isna().sum().sort_values(ascending=False).items():
        rows.append(
            {
                "dataset": dataset_name,
                "stage": stage,
                "metric": "missing_values",
                "column": col,
                "value": float(missing),
            }
        )

    return pd.DataFrame(rows)


def diagnostics_to_table(dataset_name: str, stage: str, diagnostics: Dict[str, float]) -> pd.DataFrame:
    rows = []
    for metric, value in diagnostics.items():
        rows.append(
            {
                "dataset": dataset_name,
                "stage": stage,
                "metric": metric,
                "column": "ALL",
                "value": float(value),
            }
        )
    return pd.DataFrame(rows)


def normalize_sentiment_label(value: object) -> str | float:
    if pd.isna(value):
        return np.nan
    text = str(value).strip().lower()
    if "fear" in text and "greed" not in text:
        return "Fear"
    if "greed" in text and "fear" not in text:
        return "Greed"
    if text in {"fear", "greed"}:
        return text.title()
    return "Unknown"


def prepare_sentiment(raw_sentiment: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, float]]:
    df = standardize_columns(raw_sentiment.copy())
    df = apply_aliases(df, SENTIMENT_COLUMN_ALIASES)
    validate_required_columns(df, SENTIMENT_REQUIRED_COLUMNS, "sentiment dataset")

    diagnostics: Dict[str, float] = {}
    parsed_dates = pd.to_datetime(df["date"], utc=True, errors="coerce")
    diagnostics["invalid_date_rows"] = float(parsed_dates.isna().sum())
    df["date"] = parsed_dates.dt.date

    df["classification"] = df["classification"].map(normalize_sentiment_label)
    diagnostics["unknown_classification_rows"] = float((df["classification"] == "Unknown").sum())

    before_drop = len(df)
    df = df.dropna(subset=["date"]).copy()
    diagnostics["rows_dropped_missing_date"] = float(before_drop - len(df))

    before_dedup = len(df)
    df = df.drop_duplicates(subset=["date"], keep="last").copy()
    diagnostics["date_duplicates_removed"] = float(before_dedup - len(df))

    df = df.sort_values("date").reset_index(drop=True)
    return df[["date", "classification"]], diagnostics


def infer_direction(side_value: object) -> str:
    if pd.isna(side_value):
        return "unknown"
    text = str(side_value).strip().lower()
    normalized_tokens = re.findall(r"[a-z]+", text)
    long_tokens = {"buy", "long", "bid"}
    short_tokens = {"sell", "short", "ask"}
    if text in {"b"} or any(token in long_tokens for token in normalized_tokens):
        return "long"
    if text in {"s"} or any(token in short_tokens for token in normalized_tokens):
        return "short"
    return "unknown"


def _coerce_numeric(df: pd.DataFrame, columns: Iterable[str], diagnostics: Dict[str, float]) -> pd.DataFrame:
    for col in columns:
        if col not in df.columns:
            continue
        before_missing = df[col].isna().sum()
        df[col] = pd.to_numeric(df[col], errors="coerce")
        after_missing = df[col].isna().sum()
        diagnostics[f"coerced_to_nan_{col}"] = float(max(after_missing - before_missing, 0))
    return df


def _infer_epoch_unit(numeric_values: pd.Series) -> str:
    median_abs = numeric_values.abs().median()
    if pd.isna(median_abs):
        return "ms"
    if median_abs >= 1e17:
        return "ns"
    if median_abs >= 1e14:
        return "us"
    if median_abs >= 1e11:
        return "ms"
    return "s"


def _parse_mixed_datetime(series: pd.Series) -> Tuple[pd.Series, Dict[str, float]]:
    parsed = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns, UTC]")
    diagnostics: Dict[str, float] = {
        "numeric_time_rows": 0.0,
        "string_time_rows": 0.0,
        "used_dayfirst_for_strings": 0.0,
    }

    numeric_values = pd.to_numeric(series, errors="coerce")
    numeric_mask = numeric_values.notna()
    diagnostics["numeric_time_rows"] = float(numeric_mask.sum())
    diagnostics["string_time_rows"] = float((~numeric_mask).sum())

    if numeric_mask.any():
        unit = _infer_epoch_unit(numeric_values[numeric_mask])
        diagnostics[f"epoch_unit_{unit}"] = float(numeric_mask.sum())
        parsed.loc[numeric_mask] = pd.to_datetime(numeric_values[numeric_mask], unit=unit, utc=True, errors="coerce")

    text_mask = ~numeric_mask
    if text_mask.any():
        text_values = series[text_mask].astype(str).str.strip()
        parsed_default = pd.to_datetime(text_values, utc=True, errors="coerce")
        parsed_dayfirst = pd.to_datetime(text_values, utc=True, errors="coerce", dayfirst=True)
        if parsed_dayfirst.notna().sum() >= parsed_default.notna().sum():
            parsed.loc[text_mask] = parsed_dayfirst
            diagnostics["used_dayfirst_for_strings"] = 1.0
        else:
            parsed.loc[text_mask] = parsed_default

    diagnostics["valid_parsed_rows"] = float(parsed.notna().sum())
    return parsed, diagnostics


def _best_time_parse(df: pd.DataFrame) -> Tuple[pd.Series, str, Dict[str, float]]:
    candidate_priority = ["time", "timestamp_ist", "timestamp", "executed_at", "datetime"]
    candidates = [col for col in candidate_priority if col in df.columns]
    if not candidates:
        raise ValueError("trader dataset has no timestamp-like column to parse")

    best_col = ""
    best_parsed = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns, UTC]")
    best_score = (-1, -1)  # (realistic_year_rows, valid_rows)
    best_meta: Dict[str, float] = {}

    for col in candidates:
        parsed, meta = _parse_mixed_datetime(df[col])
        valid_rows = int(parsed.notna().sum())
        if valid_rows > 0:
            years = parsed.dropna().dt.year
            realistic_rows = int(((years >= 2015) & (years <= 2035)).sum())
        else:
            realistic_rows = 0

        score = (realistic_rows, valid_rows)
        if score > best_score:
            best_score = score
            best_col = col
            best_parsed = parsed
            best_meta = meta

    diagnostics = {"time_candidate_count": float(len(candidates))}
    for idx, col in enumerate(candidates):
        diagnostics[f"time_candidate_{idx}_selected"] = 1.0 if col == best_col else 0.0
    diagnostics.update(best_meta)
    diagnostics["valid_time_rows_best_candidate"] = float(best_parsed.notna().sum())
    return best_parsed, best_col, diagnostics


def prepare_trades(raw_trades: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, float]]:
    df = standardize_columns(raw_trades.copy())
    df = apply_aliases(df, TRADER_COLUMN_ALIASES)

    diagnostics: Dict[str, float] = {}
    if "leverage" not in df.columns:
        df["leverage"] = np.nan
        diagnostics["leverage_column_missing"] = 1.0
    else:
        diagnostics["leverage_column_missing"] = 0.0

    validate_required_columns(df, TRADER_REQUIRED_COLUMNS, "trader dataset")

    parsed_time, _, time_diag = _best_time_parse(df)
    diagnostics.update(time_diag)
    diagnostics["invalid_time_rows"] = float(parsed_time.isna().sum())
    df["time"] = parsed_time

    before_drop = len(df)
    df = df.dropna(subset=["time"]).copy()
    diagnostics["rows_dropped_missing_time"] = float(before_drop - len(df))

    numeric_fields = ["size", "closedpnl", "leverage", "execution_price"]
    df = _coerce_numeric(df, numeric_fields, diagnostics)

    df["account"] = df["account"].astype(str).str.strip()
    df["date"] = df["time"].dt.normalize().dt.date
    df["direction"] = df["side"].map(infer_direction)
    diagnostics["unknown_direction_rows"] = float((df["direction"] == "unknown").sum())
    df["abs_size"] = df["size"].abs()

    before_dedup = len(df)
    df = df.drop_duplicates().copy()
    diagnostics["exact_duplicate_rows_removed"] = float(before_dedup - len(df))

    df = df.sort_values(["account", "time"]).reset_index(drop=True)
    keep_cols = [
        "account",
        "symbol",
        "time",
        "date",
        "side",
        "direction",
        "size",
        "abs_size",
        "closedpnl",
        "leverage",
        "execution_price",
        "event",
        "start_position",
    ]
    keep_cols = [col for col in keep_cols if col in df.columns]
    return df[keep_cols], diagnostics


def align_by_date(trades: pd.DataFrame, sentiment: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    merged = trades.merge(sentiment, on="date", how="left")

    trader_dates = set(trades["date"].dropna().tolist())
    sentiment_dates = set(sentiment["date"].dropna().tolist())
    no_sentiment = sorted(trader_dates - sentiment_dates)
    no_trades = sorted(sentiment_dates - trader_dates)

    rows = []
    rows.extend({"date": d, "issue_type": "trades_without_sentiment"} for d in no_sentiment)
    rows.extend({"date": d, "issue_type": "sentiment_without_trades"} for d in no_trades)
    unmatched = pd.DataFrame(rows, columns=["date", "issue_type"])

    return merged, unmatched


def create_daily_metrics(merged_trades: pd.DataFrame) -> pd.DataFrame:
    df = merged_trades.copy()
    df["classification"] = df["classification"].fillna("Unknown")

    daily = (
        df.groupby(["account", "date", "classification"], as_index=False)
        .agg(
            daily_pnl=("closedpnl", "sum"),
            trades_per_day=("closedpnl", "size"),
            avg_trade_size=("abs_size", "mean"),
            avg_leverage=("leverage", "mean"),
            leverage_q25=("leverage", lambda s: s.quantile(0.25)),
            leverage_q75=("leverage", lambda s: s.quantile(0.75)),
            long_trades=("direction", lambda s: (s == "long").sum()),
            short_trades=("direction", lambda s: (s == "short").sum()),
            known_direction_trades=("direction", lambda s: ((s == "long") | (s == "short")).sum()),
            wins=("closedpnl", lambda s: (s > 0).sum()),
        )
    )

    daily["long_short_ratio"] = daily["long_trades"] / daily["short_trades"].replace({0: np.nan})
    daily["win_rate"] = daily["wins"] / daily["trades_per_day"].replace({0: np.nan})

    daily = daily.sort_values(["account", "date"]).reset_index(drop=True)
    daily["cumulative_pnl"] = daily.groupby("account")["daily_pnl"].cumsum()
    daily["rolling_peak_pnl"] = daily.groupby("account")["cumulative_pnl"].cummax()
    daily["drawdown_proxy"] = daily["rolling_peak_pnl"] - daily["cumulative_pnl"]
    daily["max_drawdown_proxy_to_date"] = daily.groupby("account")["drawdown_proxy"].cummax()
    daily["positive_day"] = (daily["daily_pnl"] > 0).astype(int)
    return daily
