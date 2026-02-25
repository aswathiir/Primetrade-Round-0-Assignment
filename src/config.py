from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_SENTIMENT_PATH = PROJECT_ROOT / "data" / "raw" / "fear_greed.csv"
DEFAULT_TRADES_PATH = PROJECT_ROOT / "data" / "raw" / "hyperliquid_trades.csv"
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"
DEFAULT_TABLES_DIRNAME = "tables"
DEFAULT_CHARTS_DIRNAME = "charts"

SENTIMENT_REQUIRED_COLUMNS = {"date", "classification"}
TRADER_REQUIRED_COLUMNS = {"account", "time", "side", "size", "closedpnl", "leverage"}

# Alias lists should stay lowercase because they are matched against normalized column names.
SENTIMENT_COLUMN_ALIASES = {
    "date": ["date", "timestamp"],
    "classification": ["classification", "sentiment", "label", "value_classification"],
}

TRADER_COLUMN_ALIASES = {
    "account": ["account", "user", "wallet", "trader"],
    "time": ["time", "timestamp_ist", "timestamp", "executed_at", "datetime"],
    "side": ["side", "direction", "order_side"],
    "size": ["size", "size_usd", "size_tokens", "qty", "quantity", "position_size"],
    "closedpnl": ["closedpnl", "closed_pnl", "realized_pnl", "pnl"],
    "leverage": ["leverage", "lev"],
    "execution_price": ["execution_price", "executionprice", "price", "fill_price"],
    "symbol": ["symbol", "coin", "pair", "instrument"],
    "event": ["event", "type"],
    "start_position": ["start_position", "startposition", "position_before"],
}

PERFORMANCE_METRICS = ["daily_pnl", "win_rate", "drawdown_proxy"]
BEHAVIOR_METRICS = ["trades_per_day", "avg_leverage", "long_short_ratio", "avg_trade_size"]
