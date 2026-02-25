# Assignment Summary (Auto-generated)

## Methodology
- Cleaned and validated sentiment + trade datasets.
- Aligned records to UTC-normalized daily buckets.
- Built daily account-level metrics (PnL, win rate, trade frequency, leverage, long/short ratio, drawdown proxy).
- Compared Fear vs Greed distributions and segment-level behavior.

## Segmentation Defaults
- Leverage median split threshold: 0.000
- Activity median split threshold: 59.561
- Consistency cutoff (positive day rate): 0.60

## Key Insights
1. PnL sensitivity to sentiment: median daily PnL is lower on Fear days by 142.511 (Fear=122.737, Greed=265.248).
2. Hit-rate shift: average win rate changes by -0.006 between Fear and Greed (Fear=0.357, Greed=0.363).
3. Long/short positioning changed across sentiment regimes; use the long_short_ratio table to confirm whether directional bias flipped.

## Strategy Recommendations
1. Rule 1 (momentum filter): on Fear days, keep leverage moderate; only scale up if the account already has positive 5-day rolling PnL.
2. Rule 2 (discipline): during Greed days, avoid increasing frequency without a positive recent win-rate trend.

## Caveats
- Results depend on available historical window and market regime coverage.
- Drawdown here is a proxy built from daily realized PnL, not full intraday equity curves.