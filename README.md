# Primetrade Round-0 Assignment

Here's my submission for the **Trader Performance vs Market Sentiment** task. I decided to build this out as a reproducible pipeline instead of a single notebook to make it easier to run and check.

## My Approach
The goal was to see if **Fear vs Greed sentiment** actually impacts trading on Hyperliquid. Specifically, I looked at:
- Performance changes (PnL, win rate, and drawdown proxy)
- Trading behavior (frequency, leverage, bias, sizing)
- Different trader profiles (high vs low leverage, consistent winners, etc.)

## How to Run This
First, you'll need the two data files from the assignment links. Place them in the `data/raw/` folder:
- `data/raw/fear_greed.csv`
- `data/raw/hyperliquid_trades.csv`

### 1. Setup Environment
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run the Main Pipeline
This script cleans the data, aligns the timestamps, and generates all the CSV summaries and charts in the `outputs/` folder.
```bash
python scripts/run_pipeline.py \
  --sentiment data/raw/fear_greed.csv \
  --trades data/raw/hyperliquid_trades.csv \
  --outdir outputs
```

### 3. Bonus Deliverables (Optional)
If you'd like to check out the interactive dashboard or step through the code cell-by-cell, I've included a Streamlit app and a Jupyter Notebook.

**To view the Streamlit Dashboard:**
```bash
python -m streamlit run app.py
```

**To explore the Jupyter Notebook:**
```bash
python -m jupyter notebook notebooks/exploration.ipynb
```
*(Note: I used `python -m` here just in case the commands aren't picked up by your PATH right away after `pip install`.)*

## What This Pipeline Actually Does
1. Checks for missing required columns and standardizes the column names.
2. Fixes the messy mixed-format timestamps (some were epoch strings, others formatted dates) into proper UTC. 
3. Builds out account-level daily metrics (PnL, win rate, etc.).
4. Compares Fear vs Greed distributions and segments the traders into groups.
5. Auto-generates the charts and writes a markdown summary with data-backed insights.

Everything outputted by the script will land in the `outputs/` directory.

## Caveats
- The drawdown calculation here is just a daily realized-PnL proxy, since we don't have the full intraday equity curve.
- "Unknown" order sides were kept in to avoid heavily dropping data, though this does water down the long/short ratio slightly.

