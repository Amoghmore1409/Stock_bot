SMA Crossover Backtest (SPY)

This repository contains a small Python script that downloads 10 years of daily
SPY (S&P 500 ETF) data, computes two simple moving averages (50-day and
200-day) using pandas, defines a `SmaCross` strategy using `backtesting.py`, runs
the backtest, prints statistics, and plots results.

Files created:
- `sma_backtest.py` — main script.
- `requirements.txt` — Python dependencies.

Quick start (Windows PowerShell):

```powershell
# Create and activate venv (optional but recommended)
python -m venv .venv; .\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt

# Run the backtest
python sma_backtest.py
```

Notes:
- The script uses yfinance to download data; make sure your environment has
  network access.
- `bt.plot()` will open an interactive plot (matplotlib). Close it to finish the script.
- If you want to tweak backtest parameters (cash, commission) edit `sma_backtest.py`.
