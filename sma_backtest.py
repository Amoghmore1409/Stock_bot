"""
SMA Crossover backtest for SPY using yfinance and backtesting.py

This script downloads 10 years of daily SPY data, computes 50-day and 200-day
simple moving averages (SMAs) using pandas, defines a `SmaCross` strategy using
backtesting.py, runs the backtest, prints results, and plots the equity/metrics.

Usage:
    python sma_backtest.py

Requires: yfinance, pandas, backtesting, matplotlib, numpy
"""

from datetime import datetime
import pandas as pd
import yfinance as yf
from backtesting import Backtest, Strategy
from backtesting.lib import crossover


class SmaCross(Strategy):
    """Simple SMA crossover strategy.

    Buys when fast SMA (50) crosses above slow SMA (200) -> golden cross.
    Closes position when fast SMA crosses below slow SMA -> death cross.
    """

    def init(self):
        # The DataFrame already has SMA50 and SMA200 columns; register them as
        # indicators with the backtesting framework so they are available in
        # `next` and show on plots.
        self.sma50 = self.I(lambda x: x, self.data.SMA50)
        self.sma200 = self.I(lambda x: x, self.data.SMA200)

    def next(self):
        # Golden cross -> buy (only if not already in position)
        if crossover(self.sma50, self.sma200):
            if not self.position:
                self.buy()

        # Death cross -> close position if we have one
        elif crossover(self.sma200, self.sma50):
            if self.position:
                self.position.close()


def download_and_prepare(symbol: str = "SPY") -> pd.DataFrame:
    """Download 10 years of daily data for `symbol`, compute SMAs and return DF.

    Returns a DataFrame with columns: Open, High, Low, Close, Volume, SMA50, SMA200
    and a DatetimeIndex.
    """
    # Download 10 years of daily data. auto_adjust=True adjusts for splits/dividends
    df = yf.download(symbol, period="10y", interval="1d", auto_adjust=True, progress=False)

    if df.empty:
        raise RuntimeError("No data downloaded for symbol: {}".format(symbol))

    # yfinance may return MultiIndex columns (e.g., ('Close','SPY')).
    # Flatten them to single-level names preferring the first level when present.
    if isinstance(df.columns, pd.MultiIndex):
        new_cols = []
        for col in df.columns:
            # col is a tuple, prefer the first non-empty element
            chosen = None
            for part in col:
                if part is not None and str(part).strip() != "":
                    chosen = str(part)
                    break
            if chosen is None:
                # fallback to joined representation
                chosen = "_".join([str(p) for p in col if p is not None and str(p).strip() != ""]) or str(col)
            new_cols.append(chosen)
        df.columns = new_cols

    # Make sure column names expected by backtesting.py exist
    # backtesting expects columns 'Open','High','Low','Close','Volume'
    # yfinance returns these when auto_adjust=True (Close is adjusted close), so we keep them.

    # yfinance column name differences: prefer 'Close', fall back to 'Adj Close'
    if "Close" not in df.columns and "Adj Close" in df.columns:
        # create a Close column from adjusted close if necessary
        df["Close"] = df["Adj Close"]
    elif "Close" not in df.columns:
        # If neither column exists, show available columns to help debugging
        raise RuntimeError(
            "Expected a 'Close' or 'Adj Close' column in downloaded data; found: {}".format(
                list(df.columns)
            )
        )

    # Compute SMAs using pandas
    df["SMA50"] = df["Close"].rolling(window=50, min_periods=1).mean()
    df["SMA200"] = df["Close"].rolling(window=200, min_periods=1).mean()

    # Drop initial rows where SMA200 is NaN or not meaningful to avoid lookahead issues
    # Debug: show columns and head to understand the DataFrame structure if something goes wrong
    print("Downloaded data columns:", list(df.columns))
    try:
        print("Data sample:\n", df[["Close", "SMA50", "SMA200"]].head(10))
    except Exception:
        # If selecting those columns fails, show a smaller sample and continue to error handling below
        print("Could not display Close/SMA sample; available columns:\n", list(df.columns)[:10])

    # Be defensive: ensure the SMA columns exist before calling dropna to avoid KeyError
    subset_cols = [c for c in ("SMA50", "SMA200") if c in df.columns]
    if len(subset_cols) < 2:
        raise RuntimeError("SMA columns not found after computation; available columns: {}".format(list(df.columns)))

    try:
        df = df.dropna(subset=subset_cols).copy()
    except KeyError as e:
        # Convert to RuntimeError with more info
        raise RuntimeError(f"dropna failed; attempted subset: {subset_cols}; available columns: {list(df.columns)}") from e

    return df


def main():
    print("Downloading data and preparing indicators...")
    df = download_and_prepare("SPY")
    print(f"Data ready: {len(df)} rows from {df.index[0].date()} to {df.index[-1].date()}")

    print("Running backtest (SMA 50/200 crossover)...")
    bt = Backtest(df,
                  SmaCross,
                  cash=100000,
                  commission=0.0005,  # 0.05% typical
                  trade_on_close=False,
                  exclusive_orders=True)

    stats = bt.run()

    # Print summary stats
    print("\nBacktest results:\n")
    print(stats)

    # Plot results (will open a plot window / browser depending on backend)
    print("\nPlotting results... (close the plot window to finish)")
    bt.plot()


if __name__ == "__main__":
    main()
