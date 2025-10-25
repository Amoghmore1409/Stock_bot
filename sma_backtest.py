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
        # Register the precomputed SMA columns so they are plotted and
        # available as indicator series within the strategy.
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
        raise RuntimeError(f"No data downloaded for symbol: {symbol}")

    # yfinance may return MultiIndex columns (e.g., ('Close','SPY')). Flatten.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]

    # Ensure Close exists (use Adj Close if necessary)
    if "Close" not in df.columns and "Adj Close" in df.columns:
        df["Close"] = df["Adj Close"]
    if "Close" not in df.columns:
        raise RuntimeError(f"No 'Close' or 'Adj Close' column in downloaded data; found: {list(df.columns)}")

    # Compute SMAs using pandas (fast 50-day and slow 200-day)
    df["SMA50"] = df["Close"].rolling(window=50, min_periods=1).mean()
    df["SMA200"] = df["Close"].rolling(window=200, min_periods=1).mean()

    # Drop initial rows where SMAs are not yet meaningful
    df = df.dropna(subset=["SMA50", "SMA200"]).copy()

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
