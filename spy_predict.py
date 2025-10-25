"""
Simple SPY prediction script using yfinance and scikit-learn

This script downloads 10 years of daily SPY data, computes features (10/20/50-day
SMAs, 14-day RSI, and 1-5 day lag returns), builds a Logistic Regression
classifier to predict whether the Close price 5 days ahead is higher than
today's Close, and prints classification metrics.

Usage:
    python spy_predict.py

Requires: yfinance, pandas, scikit-learn, numpy
"""
from typing import Tuple

import pandas as pd
import numpy as np
import yfinance as yf
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix


def compute_rsi(series: pd.Series, window: int = 14) -> pd.Series:
    """Compute RSI (Relative Strength Index) using a pandas-based method.

    This uses the classic Wilder smoothing (simple rolling mean here) over the
    provided window.
    """
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    # Use simple moving average of gains/losses (min_periods=window to avoid
    # premature values). This is fine for a simple implementation.
    avg_gain = gain.rolling(window=window, min_periods=window).mean()
    avg_loss = loss.rolling(window=window, min_periods=window).mean()

    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return rsi


def download_and_feature_engineer(symbol: str = "SPY") -> pd.DataFrame:
    # Download 10 years of daily data
    df = yf.download(symbol, period="10y", interval="1d", auto_adjust=True, progress=False)

    if df.empty:
        raise RuntimeError(f"No data downloaded for {symbol}")

    # yfinance sometimes returns MultiIndex columns; flatten if needed
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]

    # Ensure we have a Close column
    if "Close" not in df.columns and "Adj Close" in df.columns:
        df["Close"] = df["Adj Close"]

    # Feature engineering: SMAs
    df["SMA10"] = df["Close"].rolling(window=10, min_periods=1).mean()
    df["SMA20"] = df["Close"].rolling(window=20, min_periods=1).mean()
    df["SMA50"] = df["Close"].rolling(window=50, min_periods=1).mean()

    # RSI(14)
    df["RSI14"] = compute_rsi(df["Close"], window=14)

    # Lag features: returns for 1..5 days
    returns = df["Close"].pct_change()
    for lag in range(1, 6):
        df[f"lag_return_{lag}"] = returns.shift(lag)

    # Target: whether Close in 5 days is greater than today's Close
    df["Target"] = (df["Close"].shift(-5) > df["Close"]).astype(int)

    # Drop rows with any NaNs created by indicators/shift
    df = df.dropna()

    return df


def prepare_X_y(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    feature_cols = ["SMA10", "SMA20", "SMA50", "RSI14"] + [f"lag_return_{i}" for i in range(1, 6)]
    X = df[feature_cols].copy()
    y = df["Target"].copy()
    return X, y


def train_and_evaluate(X: pd.DataFrame, y: pd.Series) -> None:
    n = len(X)
    split = int(n * 0.8)

    X_train = X.iloc[:split]
    X_test = X.iloc[split:]
    y_train = y.iloc[:split]
    y_test = y.iloc[split:]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_scaled, y_train)

    preds = model.predict(X_test_scaled)

    print("Classification report (test set):\n")
    print(classification_report(y_test, preds, digits=4))

    print("Confusion matrix (test set):\n")
    print(confusion_matrix(y_test, preds))


def main():
    print("Downloading SPY data and computing features...")
    df = download_and_feature_engineer("SPY")
    print(f"Prepared dataset with {len(df)} rows (from {df.index[0].date()} to {df.index[-1].date()})")

    X, y = prepare_X_y(df)

    print("Training and evaluating Logistic Regression model...")
    train_and_evaluate(X, y)


if __name__ == "__main__":
    main()
