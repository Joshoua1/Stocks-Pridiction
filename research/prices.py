from pathlib import Path
import warnings

import pandas as pd
import yfinance as yf


def load_prices():
    cache = Path("sp500.csv")
    columns = ["Open", "High", "Low", "Close", "Volume"]

    def clean(frame):
        frame = frame[columns].sort_index().dropna()
        frame = frame.loc[~frame.index.duplicated(keep="last")]
        if len(frame.loc["1990":]) < 3600:
            raise ValueError("Expected at least 3600 daily prices since 1990")
        return frame

    try:
        today = pd.Timestamp.now(tz="America/New_York").date()
        prices = yf.Ticker("^GSPC").history(
            start="1990-01-01", end=str(today), auto_adjust=False, actions=False
        )
        prices.index = prices.index.tz_localize(None)
        prices = clean(prices)
    except Exception as error:
        if not cache.exists():
            raise RuntimeError(
                "S&P 500 download failed. Retry online or add sp500.csv as described in README.md."
            ) from error
        prices = clean(pd.read_csv(cache, index_col="Date", parse_dates=["Date"]))
        warnings.warn(f"Download failed ({error}). Using cached prices through {prices.index[-1].date()}.")
    else:
        prices.to_csv(cache, index_label="Date")
    return prices
