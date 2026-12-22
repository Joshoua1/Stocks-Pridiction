"""Validate and archive exact inputs before reusing them."""
import hashlib
import io
from pathlib import Path

import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CACHE = DATA / "india_prices.csv"
FIRST = pd.Timestamp("2007-09-17")


def download():
    today = pd.Timestamp.now(tz="Asia/Kolkata").normalize().tz_localize(None)

    def fetch(symbol):
        api = yf.Ticker(symbol)
        errors = []
        for request in (dict(start="2007-09-17", end=str(today.date())), dict(period="max")):
            try:
                a = api.history(**request, actions=False, auto_adjust=False)
                a.index = a.index.tz_localize(None).normalize()
                a = a.sort_index().loc[lambda df: (df.index >= FIRST) & (df.index < today)]
                if len(a) >= 3000 and a.index[0] <= pd.Timestamp("2008-04-01"):
                    return a
                errors.append("short or missing history")
            except Exception as err:
                errors.append(str(err))
        raise ValueError(f"{symbol} full history unavailable ({', '.join(errors)})")

    n = fetch("^NSEI")[["Open", "High", "Low", "Close"]].dropna()
    n.index.name = "Date"
    n["VIX"] = fetch("^INDIAVIX").Close.reindex(n.index)
    return n.to_csv(lineterminator="\n").encode()


def decode(raw):
    n = pd.read_csv(io.BytesIO(raw), index_col="Date", parse_dates=True)
    if (not isinstance(n.index, pd.DatetimeIndex) or len(n) < 3000
            or n.index[0] != FIRST or not n.index.is_unique
            or not n.index.is_monotonic_increasing
            or n.index.diff().max() > pd.Timedelta(days=10)):
        raise ValueError("Missing, truncated or unordered NIFTY history")
    if (n[["Open", "High", "Low", "Close"]].isna().any().any()
            or n.VIX.count() < .9 * len(n)
            or n.VIX.first_valid_index() > pd.Timestamp("2008-04-01")
            or n.VIX.tail(5).isna().all()):
        raise ValueError("Incomplete NIFTY or India VIX series")
    return n


def load(args):
    fresh = args.refresh or not (args.offline or args.snapshot or CACHE.exists())
    path = args.snapshot or CACHE
    if not fresh and not path.is_file():
        raise ValueError(f"Missing {path}. Run python india.py to fetch data first.")
    raw = download() if fresh else path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if args.sha256 and args.sha256.lower() != digest:
        raise ValueError("Snapshot SHA-256 does not match. No output changed.")
    n = decode(raw)
    if fresh and CACHE.exists():
        old = decode(CACHE.read_bytes())
        if not old.index.isin(n.index).all() or n.VIX.last_valid_index() < old.VIX.last_valid_index():
            raise ValueError("Refresh lost historical sessions or regressed VIX coverage")
    return n, raw, digest, fresh


def save(raw, digest, fresh):
    folder = DATA / "snapshots"
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / (digest + ".csv")
    if archive.exists() and archive.read_bytes() != raw:
        raise ValueError("Archived snapshot changed on disk")
    if not archive.exists():
        archive.write_bytes(raw)
    if fresh:
        temp = CACHE.with_suffix(".tmp")
        temp.write_bytes(raw)
        temp.replace(CACHE)
