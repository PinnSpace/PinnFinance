"""Download and cache real daily SPX (^GSPC) and VIX (^VIX) market data."""

from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_CSV_PATH = Path(__file__).resolve().parent.parent / "data" / "spx_vix_daily.csv"


def _fetch_yahoo_chart_series(symbol: str, start_ts: int, end_ts: int) -> pd.Series:
    """Direct Yahoo Finance v8 chart JSON API fallback."""
    encoded = urllib.request.quote(symbol, safe="")
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{encoded}"
        f"?period1={start_ts}&period2={end_ts}&interval=1d&events=history"
    )
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": (
                "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
            )
        },
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        payload = json.loads(resp.read().decode("utf-8"))

    result = payload["chart"]["result"][0]
    timestamps = result["timestamp"]
    indicators = result["indicators"]
    adj = indicators.get("adjclose", [{}])[0].get("adjclose")
    close = indicators["quote"][0]["close"]
    vals = adj if adj is not None else close

    dates = pd.to_datetime(timestamps, unit="s", utc=True).tz_convert("America/New_York").normalize().tz_localize(None)
    s = pd.Series(vals, index=dates, dtype=np.float64)
    s = s[~s.index.duplicated(keep="last")].dropna()
    return s


def _fetch_via_yfinance(start_date: str, end_date: str | None) -> tuple[pd.Series, pd.Series]:
    import yfinance as yf

    raw = yf.download(
        ["^GSPC", "^VIX"],
        start=start_date,
        end=end_date,
        interval="1d",
        auto_adjust=False,
        progress=False,
        threads=False,
    )
    if raw.empty:
        raise RuntimeError("yfinance returned empty DataFrame")

    if isinstance(raw.columns, pd.MultiIndex):
        close = raw["Close"]
    else:
        close = raw

    spx = close["^GSPC"].dropna().astype(np.float64)
    vix = close["^VIX"].dropna().astype(np.float64)
    spx.index = pd.to_datetime(spx.index).tz_localize(None).normalize()
    vix.index = pd.to_datetime(vix.index).tz_localize(None).normalize()
    return spx, vix


def fetch_and_save_spx_vix(
    out_path: str | Path = DEFAULT_CSV_PATH,
    start_date: str = "2005-01-01",
    end_date: str | None = None,
) -> pd.DataFrame:
    """Download SPX and VIX daily closes, align trading dates, compute returns, and save CSV."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    spx: pd.Series
    vix: pd.Series
    try:
        spx, vix = _fetch_via_yfinance(start_date=start_date, end_date=end_date)
    except Exception as exc:
        print(f"[market_data] yfinance failed ({exc}); falling back to Yahoo v8 chart JSON API...")
        start_ts = int(pd.Timestamp(start_date).timestamp())
        end_ts = int(pd.Timestamp(end_date).timestamp()) if end_date else int(time.time()) + 86400
        spx = _fetch_yahoo_chart_series("^GSPC", start_ts, end_ts)
        vix = _fetch_yahoo_chart_series("^VIX", start_ts, end_ts)

    df = pd.DataFrame({"spx": spx, "vix": vix}).dropna().sort_index()
    df = df[(df["spx"] > 0.0) & (df["vix"] > 0.0)].copy()

    df["vix_dec"] = df["vix"] / 100.0
    df["log_ret"] = np.log(df["spx"] / df["spx"].shift(1))
    df["simple_ret"] = df["spx"].pct_change()
    df["d_vix"] = df["vix"].diff()
    df["d_vix_dec"] = df["vix_dec"].diff()
    df = df.dropna().copy()
    df.index.name = "date"

    df.to_csv(out_path, float_format="%.10g")
    return df


if __name__ == "__main__":
    data = fetch_and_save_spx_vix()
    print(f"Saved {len(data)} rows from {data.index.min().date()} to {data.index.max().date()}")
    print("NaN count:\n", data.isna().sum().to_dict())
    print(data.head(3))
    print(data.tail(3))
