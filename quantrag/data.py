import io
import time
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf

CACHE = Path(__file__).resolve().parent.parent / "data_cache"


def _retry(fn, tries=5):
    for i in range(tries):
        try:
            return fn()
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(2 ** i)


def prices(tickers, start, end):
    CACHE.mkdir(exist_ok=True)
    cols = []
    for t in tickers:
        f = CACHE / f"yf_{t}.csv"
        if not f.exists():
            def get():
                df = yf.Ticker(t).history(start="1990-01-01", auto_adjust=True)
                if df.empty:
                    raise RuntimeError(f"no data for {t}")
                return df
            df = _retry(get)
            df.index = df.index.tz_localize(None).normalize()
            df[["Close"]].rename(columns={"Close": t}).to_csv(f)
        cols.append(pd.read_csv(f, index_col=0, parse_dates=True)[t])
    out = pd.concat(cols, axis=1)
    return out.loc[(out.index >= start) & (out.index < end)]


def fred(series_id):
    CACHE.mkdir(exist_ok=True)
    f = CACHE / f"fred_{series_id}.csv"
    if not f.exists():
        def get():
            r = requests.get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}", timeout=60)
            r.raise_for_status()
            return r.text
        f.write_text(_retry(get))
    s = pd.read_csv(f, index_col=0, parse_dates=True).iloc[:, 0]
    return pd.to_numeric(s, errors="coerce").dropna()
