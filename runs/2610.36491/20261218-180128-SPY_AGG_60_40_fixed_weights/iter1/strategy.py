"""SPY/AGG 60/40 fixed-weight portfolio backtest.

Implements the paper's backtest protocol:
- Monthly rebalancing to fixed target weights (0.6 SPY, 0.4 AGG).
- Cash accrues at the federal funds rate.
- Transaction costs of 5 bps applied to turnover on rebalance days.
- Adjusted close prices (dividends reinvested).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantrag.data import prices as _prices, fred as _fred


TICKERS = ["SPY", "AGG"]
TARGET_WEIGHTS = np.array([0.6, 0.4])
SPREAD = 5e-4  # 5 bps
BACKTEST_START = "2005-01-01"
BACKTEST_END = "2025-01-01"
# Warm-up: need at least 126 trading days of history before investable.
# AGG listed 2003-09-29; pull from 2003-01-01 to be safe.
DATA_START = "2003-01-01"


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    """Load adjusted close prices for SPY/AGG and daily risk-free rate.

    Returns
    -------
    prices : DataFrame
        Daily adjusted close prices, tz-naive DatetimeIndex, columns SPY, AGG.
        Covers warm-up history plus the backtest window.
    rf : Series
        Daily risk-free simple return, same index as prices.
    """
    px = _prices(TICKERS, DATA_START, BACKTEST_END)
    px = px.sort_index()
    # Ensure tz-naive
    if isinstance(px.index, pd.DatetimeIndex) and px.index.tz is not None:
        px.index = px.index.tz_localize(None)
    px = px[TICKERS]

    # Federal funds rate (DFF: daily, annualized percent).
    ffr = _fred("DFF")
    if isinstance(ffr.index, pd.DatetimeIndex) and ffr.index.tz is not None:
        ffr.index = ffr.index.tz_localize(None)
    ffr = ffr.sort_index()

    # Align FFR to price index via forward-fill (as-of), then convert to daily
    # simple return: r_f = rate_pct / 100 / 252.
    ffr_aligned = ffr.reindex(px.index, method="ffill")
    # If any leading NaNs (shouldn't happen given start date), backfill.
    ffr_aligned = ffr_aligned.bfill()
    rf = (ffr_aligned.astype(float) / 100.0) / 252.0
    rf.name = "rf"

    return px, rf


def _monthly_rebalance_days(index: pd.DatetimeIndex) -> set:
    """First trading day of each calendar month."""
    if len(index) == 0:
        return set()
    periods = index.to_period("M")
    # First occurrence of each period
    first_mask = np.concatenate([[True], periods[1:] != periods[:-1]])
    return set(index[first_mask])


def backtest(prices: pd.DataFrame, rf: pd.Series) -> pd.DataFrame:
    """Run the 60/40 fixed-weight backtest.

    Parameters
    ----------
    prices : DataFrame
        Adjusted close prices with columns SPY, AGG.
    rf : Series
        Daily risk-free simple return aligned to prices.index.

    Returns
    -------
    DataFrame indexed by backtest trading days with columns:
        'ret'      : daily portfolio simple return net of costs
        'turnover' : turnover on that day (0 if no trade)
        'w_SPY', 'w_AGG' : end-of-day weights
    """
    # Restrict to backtest window (start inclusive, end exclusive).
    mask = (prices.index >= pd.Timestamp(BACKTEST_START)) & (
        prices.index < pd.Timestamp(BACKTEST_END)
    )
    px = prices.loc[mask, TICKERS].copy()
    rf_bt = rf.reindex(px.index).astype(float)

    if len(px) == 0:
        return pd.DataFrame(
            columns=["ret", "turnover", "w_SPY", "w_AGG"], dtype=float
        )

    # Daily simple returns from adjusted close.
    rets = px.pct_change().fillna(0.0).to_numpy(dtype=float)  # shape (T, 2)

    n = len(px)
    n_assets = len(TICKERS)

    # Initialize holdings so that initial weights are (0.6, 0.4), cash = 0.
    # Use NAV = 1.0 for simplicity.
    nav0 = 1.0
    holdings = TARGET_WEIGHTS.copy() * nav0
    cash = 0.0

    rebal_days = _monthly_rebalance_days(px.index)

    navs = np.empty(n, dtype=float)
    turnovers = np.zeros(n, dtype=float)
    weights_hist = np.empty((n, n_assets), dtype=float)

    for i in range(n):
        # 7a: accrue cash at rf
        cash *= 1.0 + float(rf_bt.iloc[i])
        # 7b: drift holdings with realized returns
        holdings = holdings * (1.0 + rets[i])
        # 7c: universe mask (both always investable) -> no-op
        # 7d: NAV
        nav = cash + holdings.sum()
        # 7e: weights
        weights = holdings / nav if nav > 0 else np.zeros(n_assets)

        # 7f: rebalance
        if px.index[i] in rebal_days:
            w_new = TARGET_WEIGHTS.copy()
            turnover = 0.5 * np.abs(w_new - weights).sum()
            # 7f-iii: deduct cost from cash, reset cash
            cash = (1.0 - w_new.sum() - SPREAD * turnover) * nav
            # 7f-iv: reset holdings
            holdings = w_new * nav
            # 7f-v: reset weights
            weights = w_new
            turnovers[i] = turnover

        navs[i] = nav
        weights_hist[i] = weights

    # Daily portfolio returns from NAV.
    port_ret = np.empty(n, dtype=float)
    port_ret[0] = 0.0
    if n > 1:
        port_ret[1:] = navs[1:] / navs[:-1] - 1.0

    out = pd.DataFrame(
        {
            "ret": port_ret,
            "turnover": turnovers,
            "w_SPY": weights_hist[:, 0],
            "w_AGG": weights_hist[:, 1],
        },
        index=px.index,
    )
    return out
