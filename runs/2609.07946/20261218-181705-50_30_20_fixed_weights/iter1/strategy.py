"""50/30/20 SPY/AGG/GLD fixed-weight benchmark backtest.

Implements the specification from the paper's Table 1 benchmark:
- Target weights (0.5, 0.3, 0.2) for SPY/AGG/GLD
- Annual rebalancing on the last trading day of each calendar year
- Trading cost of 5 bps (half-spread) applied to turnover
- No cash held (c_t = 0 at all times)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantrag.data import prices as _prices, fred as _fred


TICKERS = ["SPY", "AGG", "GLD"]
TARGET_WEIGHTS = np.array([0.5, 0.3, 0.2])
SPREAD = 0.0005
BACKTEST_START = "2006-01-01"
BACKTEST_END = "2026-01-01"


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    """Load adjusted close prices and daily risk-free rate.

    Returns
    -------
    prices : pd.DataFrame
        Daily adjusted close prices for SPY, AGG, GLD with tz-naive
        DatetimeIndex covering the backtest window.
    rf : pd.Series
        Daily simple risk-free return, same index as prices.
    """
    px = _prices(TICKERS, BACKTEST_START, BACKTEST_END)
    px = px.sort_index()
    # Ensure tz-naive
    if isinstance(px.index, pd.DatetimeIndex) and px.index.tz is not None:
        px.index = px.index.tz_localize(None)
    px = px[TICKERS]

    # Federal funds rate (annualized, in percent)
    dff = _fred("DFF")
    dff = dff.sort_index()
    if isinstance(dff.index, pd.DatetimeIndex) and dff.index.tz is not None:
        dff.index = dff.index.tz_localize(None)

    # Convert percent to decimal, then to daily simple rate.
    # DFF is annualized in percent; assume simple division by 252.
    dff_dec = dff.astype(float) / 100.0
    daily_rf = dff_dec / 252.0

    # Align to price index: forward-fill last known rate, then backfill any
    # leading NaNs (e.g. if DFF starts after the first price date).
    rf = daily_rf.reindex(px.index, method="ffill")
    rf = rf.bfill()
    rf = rf.fillna(0.0)
    rf.name = "rf"

    return px, rf


def _last_trading_day_of_year(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Return the last trading day of each calendar year present in index."""
    s = pd.Series(index, index=index)
    grouped = s.groupby(index.year).max()
    return pd.DatetimeIndex(grouped.values)


def backtest(prices: pd.DataFrame, rf: pd.Series) -> pd.DataFrame:
    """Run the 50/30/20 fixed-weight backtest.

    Parameters
    ----------
    prices : pd.DataFrame
        Adjusted close prices, one column per ticker (SPY, AGG, GLD).
    rf : pd.Series
        Daily simple risk-free return, same index as prices.

    Returns
    -------
    pd.DataFrame
        Index: trading days of the backtest window.
        Columns: 'ret', 'turnover', 'w_SPY', 'w_AGG', 'w_GLD'.
    """
    px = prices[TICKERS].sort_index()
    rf = rf.reindex(px.index).fillna(0.0)

    # Daily simple returns for each asset
    rets = px.pct_change().fillna(0.0)

    n = len(px)
    index = px.index

    # Determine rebalance days: last trading day of each calendar year.
    rebal_days = set(_last_trading_day_of_year(index))

    # State
    V = 1.0
    w = TARGET_WEIGHTS.copy()  # weights of SPY, AGG, GLD
    c = 1.0 - w.sum()  # cash weight (0 initially)

    out_ret = np.zeros(n)
    out_turnover = np.zeros(n)
    out_w = np.zeros((n, 3))

    for i in range(n):
        r = rets.iloc[i].values  # asset returns
        r_rf = float(rf.iloc[i])

        # --- Step 7a: value and weight update on non-rebalance days ---
        # V_t = V_{t-1} * ( sum_i w_i (1+r_i) + c (1+r_rf) )
        growth = float(np.dot(w, 1.0 + r)) + c * (1.0 + r_rf)
        V_new = V * growth

        # Drifted weights: w_i_t = (V_{t-1}/V_t) * w_i_{t-1} * (1+r_i)
        if V_new > 0:
            w_drift = (V / V_new) * w * (1.0 + r)
        else:
            w_drift = w.copy()
        c_drift = 1.0 - w_drift.sum()

        # --- Step 7b: rebalance if today is a rebalance day ---
        turnover_today = 0.0
        if index[i] in rebal_days:
            # Target weights
            w_target = TARGET_WEIGHTS.copy()
            # Trading cost = (s/2) * sum |w_target - w_drift| * V_new
            trade_frac = float(np.sum(np.abs(w_target - w_drift)))
            cost = (SPREAD / 2.0) * trade_frac * V_new
            # Deduct cost from cash; recompute post-trade value
            V_post = V_new - cost
            # Post-trade weights are target weights (cash weight = 0)
            w_post = w_target.copy()
            c_post = 1.0 - w_post.sum()  # = 0
            # Turnover = (1/2) * sum |w_target - w_drift|
            turnover_today = 0.5 * trade_frac

            # Daily return net of costs: (V_post / V) - 1
            if V > 0:
                out_ret[i] = V_post / V - 1.0
            else:
                out_ret[i] = 0.0

            V = V_post
            w = w_post
            c = c_post
        else:
            if V > 0:
                out_ret[i] = V_new / V - 1.0
            else:
                out_ret[i] = 0.0
            V = V_new
            w = w_drift
            c = c_drift

        out_turnover[i] = turnover_today
        out_w[i, :] = w

    result = pd.DataFrame(
        {
            "ret": out_ret,
            "turnover": out_turnover,
            "w_SPY": out_w[:, 0],
            "w_AGG": out_w[:, 1],
            "w_GLD": out_w[:, 2],
        },
        index=index,
    )
    return result
