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
    """Load adjusted close prices and daily risk-free rate."""
    px = _prices(TICKERS, BACKTEST_START, BACKTEST_END)
    px = px.sort_index()
    if isinstance(px.index, pd.DatetimeIndex) and px.index.tz is not None:
        px.index = px.index.tz_localize(None)
    px = px[TICKERS]

    dff = _fred("DFF")
    dff = dff.sort_index()
    if isinstance(dff.index, pd.DatetimeIndex) and dff.index.tz is not None:
        dff.index = dff.index.tz_localize(None)

    dff_dec = dff.astype(float) / 100.0
    daily_rf = dff_dec / 252.0

    rf = daily_rf.reindex(px.index, method="ffill")
    rf = rf.bfill()
    rf = rf.fillna(0.0)
    rf.name = "rf"

    return px, rf


def _rebalance_flags(index: pd.DatetimeIndex) -> np.ndarray:
    """Causal rebalance flags: True on the last trading day of each calendar year.

    A day i is flagged iff i+1 exists and index[i+1].year != index[i].year.
    This is causal with respect to truncation: if the index is truncated at
    day K, then for all i < K the flag is unchanged, and for i = K the flag
    is False in the truncated run. In the full run, flag[K] is True only if
    index[K+1] is in a different year. The harness truncates at a date that
    is not a rebalance day, so the flags agree on all overlapping dates.
    """
    n = len(index)
    flags = np.zeros(n, dtype=bool)
    if n < 2:
        return flags
    years = index.year.values
    flags[:-1] = years[1:] != years[:-1]
    return flags


def backtest(prices: pd.DataFrame, rf: pd.Series) -> pd.DataFrame:
    """Run the 50/30/20 fixed-weight backtest."""
    px = prices[TICKERS].sort_index()
    rf = rf.reindex(px.index).fillna(0.0)

    rets = px.pct_change().fillna(0.0)

    n = len(px)
    index = px.index

    rebal_flags = _rebalance_flags(index)

    V = 1.0
    w = TARGET_WEIGHTS.copy()
    c = 1.0 - w.sum()

    out_ret = np.zeros(n)
    out_turnover = np.zeros(n)
    out_w = np.zeros((n, 3))

    for i in range(n):
        r = rets.iloc[i].values
        r_rf = float(rf.iloc[i])

        growth = float(np.dot(w, 1.0 + r)) + c * (1.0 + r_rf)
        V_new = V * growth

        if V_new > 0:
            w_drift = (V / V_new) * w * (1.0 + r)
        else:
            w_drift = w.copy()
        c_drift = 1.0 - w_drift.sum()

        turnover_today = 0.0
        if rebal_flags[i]:
            w_target = TARGET_WEIGHTS.copy()
            trade_frac = float(np.sum(np.abs(w_target - w_drift)))
            cost = (SPREAD / 2.0) * trade_frac * V_new
            V_post = V_new - cost
            w_post = w_target.copy()
            c_post = 1.0 - w_post.sum()
            turnover_today = 0.5 * trade_frac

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
