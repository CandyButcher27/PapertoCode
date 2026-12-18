"""SPY/AGG/GLD equal-weight monthly-rebalanced portfolio backtest.

Implements the specification from the ISPEC: long-only, no leverage, equal
weights, monthly rebalance, 5 bps half-spread transaction cost, cash earning
the federal funds rate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantrag.data import prices as _prices, fred as _fred


TICKERS = ["SPY", "AGG", "GLD"]
W_TARGET = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])
SPREAD = 5e-4
BACKTEST_START = "2005-01-01"
BACKTEST_END = "2025-01-01"


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    """Load adjusted close prices and daily risk-free simple returns.

    Returns
    -------
    prices : pd.DataFrame
        Daily adjusted close prices for SPY, AGG, GLD, tz-naive DatetimeIndex.
    rf : pd.Series
        Daily risk-free simple return (from DFF, converted from annual percent).
    """
    px = _prices(TICKERS, BACKTEST_START, BACKTEST_END)
    px = px[TICKERS].copy()
    if px.index.tz is not None:
        px.index = px.index.tz_localize(None)
    px = px.sort_index()
    px = px.dropna(how="any")

    dff = _fred("DFF")
    if dff.index.tz is not None:
        dff.index = dff.index.tz_localize(None)
    dff = dff.sort_index()
    # DFF is annual rate in percent; convert to daily simple return.
    dff_daily = dff.astype(float) / 100.0 / 252.0
    # Reindex to trading days, forward-fill (and back-fill any leading NaN).
    rf = dff_daily.reindex(px.index, method="ffill")
    rf = rf.bfill().fillna(0.0)
    rf.name = "rf"
    return px, rf


def _monthly_rebalance_days(index: pd.DatetimeIndex) -> set:
    """First trading day of each calendar month."""
    if len(index) == 0:
        return set()
    periods = index.to_period("M")
    first_mask = np.empty(len(index), dtype=bool)
    first_mask[0] = True
    first_mask[1:] = periods[1:] != periods[:-1]
    return set(index[first_mask])


def backtest(prices: pd.DataFrame, rf: pd.Series) -> pd.DataFrame:
    """Run the equal-weight monthly-rebalanced backtest.

    Parameters
    ----------
    prices : pd.DataFrame
        Adjusted close prices, one column per ticker.
    rf : pd.Series
        Daily risk-free simple returns aligned to prices.index.

    Returns
    -------
    pd.DataFrame
        Index: trading days of the backtest window.
        Columns: 'ret', 'turnover', 'w_<TICKER>'.
    """
    # Restrict to backtest window.
    mask = (prices.index >= pd.Timestamp(BACKTEST_START)) & (
        prices.index < pd.Timestamp(BACKTEST_END)
    )
    px = prices.loc[mask].copy()
    rf_win = rf.reindex(px.index).fillna(0.0)

    tickers = list(px.columns)
    n = len(tickers)
    T = len(px)

    # Daily simple returns; first row is NaN -> treat as 0 (no drift on day 0).
    rets = px.pct_change().fillna(0.0).to_numpy(dtype=float)
    rf_arr = rf_win.to_numpy(dtype=float)

    w_target = np.array([1.0 / n] * n, dtype=float)

    rebal_days = _monthly_rebalance_days(px.index)

    # State
    v0 = 1.0
    holdings = w_target * v0
    cash = 0.0

    out_ret = np.zeros(T, dtype=float)
    out_to = np.zeros(T, dtype=float)
    out_w = np.zeros((T, n), dtype=float)

    prev_nav = v0

    for i in range(T):
        # 7a. cash accrues at FFR
        cash *= 1.0 + rf_arr[i]
        # 7b. holdings drift with realized returns
        holdings = holdings * (1.0 + rets[i])
        # 7c. universe mask (all listed) -> no-op

        # 7d. NAV
        nav = cash + holdings.sum()
        # 7e. weights
        weights = holdings / nav if nav > 0 else np.zeros(n)

        # 7f. rebalance
        if px.index[i] in rebal_days:
            w_new = w_target
            turnover = 0.5 * np.abs(w_new - weights).sum()
            cash = (1.0 - w_new.sum() - SPREAD * turnover) * nav
            holdings = w_new * nav
            weights = w_new
            out_to[i] = turnover

        # 7g. record
        out_w[i] = weights

        # daily portfolio return net of costs
        if i == 0:
            out_ret[i] = nav / v0 - 1.0
        else:
            out_ret[i] = nav / prev_nav - 1.0
        prev_nav = nav

    cols = ["ret", "turnover"] + [f"w_{t}" for t in tickers]
    df = pd.DataFrame(
        np.column_stack([out_ret, out_to, out_w]),
        index=px.index,
        columns=cols,
    )
    return df
