"""60/40 volatility-controlled portfolio (SPY/AGG/GLD + cash).

Implements the ISPEC: monthly-rebalanced, long-only, no-leverage 60/40
volatility-controlled portfolio with a 7% annualized volatility target,
11-day trailing volatility window, 5 bps trading costs, and cash earning
the daily risk-free rate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantrag.data import prices as _prices, fred as _fred


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
TICKERS = ["SPY", "AGG", "GLD"]
W_TGT = np.array([0.6, 0.4, 0.0])
SIGMA_TGT = 0.07
VOL_WINDOW = 11
ANN_FACTOR = np.sqrt(252)
TRADING_DAYS = 252
SPREAD = 0.0005
HALF_SPREAD = SPREAD / 2.0

BACKTEST_START = "2006-01-01"
BACKTEST_END = "2026-01-01"
# Warm-up: need at least VOL_WINDOW trading days of benchmark returns before
# the first rebalance.  Pull extra history so the first rebalance in the
# backtest window has a full window available.
WARMUP_START = "2005-10-01"


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_data() -> tuple[pd.DataFrame, pd.Series]:
    """Load adjusted close prices and daily risk-free returns.

    Returns
    -------
    prices : DataFrame
        Daily adjusted close prices for SPY, AGG, GLD, tz-naive DatetimeIndex,
        covering the backtest window plus warm-up history.
    rf : Series
        Daily risk-free simple return, same index as prices.
    """
    px = _prices(TICKERS, WARMUP_START, BACKTEST_END)
    px = px.sort_index()
    if px.index.tz is not None:
        px.index = px.index.tz_localize(None)
    px = px[~px.index.duplicated(keep="last")]

    dff = _fred("DFF")
    dff = dff.sort_index()
    if dff.index.tz is not None:
        dff.index = dff.index.tz_localize(None)
    dff = dff[~dff.index.duplicated(keep="last")]

    # DFF is an annualized rate in percent.  Convert to a daily simple rate.
    # Forward-fill onto the price index (FRED publishes on business days but
    # may lag holidays).
    dff_daily = dff.reindex(px.index, method="ffill")
    rf = dff_daily.astype(float) / 100.0 / TRADING_DAYS
    rf = rf.fillna(0.0)
    rf.name = "rf"

    return px, rf


# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------
def backtest(prices: pd.DataFrame, rf: pd.Series) -> pd.DataFrame:
    """Run the 60/40 volatility-controlled backtest.

    Parameters
    ----------
    prices : DataFrame
        Adjusted close prices, one column per ticker.
    rf : Series
        Daily risk-free simple return.

    Returns
    -------
    DataFrame with columns 'ret', 'turnover', 'w_SPY', 'w_AGG', 'w_GLD'.
    """
    px = prices[TICKERS].copy()
    px = px.sort_index()
    if px.index.tz is not None:
        px.index = px.index.tz_localize(None)

    rf = rf.reindex(px.index).fillna(0.0).astype(float)

    # Daily simple returns for each asset.
    rets = px.pct_change().fillna(0.0)

    # Benchmark daily returns (fixed 60/40 weights, no cash) for vol estimation.
    bench_ret = (rets * W_TGT).sum(axis=1)

    # Identify rebalance days: last trading day of each month.
    idx = px.index
    month_key = idx.to_period("M")
    is_last_of_month = np.zeros(len(idx), dtype=bool)
    # A day is the last trading day of its month if the next day is in a
    # different month (or it's the final observation).
    for i in range(len(idx) - 1):
        if month_key[i] != month_key[i + 1]:
            is_last_of_month[i] = True
    if len(idx) > 0:
        is_last_of_month[-1] = True

    # Restrict to the backtest window.
    bt_mask = (idx >= pd.Timestamp(BACKTEST_START)) & (idx < pd.Timestamp(BACKTEST_END))
    bt_idx = idx[bt_mask]

    # We need to run the simulation from the start of the price history so that
    # the volatility window is warm by the time the backtest window begins.
    # But the harness requires causality: output on overlapping dates must be
    # identical when prices/rf are truncated.  Since the strategy only uses
    # trailing data, running from the beginning of the provided prices is fine.
    n = len(idx)

    # State
    V = 1.0
    w = W_TGT.copy()  # noncash weights
    cash_w = 1.0 - w.sum()

    ret_out = np.zeros(n)
    turnover_out = np.zeros(n)
    w_out = np.zeros((n, 3))

    # Precompute rolling std of benchmark returns (population std, ddof=0).
    # Use trailing window of VOL_WINDOW days.
    bench_std = bench_ret.rolling(VOL_WINDOW, min_periods=VOL_WINDOW).std(ddof=0)

    for i in range(n):
        r_i = rets.iloc[i].values  # asset returns today
        rf_i = float(rf.iloc[i])

        # --- Step 4a: non-rebalance-day update (always applied first) ---
        # Portfolio value update
        growth = float(np.dot(w, 1.0 + r_i)) + cash_w * (1.0 + rf_i)
        V_new = V * growth

        # Drifted weights
        if V_new > 0:
            w_drift = (V / V_new) * w * (1.0 + r_i)
            cash_drift = (V / V_new) * cash_w * (1.0 + rf_i)
        else:
            w_drift = w.copy()
            cash_drift = cash_w

        V = V_new
        w = w_drift
        cash_w = cash_drift

        # --- Step 4b/4c/4d: rebalance if last trading day of month ---
        if is_last_of_month[i]:
            # Estimated benchmark volatility (annualized).
            sigma_est = bench_std.iloc[i]
            if np.isnan(sigma_est):
                sigma_est = 0.0

            if sigma_est > SIGMA_TGT and sigma_est > 0:
                scale = SIGMA_TGT / sigma_est
                w_hat = scale * W_TGT
                cash_target = 1.0 - scale
            else:
                w_hat = W_TGT.copy()
                cash_target = 0.0

            # Ensure long-only / no-leverage (should hold by construction).
            w_hat = np.maximum(w_hat, 0.0)
            if w_hat.sum() > 1.0:
                w_hat = w_hat / w_hat.sum()
            cash_target = max(0.0, 1.0 - w_hat.sum())

            # Total traded fraction (noncash).
            traded = float(np.sum(np.abs(w_hat - w)))

            # Trading cost deducted from cash.
            cost = HALF_SPREAD * traded * V
            V = V - cost

            # Post-trade weights: noncash weights are set to w_hat, cash
            # absorbs the cost.
            w = w_hat.copy()
            cash_w = max(0.0, 1.0 - w.sum())

            # Turnover recorded for this rebalance.
            turnover_out[i] = 0.5 * traded

        # Record end-of-day weights and return.
        w_out[i] = w
        if i > 0:
            ret_out[i] = V / V_prev - 1.0 if V_prev > 0 else 0.0
        else:
            ret_out[i] = 0.0
        V_prev = V

    out = pd.DataFrame(
        {
            "ret": ret_out,
            "turnover": turnover_out,
            "w_SPY": w_out[:, 0],
            "w_AGG": w_out[:, 1],
            "w_GLD": w_out[:, 2],
        },
        index=idx,
    )

    # Restrict output to the backtest window.
    out = out.loc[bt_idx]
    return out
