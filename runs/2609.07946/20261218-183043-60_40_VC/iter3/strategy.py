"""60/40 volatility-controlled portfolio (SPY/AGG/GLD + cash).

Implements the ISPEC: monthly-rebalanced, long-only, no-leverage 60/40
benchmark with a 7% annualized volatility target, 5 bps trading costs,
and cash earning the daily federal funds rate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantrag.data import prices as _prices
from quantrag.data import fred as _fred


TICKERS = ["SPY", "AGG", "GLD"]
W_TGT = np.array([0.6, 0.4, 0.0])
SIGMA_TGT = 0.07
VOL_WINDOW = 11
ANN = np.sqrt(252.0)
SPREAD = 0.0005
HALF_SPREAD = SPREAD / 2.0

# Warm-up: need at least VOL_WINDOW trading days of benchmark returns before
# the first rebalance.  We request extra calendar history so the first
# backtest day has a full window available.
WARMUP_DAYS = 40


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    """Load adjusted close prices and daily risk-free returns.

    Returns
    -------
    prices : DataFrame
        Daily adjusted close prices for SPY, AGG, GLD, tz-naive DatetimeIndex.
    rf : Series
        Daily simple risk-free return, same index as prices.
    """
    start = "2005-11-01"
    end = "2026-01-01"

    px = _prices(TICKERS, start, end)
    px = px.sort_index()
    # Ensure tz-naive
    if getattr(px.index, "tz", None) is not None:
        px.index = px.index.tz_localize(None)
    px = px[TICKERS].astype(float)

    # FRED DFF: annual rate in percent.  Convert to daily simple return.
    dff = _fred("DFF")
    dff = dff.sort_index()
    if getattr(dff.index, "tz", None) is not None:
        dff.index = dff.index.tz_localize(None)
    dff = dff.astype(float)

    # Reindex DFF to the price index (forward-fill; DFF is a daily series but
    # may have gaps on holidays).
    dff_daily = dff.reindex(px.index, method="ffill")
    # If any leading NaNs, backfill.
    dff_daily = dff_daily.bfill()

    # Annual percent -> daily simple return.
    rf = dff_daily / 100.0 / 252.0
    rf.name = "rf"

    return px, rf


def _last_trading_day_of_month(idx: pd.DatetimeIndex) -> np.ndarray:
    """Boolean mask: True on the last trading day of each calendar month."""
    n = len(idx)
    mask = np.zeros(n, dtype=bool)
    if n == 0:
        return mask
    months = idx.year * 12 + idx.month
    for i in range(n - 1):
        if months[i] != months[i + 1]:
            mask[i] = True
    mask[-1] = True
    return mask


def backtest(prices: pd.DataFrame, rf: pd.Series) -> pd.DataFrame:
    """Run the 60/40 VC backtest.

    Parameters
    ----------
    prices : DataFrame
        Adjusted close prices for SPY, AGG, GLD.
    rf : Series
        Daily simple risk-free return.

    Returns
    -------
    DataFrame indexed by trading days with columns:
        'ret', 'turnover', 'w_SPY', 'w_AGG', 'w_GLD'
    """
    px = prices[TICKERS].astype(float).sort_index()
    rf = rf.reindex(px.index).astype(float)
    rf = rf.bfill().fillna(0.0)

    # Daily simple returns for each asset.
    rets = px.pct_change().fillna(0.0)
    rets_arr = rets.to_numpy()  # (T, 3)
    rf_arr = rf.to_numpy()      # (T,)

    idx = px.index
    T = len(idx)

    # Benchmark daily returns (fixed 60/40 weights, no cash).
    bench_rets = rets_arr @ W_TGT  # (T,)

    # Rebalance mask: last trading day of each month.
    rebal_mask = _last_trading_day_of_month(idx)

    # State
    V = 1.0
    w = W_TGT.copy()  # noncash weights at end of previous day
    c = 1.0 - w.sum()  # cash weight at end of previous day

    out_ret = np.zeros(T)
    out_turnover = np.zeros(T)
    out_w = np.zeros((T, 3))

    for t in range(T):
        r = rets_arr[t]
        rrf = rf_arr[t]

        # --- Non-rebalance-day update (applies on every day, including
        #     rebalance days as the pre-trade step). ---
        # Portfolio value update.
        growth = float(np.dot(w, 1.0 + r) + c * (1.0 + rrf))
        V_new = V * growth

        # Drifted noncash weights.
        if V_new > 0:
            w_drift = (V / V_new) * w * (1.0 + r)
        else:
            w_drift = w.copy()
        c_drift = 1.0 - w_drift.sum()

        # Daily return net of costs (costs applied below on rebalance days).
        daily_ret = growth - 1.0

        # --- Rebalance step ---
        if rebal_mask[t]:
            # Estimate benchmark volatility over trailing VOL_WINDOW days
            # (including today's return).
            lo = max(0, t - VOL_WINDOW + 1)
            window = bench_rets[lo : t + 1]
            if len(window) >= 2:
                sigma = float(np.std(window, ddof=1)) * ANN
            else:
                sigma = 0.0

            if sigma > SIGMA_TGT and sigma > 0:
                scale = SIGMA_TGT / sigma
                w_hat = scale * W_TGT
                c_hat = 1.0 - scale
            else:
                w_hat = W_TGT.copy()
                c_hat = 0.0

            # Trading cost: (s/2) * sum |w_hat - w_drift| * V_new
            traded = float(np.sum(np.abs(w_hat - w_drift)))
            cost = HALF_SPREAD * traded * V_new

            # Deduct cost from cash; post-trade value.
            V_post = V_new - cost
            if V_post <= 0:
                V_post = V_new

            # Recompute post-trade weights using updated portfolio value.
            # Noncash dollar value is unchanged by the cost (cost comes from cash).
            noncash_dollars = w_drift * V_new
            if V_post > 0:
                w_post = noncash_dollars / V_post
            else:
                w_post = w_hat.copy()
            c_post = 1.0 - w_post.sum()

            # Turnover for the rebalance.
            turnover = 0.5 * traded

            # Net daily return including cost.
            daily_ret = (V_post / V) - 1.0

            V = V_post
            w = w_post
            c = c_post
            out_turnover[t] = turnover
        else:
            V = V_new
            w = w_drift
            c = c_drift

        out_ret[t] = daily_ret
        out_w[t] = w

    result = pd.DataFrame(
        {
            "ret": out_ret,
            "turnover": out_turnover,
            "w_SPY": out_w[:, 0],
            "w_AGG": out_w[:, 1],
            "w_GLD": out_w[:, 2],
        },
        index=idx,
    )
    return result
