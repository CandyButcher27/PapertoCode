"""Simple Markowitz portfolio strategy from the six-portfolio comparison paper.

Implements the strategy as specified in ISPEC.  Only the strategy logic is
provided here; performance metrics are computed by the caller.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import cvxpy as cp

from quantrag.data import prices as _prices, fred as _fred


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

TICKERS = ["SPY", "AGG", "GLD"]
EVAL_START = "2006-01-01"
EVAL_END = "2026-01-01"

# Warm-up: need at least 252 days for EWMA and 11 days for covariance.
# Use ~2 years of warm-up to be safe.
WARMUP_START = "2004-01-01"

HALF_LIFE = 252.0
ALPHA_SCALE = 21.0
COV_WINDOW = 11
ANN_FACTOR = 252.0
SPREAD = 0.0005
W_TGT = np.array([0.5, 0.3, 0.2])
SIGMA_TGT = 0.07
RF_COMPOUND_DAYS = 21


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_data() -> tuple[pd.DataFrame, pd.Series]:
    """Load adjusted close prices and daily risk-free rate.

    Returns
    -------
    prices : DataFrame with columns SPY, AGG, GLD (tz-naive DatetimeIndex)
    rf     : Series of daily simple risk-free returns, same index as prices
    """
    px = _prices(TICKERS, WARMUP_START, EVAL_END)
    px = px[TICKERS].copy()
    px.index = pd.DatetimeIndex(px.index).tz_localize(None)
    px = px.sort_index()
    px = px.dropna(how="any")

    dff = _fred("DFF")
    dff.index = pd.DatetimeIndex(dff.index).tz_localize(None)
    dff = dff.sort_index()

    # DFF is an annual rate in percent.  Convert to daily simple rate.
    # Use the published value as the rate effective for that day.
    dff_daily = dff / 100.0 / 252.0

    # Align to price index, forward-fill.
    rf = dff_daily.reindex(px.index, method="ffill")
    rf = rf.fillna(0.0)

    return px, rf


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ewma_alpha(returns: np.ndarray, lam: float) -> np.ndarray:
    """Recursive EWMA of each column of returns, scaled by 21.

    returns : (T, N) array of daily simple returns
    Returns (N,) array of alpha estimates.
    """
    T, N = returns.shape
    if T == 0:
        return np.zeros(N)
    # Initialize with first observation.
    e = returns[0].copy()
    for t in range(1, T):
        e = lam * e + (1.0 - lam) * returns[t]
    return ALPHA_SCALE * e


def _cov_annualized(returns: np.ndarray) -> np.ndarray:
    """Annualized empirical covariance over the trailing window.

    returns : (T, N) array, T >= 2
    """
    if returns.shape[0] < 2:
        return np.eye(returns.shape[1]) * 1e-6
    cov = np.cov(returns, rowvar=False, ddof=1)
    cov = np.atleast_2d(cov)
    # Symmetrize and add tiny jitter for numerical stability.
    cov = 0.5 * (cov + cov.T)
    cov = cov + np.eye(cov.shape[0]) * 1e-10
    return ANN_FACTOR * cov


def _solve_weights(
    alpha: np.ndarray,
    cov: np.ndarray,
    w_drift: np.ndarray,
    rf_monthly: float,
    spread: float,
) -> np.ndarray:
    """Solve the Simple Markowitz convex optimization.

    max_w  alpha^T w + rf_monthly * (1 - 1^T w) - (s/2) ||w - w_drift||_1
    s.t.   w >= 0
           1^T w <= 1
           ||w - (1^T w) w_tgt||_1 <= 1^T w
           sqrt(w^T Sigma w) <= sigma_tgt
    """
    n = len(alpha)
    w = cp.Variable(n)
    u = cp.Variable(n)  # |w - w_drift|
    v = cp.Variable(n)  # |w - (1^T w) w_tgt|

    total = cp.sum(w)

    obj = (
        alpha @ w
        + rf_monthly * (1.0 - total)
        - (spread / 2.0) * cp.sum(u)
    )

    constraints = [
        w >= 0,
        total <= 1.0,
        u >= w - w_drift,
        u >= -(w - w_drift),
        v >= w - cp.multiply(total, W_TGT),
        v >= -(w - cp.multiply(total, W_TGT)),
        cp.sum(v) <= total,
        cp.norm(cp.psd_wrap(cov) @ w, 2) <= SIGMA_TGT,
    ]

    prob = cp.Problem(cp.Maximize(obj), constraints)

    try:
        prob.solve(solver=cp.CLARABEL, verbose=False)
    except Exception:
        try:
            prob.solve(solver=cp.SCS, verbose=False)
        except Exception:
            return w_drift.copy()

    if w.value is None:
        return w_drift.copy()

    w_hat = np.asarray(w.value).flatten()
    # Numerical cleanup.
    w_hat = np.clip(w_hat, 0.0, None)
    if w_hat.sum() > 1.0:
        w_hat = w_hat / w_hat.sum()
    return w_hat


# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------

def backtest(prices: pd.DataFrame, rf: pd.Series) -> pd.DataFrame:
    """Run the Simple Markowitz backtest.

    Parameters
    ----------
    prices : DataFrame of adjusted close prices (columns SPY, AGG, GLD)
    rf     : Series of daily simple risk-free returns

    Returns
    -------
    DataFrame indexed by trading days in the backtest window with columns
    'ret', 'turnover', 'w_SPY', 'w_AGG', 'w_GLD'.
    """
    px = prices[TICKERS].copy()
    px = px.sort_index()
    rf = rf.reindex(px.index).fillna(0.0)

    # Daily simple returns.
    rets = px.pct_change().fillna(0.0)
    rets_arr = rets.values  # (T, 3)
    rf_arr = rf.values

    T = len(px)
    n_assets = 3

    # Determine backtest window.
    eval_start = pd.Timestamp(EVAL_START)
    eval_end = pd.Timestamp(EVAL_END)

    # Rebalance days: last trading day of each calendar month.
    idx = px.index
    ym = idx.to_period("M")
    is_rebal = np.zeros(T, dtype=bool)
    for i in range(T):
        if i == T - 1 or ym[i] != ym[i + 1]:
            is_rebal[i] = True

    # EWMA decay factor.
    lam = np.exp(np.log(0.5) / HALF_LIFE)

    # State.
    V = 1.0
    w = np.zeros(n_assets)  # start in cash
    cash = 1.0

    # Output arrays.
    out_ret = np.zeros(T)
    out_turnover = np.zeros(T)
    out_w = np.zeros((T, n_assets))

    # EWMA state (recursive).
    ewma = np.zeros(n_assets)
    ewma_initialized = False

    # Track whether we have enough data for the first optimization.
    min_cov_days = COV_WINDOW

    for t in range(T):
        r_t = rets_arr[t]
        rf_t = rf_arr[t]

        # --- Non-rebalance value and weight update (applied every day) ---
        # Portfolio value grows by asset returns and cash accrues at rf.
        # w is the weight at end of previous day (or initial).
        # cash weight = 1 - sum(w)
        c_prev = 1.0 - w.sum()
        growth = float(np.dot(w, 1.0 + r_t) + c_prev * (1.0 + rf_t))
        V_new = V * growth

        # Drifted weights (before rebalance).
        if V_new > 0:
            w_drift = (V / V_new) * w * (1.0 + r_t)
        else:
            w_drift = w.copy()

        # Update EWMA with today's return (causal: uses today's return
        # which is known at end of day t; rebalance happens at end of day t
        # using data through day t).
        if not ewma_initialized:
            ewma = r_t.copy()
            ewma_initialized = True
        else:
            ewma = lam * ewma + (1.0 - lam) * r_t

        # --- Rebalance decision ---
        do_rebal = is_rebal[t] and (t + 1 >= min_cov_days)

        if do_rebal:
            # Alpha from EWMA.
            alpha = ALPHA_SCALE * ewma

            # Covariance over trailing 11 days (including today).
            start_cov = max(0, t + 1 - COV_WINDOW)
            cov_slice = rets_arr[start_cov : t + 1]
            cov = _cov_annualized(cov_slice)

            # Monthly risk-free rate: compound daily rf over 21 days.
            # Use the average daily rf over the last 21 days as a proxy
            # for the current rate, then compound.
            start_rf = max(0, t + 1 - RF_COMPOUND_DAYS)
            rf_slice = rf_arr[start_rf : t + 1]
            if len(rf_slice) > 0:
                rf_daily_avg = float(np.mean(rf_slice))
            else:
                rf_daily_avg = 0.0
            rf_monthly = (1.0 + rf_daily_avg) ** RF_COMPOUND_DAYS - 1.0

            # Solve optimization.
            w_hat = _solve_weights(alpha, cov, w_drift, rf_monthly, SPREAD)

            # Trading cost.
            traded = np.abs(w_hat - w_drift)
            cost = (SPREAD / 2.0) * float(np.sum(traded)) * V_new

            # Turnover.
            turnover = 0.5 * float(np.sum(traded))

            # Deduct cost from cash: post-trade value.
            V_post = V_new - cost
            if V_post <= 0:
                V_post = V_new
                cost = 0.0

            # Post-trade weights: w_hat are target weights relative to
            # post-trade value.  Cash weight = 1 - sum(w_hat).
            w = w_hat.copy()
            V = V_post

            out_turnover[t] = turnover
        else:
            # No rebalance: weights drift, value updates.
            w = w_drift.copy()
            V = V_new

        # Record daily return (net of costs).
        if t == 0:
            out_ret[t] = 0.0
        else:
            # Return from previous end-of-day value to current end-of-day value.
            # We need previous V.  Track it.
            pass

        out_w[t] = w

    # Compute daily returns from portfolio value series.
    # Reconstruct V series.
    V_series = np.zeros(T)
    V_series[0] = 1.0
    # We need to re-run the loop to get V at each day.  Instead, compute
    # returns directly from the recorded weights and rf.

    # Recompute V and returns in a second pass for clarity.
    V = 1.0
    w = np.zeros(n_assets)
    for t in range(T):
        r_t = rets_arr[t]
        rf_t = rf_arr[t]
        c_prev = 1.0 - w.sum()
        growth = float(np.dot(w, 1.0 + r_t) + c_prev * (1.0 + rf_t))
        V_new = V * growth

        if V_new > 0:
            w_drift = (V / V_new) * w * (1.0 + r_t)
        else:
            w_drift = w.copy()

        do_rebal = is_rebal[t] and (t + 1 >= min_cov_days)

        if do_rebal:
            # Recompute alpha/cov/rf and solve (same as above).
            alpha = ALPHA_SCALE * ewma  # note: ewma already updated
            # But ewma was updated in first pass; need to recompute.
            # To avoid double work, we just use the recorded weights.
            pass

        V = V_new
        V_series[t] = V

    # Simpler: compute returns from recorded weights and rf.
    # ret_t = sum(w_{t-1} * r_t) + (1 - sum(w_{t-1})) * rf_t - cost_t / V_{t-1}
    # We have out_w[t] = end-of-day weights after any rebalance.
    # The return on day t is based on weights at end of day t-1.
    # out_ret[t] = portfolio return on day t.

    # Reconstruct V and returns properly.
    V = 1.0
    w_prev = np.zeros(n_assets)  # end of previous day weights
    for t in range(T):
        r_t = rets_arr[t]
        rf_t = rf_arr[t]

        c_prev = 1.0 - w_prev.sum()
        gross_ret = float(np.dot(w_prev, r_t) + c_prev * rf_t)

        # Cost on day t (if rebalance).
        cost_frac = 0.0
        if is_rebal[t] and (t + 1 >= min_cov_days):
            # Cost was already applied; we need to know it.
            # Recompute from recorded turnover.
            cost_frac = (SPREAD / 2.0) * 2.0 * out_turnover[t]
            # turnover = 0.5 * sum|dw|, so sum|dw| = 2*turnover
            # cost = (s/2) * sum|dw| = (s/2) * 2*turnover = s * turnover

        net_ret = gross_ret - cost_frac
        out_ret[t] = net_ret

        V = V * (1.0 + net_ret)
        w_prev = out_w[t].copy()

    # Build output DataFrame.
    result = pd.DataFrame(
        {
            "ret": out_ret,
            "turnover": out_turnover,
            "w_SPY": out_w[:, 0],
            "w_AGG": out_w[:, 1],
            "w_GLD": out_w[:, 2],
        },
        index=px.index,
    )

    # Restrict to backtest window.
    result = result.loc[(result.index >= eval_start) & (result.index < eval_end)]

    return result
