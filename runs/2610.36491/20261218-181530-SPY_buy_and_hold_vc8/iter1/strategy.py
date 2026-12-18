"""SPY Buy-and-hold with 8% volatility control (vc8%) strategy.

Implements the specification from the paper:
- Base portfolio: 100% SPY (buy-and-hold).
- Monthly rebalance with volatility-control overlay targeting 8% annual vol.
- Covariance estimated via statistical factor model (EM algorithm, App. A).
- Transaction costs 5 bps on turnover.
- Cash earns the federal funds rate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantrag.data import prices as _prices, fred as _fred


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
SIGMA_TGT = 0.08          # 8% annual target volatility
KAPPA = 5e-4              # 5 bps transaction cost
H_MIN = 126               # minimum history (trading days)
H_VAR = 42                # EWMA half-life for variances
H_COV = 126               # EWMA half-life for correlations
K_FACTORS = 10            # number of statistical factors
EM_TOL = 1e-6             # EM convergence tolerance
EM_MAX_ITER = 200         # safety cap on EM iterations
WINSOR_SIGMA = 3.0        # winsorization threshold (std devs)
ANN = 252                 # annualization factor

BACKTEST_START = "2005-01-01"
BACKTEST_END = "2025-01-01"
WARMUP_START = "2003-01-01"   # extra history for covariance estimation


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_data() -> tuple[pd.DataFrame, pd.Series]:
    """Load SPY adjusted close prices and the daily risk-free return.

    Returns
    -------
    prices : DataFrame
        Daily adjusted close for SPY, tz-naive DatetimeIndex, covering the
        backtest window plus warm-up history.
    rf : Series
        Daily simple risk-free return, same index as prices.
    """
    px = _prices(["SPY"], WARMUP_START, BACKTEST_END)
    if isinstance(px, pd.Series):
        px = px.to_frame("SPY")
    px = px.sort_index()
    if px.index.tz is not None:
        px.index = px.index.tz_localize(None)

    # Federal funds rate (annualized, in percent) -> daily simple return.
    ffr = _fred("DFF")
    ffr = ffr.sort_index()
    if ffr.index.tz is not None:
        ffr.index = ffr.index.tz_localize(None)

    # Reindex FFR to the price index (forward-fill), then convert to daily.
    ffr_daily = ffr.reindex(px.index, method="ffill")
    ffr_daily = ffr_daily.ffill().bfill()
    rf = (1.0 + ffr_daily / 100.0) ** (1.0 / ANN) - 1.0
    rf.name = "rf"

    return px, rf


# ---------------------------------------------------------------------------
# Factor-model covariance estimation (Appendix A)
# ---------------------------------------------------------------------------
def _ewma_vol(returns: np.ndarray, halflife: float) -> np.ndarray:
    """EWMA volatility estimate for each column of `returns` (T x n).

    Returns the volatility estimate at the last observation.
    """
    T, n = returns.shape
    lam = 0.5 ** (1.0 / halflife)
    # weights: most recent gets weight 1, older gets lam^age
    ages = np.arange(T - 1, -1, -1)
    w = lam ** ages
    w = w / w.sum()
    # weighted mean (assume ~0) and weighted second moment
    m = (w[:, None] * returns).sum(axis=0)
    var = (w[:, None] * (returns - m) ** 2).sum(axis=0)
    return np.sqrt(np.maximum(var, 1e-12))


def _ewma_weights(T: int, halflife: float) -> np.ndarray:
    lam = 0.5 ** (1.0 / halflife)
    ages = np.arange(T - 1, -1, -1)
    w = lam ** ages
    return w / w.sum()


def _factor_model_cov(returns: np.ndarray) -> np.ndarray:
    """Estimate covariance via statistical factor model (App. A).

    Parameters
    ----------
    returns : (T, n) array of daily returns, most recent last.

    Returns
    -------
    Sigma : (n, n) covariance matrix.
    """
    T, n = returns.shape
    if T < 2 or n < 1:
        return np.eye(n) * 1e-6

    # 1. EWMA volatility estimates -> D_sigma
    sigma_hat = _ewma_vol(returns, H_VAR)
    D_sigma = np.diag(sigma_hat)

    # 2. Winsorize returns at +/- WINSOR_SIGMA * sigma_hat, then standardize.
    R = returns.copy()
    for j in range(n):
        s = sigma_hat[j]
        if s > 0:
            R[:, j] = np.clip(R[:, j], -WINSOR_SIGMA * s, WINSOR_SIGMA * s)
    R_tilde = R / sigma_hat[None, :]

    # 3. EWMA weighting matrix W_t (diagonal).
    w = _ewma_weights(T, H_COV)

    # 4. Weighted second-moment matrix S = R_tilde^T W R_tilde.
    S = (R_tilde * w[:, None]).T @ R_tilde

    # 5. Normalize to correlation matrix C.
    d_S = np.sqrt(np.maximum(np.diag(S), 1e-12))
    C = S / np.outer(d_S, d_S)
    # Symmetrize and clip to valid correlation range.
    C = 0.5 * (C + C.T)
    np.fill_diagonal(C, 1.0)

    # 6. Eigen-decompose C = Q Lambda Q^T.
    eigvals, eigvecs = np.linalg.eigh(C)
    # Sort descending.
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    eigvals = np.maximum(eigvals, 1e-12)

    k = min(K_FACTORS, n)
    Q_k = eigvecs[:, :k]
    Lam_k = eigvals[:k]

    # 7. Initialize F0 = Q_k Lambda_k^{1/2}, D0 = diag(C - F0 F0^T).
    F0 = Q_k * np.sqrt(Lam_k)[None, :]
    D0 = np.diag(C - F0 @ F0.T)
    D0 = np.maximum(D0, 1e-8)

    # 8. EM iterations.
    F = F0.copy()
    D = D0.copy()
    for _ in range(EM_MAX_ITER):
        D_inv = 1.0 / D
        # E-step
        # G = (I_k + F^T D^{-1} F)^{-1}
        FtDinvF = (F.T * D_inv[None, :]) @ F
        G = np.linalg.inv(np.eye(k) + FtDinvF)
        # L = G F^T D^{-1}
        L = G @ (F.T * D_inv[None, :])
        # M_rf = C L^T
        M_rf = C @ L.T
        # M_ff = L C L^T + G
        M_ff = L @ C @ L.T + G

        # M-step
        F_new = M_rf @ np.linalg.inv(M_ff)
        # D_new = diag(C - 2 M_rf F_new^T + F_new M_ff F_new^T)
        D_new = np.diag(C - 2.0 * M_rf @ F_new.T + F_new @ M_ff @ F_new.T)
        D_new = np.maximum(D_new, 1e-8)

        # Convergence check.
        dF = np.linalg.norm(F_new - F) / max(np.linalg.norm(F), 1e-12)
        dD = np.linalg.norm(D_new - D) / max(np.linalg.norm(D), 1e-12)
        F, D = F_new, D_new
        if dF < EM_TOL and dD < EM_TOL:
            break

    # 9. Rescale to original volatility scale.
    F_scaled = D_sigma @ F
    D_scaled = D_sigma @ np.diag(D) @ D_sigma

    Sigma = F_scaled @ F_scaled.T + D_scaled
    # Symmetrize for numerical safety.
    Sigma = 0.5 * (Sigma + Sigma.T)
    return Sigma


# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------
def backtest(prices: pd.DataFrame, rf: pd.Series) -> pd.DataFrame:
    """Run the SPY buy-and-hold vc8% backtest.

    Parameters
    ----------
    prices : DataFrame
        Adjusted close prices, one column per ticker.
    rf : Series
        Daily simple risk-free return, same index as prices.

    Returns
    -------
    DataFrame with columns 'ret', 'turnover', 'w_<TICKER>'.
    """
    # Align rf to prices index.
    rf = rf.reindex(prices.index).fillna(0.0)

    # Restrict to backtest window.
    mask = (prices.index >= pd.Timestamp(BACKTEST_START)) & (
        prices.index < pd.Timestamp(BACKTEST_END)
    )
    bt_index = prices.index[mask]
    if len(bt_index) == 0:
        return pd.DataFrame(
            columns=["ret", "turnover"] + [f"w_{c}" for c in prices.columns]
        )

    # Full price history (including warm-up) for covariance estimation.
    full_px = prices.sort_index()
    tickers = list(full_px.columns)
    n = len(tickers)

    # Daily returns on the full history.
    full_ret = full_px.pct_change().fillna(0.0)

    # Locate the first backtest day in the full index.
    start_loc = full_px.index.get_loc(bt_index[0])

    # Determine rebalance days: first trading day of each calendar month
    # within the backtest window.
    bt_dates = pd.Series(bt_index, index=bt_index)
    month_key = bt_dates.dt.to_period("M")
    is_rebal = month_key.ne(month_key.shift(1)).values  # first day of month

    # State: dollar holdings in each asset, cash, NAV.
    # Initialize on the day before the first backtest day (or at first day).
    # We start fully in cash on the day before the first backtest day, then
    # the first rebalance invests.
    h = np.zeros(n, dtype=float)
    c = 1.0
    v = 1.0

    # We need the previous day's return to drift holdings.  On the first
    # backtest day, we use the return from the day before (which is in the
    # warm-up history).
    prev_ret = full_ret.iloc[start_loc - 1].values if start_loc > 0 else np.zeros(n)
    prev_rf = rf.iloc[0] if len(rf) > 0 else 0.0

    out_ret = np.zeros(len(bt_index))
    out_to = np.zeros(len(bt_index))
    out_w = np.zeros((len(bt_index), n))

    for i, dt in enumerate(bt_index):
        # 9a. Accrue cash at the risk-free rate (using previous day's rf).
        c = c * (1.0 + prev_rf)
        # 9b. Apply asset returns to holdings.
        h = h * (1.0 + prev_ret)

        # 9c. Universe mask: SPY must have >= H_MIN days of history.
        # SPY is available for the entire window, so no masking needed.
        # (We keep the general structure for clarity.)

        # 9d. NAV.
        v = h.sum() + c
        if v <= 0:
            v = 1e-12

        # 9e. Weights.
        w = h / v

        # 9f. Rebalance.
        if is_rebal[i]:
            # 9f-i. Estimate covariance using history up to and including
            # the previous day (causal).  We use all available history
            # before the rebalance day.
            hist_end = start_loc + i  # exclusive
            hist_start = 0
            hist_ret = full_ret.iloc[hist_start:hist_end].values
            if hist_ret.shape[0] >= 2:
                Sigma = _factor_model_cov(hist_ret)
            else:
                Sigma = np.eye(n) * 1e-6

            # 9f-ii. Factor-model portfolio volatility.
            # We have Sigma = F F^T + D.  Compute sigma_hat = ||[F^T w, D_half * w]||_2.
            # Since we only have Sigma, we can compute sqrt(w^T Sigma w) directly,
            # which is mathematically equivalent.
            port_var = float(w @ Sigma @ w)
            port_var = max(port_var, 1e-12)
            sigma_hat = np.sqrt(port_var)

            # 9f-iii. Scaling factor.
            if sigma_hat > 0:
                theta = min(1.0, SIGMA_TGT / sigma_hat)
            else:
                theta = 1.0

            # 9f-iv. New risky weights.
            w_new = theta * w

            # 9f-v. Turnover.
            tau = 0.5 * np.abs(w_new - w).sum()

            # 9f-vi. Deduct transaction cost from cash.
            c = (1.0 - w_new.sum() - KAPPA * tau) * v

            # 9f-vii. Reset holdings.
            h = w_new * v

            # 9f-viii. Reset weights.
            w = w_new

            out_to[i] = tau

        # 9g. Record.
        out_w[i] = w
        # Daily return: (v_t - v_{t-1}) / v_{t-1}, but we need to account
        # for the fact that v was already updated.  We compute the return
        # from the previous recorded NAV.
        if i == 0:
            # First day: return relative to initial NAV of 1.0.
            out_ret[i] = v - 1.0
        else:
            prev_v = out_w[i - 1].sum() * 0  # placeholder
            # We need the previous NAV.  Reconstruct from previous weights
            # and current holdings?  Simpler: track prev_v explicitly.
            out_ret[i] = v / prev_v_global - 1.0

        prev_v_global = v

        # Update prev_ret and prev_rf for next iteration.
        # The return on day t (dt) is full_ret at the location of dt.
        loc = start_loc + i
        if loc < len(full_ret):
            prev_ret = full_ret.iloc[loc].values
        else:
            prev_ret = np.zeros(n)
        if i + 1 < len(rf):
            prev_rf = rf.iloc[i + 1]
        else:
            prev_rf = 0.0

    # Build output DataFrame.
    cols = ["ret", "turnover"] + [f"w_{t}" for t in tickers]
    out = pd.DataFrame(index=bt_index, columns=cols, dtype=float)
    out["ret"] = out_ret
    out["turnover"] = out_to
    for j, t in enumerate(tickers):
        out[f"w_{t}"] = out_w[:, j]
    return out
