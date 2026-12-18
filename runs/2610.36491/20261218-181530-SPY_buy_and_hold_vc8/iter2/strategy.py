"""SPY Buy-and-hold with 8% volatility control (vc8%) strategy."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantrag.data import prices as _prices, fred as _fred


SIGMA_TGT = 0.08
KAPPA = 5e-4
H_MIN = 126
H_VAR = 42
H_COV = 126
K_FACTORS = 10
EM_TOL = 1e-6
EM_MAX_ITER = 200
WINSOR_SIGMA = 3.0
ANN = 252

BACKTEST_START = "2005-01-01"
BACKTEST_END = "2025-01-01"
WARMUP_START = "2003-01-01"


def load_data():
    px = _prices(["SPY"], WARMUP_START, BACKTEST_END)
    if isinstance(px, pd.Series):
        px = px.to_frame("SPY")
    px = px.sort_index()
    if px.index.tz is not None:
        px.index = px.index.tz_localize(None)

    ffr = _fred("DFF")
    ffr = ffr.sort_index()
    if ffr.index.tz is not None:
        ffr.index = ffr.index.tz_localize(None)

    ffr_daily = ffr.reindex(px.index, method="ffill").ffill().bfill()
    rf = (1.0 + ffr_daily / 100.0) ** (1.0 / ANN) - 1.0
    rf.name = "rf"

    return px, rf


def _ewma_vol(returns, halflife):
    T, n = returns.shape
    lam = 0.5 ** (1.0 / halflife)
    ages = np.arange(T - 1, -1, -1)
    w = lam ** ages
    w = w / w.sum()
    var = (w[:, None] * returns ** 2).sum(axis=0)
    return np.sqrt(np.maximum(var, 1e-12))


def _ewma_weights(T, halflife):
    lam = 0.5 ** (1.0 / halflife)
    ages = np.arange(T - 1, -1, -1)
    w = lam ** ages
    return w / w.sum()


def _factor_model_cov(returns):
    T, n = returns.shape
    if T < 2 or n < 1:
        return np.eye(n) * 1e-6

    sigma_hat = _ewma_vol(returns, H_VAR)
    D_sigma = np.diag(sigma_hat)

    R = returns.copy()
    for j in range(n):
        s = sigma_hat[j]
        if s > 0:
            R[:, j] = np.clip(R[:, j], -WINSOR_SIGMA * s, WINSOR_SIGMA * s)
    R_tilde = R / sigma_hat[None, :]

    w = _ewma_weights(T, H_COV)
    S = (R_tilde * w[:, None]).T @ R_tilde

    d_S = np.sqrt(np.maximum(np.diag(S), 1e-12))
    C = S / np.outer(d_S, d_S)
    C = 0.5 * (C + C.T)
    np.fill_diagonal(C, 1.0)

    eigvals, eigvecs = np.linalg.eigh(C)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    eigvals = np.maximum(eigvals, 1e-12)

    k = min(K_FACTORS, n)
    Q_k = eigvecs[:, :k]
    Lam_k = eigvals[:k]

    F0 = Q_k * np.sqrt(Lam_k)[None, :]
    D0 = np.diag(C - F0 @ F0.T)
    D0 = np.maximum(D0, 1e-8)

    F = F0.copy()
    D = D0.copy()
    for _ in range(EM_MAX_ITER):
        D_inv = 1.0 / D
        FtDinvF = (F.T * D_inv[None, :]) @ F
        G = np.linalg.inv(np.eye(k) + FtDinvF)
        L = G @ (F.T * D_inv[None, :])
        M_rf = C @ L.T
        M_ff = L @ C @ L.T + G

        F_new = M_rf @ np.linalg.inv(M_ff)
        D_new = np.diag(C - 2.0 * M_rf @ F_new.T + F_new @ M_ff @ F_new.T)
        D_new = np.maximum(D_new, 1e-8)

        dF = np.linalg.norm(F_new - F) / max(np.linalg.norm(F), 1e-12)
        dD = np.linalg.norm(D_new - D) / max(np.linalg.norm(D), 1e-12)
        F, D = F_new, D_new
        if dF < EM_TOL and dD < EM_TOL:
            break

    F_scaled = D_sigma @ F
    D_scaled = D_sigma @ np.diag(D) @ D_sigma

    Sigma = F_scaled @ F_scaled.T + D_scaled
    Sigma = 0.5 * (Sigma + Sigma.T)
    return Sigma


def backtest(prices, rf):
    rf = rf.reindex(prices.index).fillna(0.0)

    mask = (prices.index >= pd.Timestamp(BACKTEST_START)) & (
        prices.index < pd.Timestamp(BACKTEST_END)
    )
    bt_index = prices.index[mask]
    if len(bt_index) == 0:
        return pd.DataFrame(
            columns=["ret", "turnover"] + [f"w_{c}" for c in prices.columns]
        )

    full_px = prices.sort_index()
    tickers = list(full_px.columns)
    n = len(tickers)
    full_ret = full_px.pct_change().fillna(0.0)

    start_loc = full_px.index.get_loc(bt_index[0])

    bt_dates = pd.Series(bt_index, index=bt_index)
    month_key = bt_dates.dt.to_period("M")
    is_rebal = month_key.ne(month_key.shift(1)).values

    w_base = np.zeros(n)
    w_base[0] = 1.0

    h = np.zeros(n)
    c = 1.0
    v = 1.0
    prev_v = 1.0

    out_ret = np.zeros(len(bt_index))
    out_to = np.zeros(len(bt_index))
    out_w = np.zeros((len(bt_index), n))

    for i, dt in enumerate(bt_index):
        loc = start_loc + i

        if i > 0:
            r_asset = full_ret.iloc[loc].values
            r_cash = rf.iloc[i]
            h = h * (1.0 + r_asset)
            c = c * (1.0 + r_cash)

        v = h.sum() + c
        w = h / v if v > 0 else np.zeros(n)

        if is_rebal[i]:
            hist_ret = full_ret.iloc[:loc].values
            if hist_ret.shape[0] >= 2:
                Sigma = _factor_model_cov(hist_ret)
            else:
                Sigma = np.eye(n) * 1e-6

            port_var = float(w_base @ Sigma @ w_base)
            sigma_hat = np.sqrt(max(port_var, 1e-12))
            theta = min(1.0, SIGMA_TGT / sigma_hat) if sigma_hat > 0 else 1.0

            w_new = theta * w_base
            tau = 0.5 * np.abs(w_new - w).sum()

            c = (1.0 - w_new.sum() - KAPPA * tau) * v
            h = w_new * v
            w = w_new
            out_to[i] = tau

        out_w[i] = w
        out_ret[i] = v / prev_v - 1.0
        prev_v = v

    cols = ["ret", "turnover"] + [f"w_{t}" for t in tickers]
    out = pd.DataFrame(index=bt_index, columns=cols, dtype=float)
    out["ret"] = out_ret
    out["turnover"] = out_to
    for j, t in enumerate(tickers):
        out[f"w_{t}"] = out_w[:, j]
    return out
