"""60/40 volatility-controlled portfolio (SPY/AGG/GLD + cash)."""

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

BACKTEST_START = "2006-01-01"
BACKTEST_END = "2026-01-01"
WARMUP_START = "2005-11-01"


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    px = _prices(TICKERS, WARMUP_START, BACKTEST_END)
    px = px.sort_index()
    if getattr(px.index, "tz", None) is not None:
        px.index = px.index.tz_localize(None)
    px = px[TICKERS].astype(float)

    dff = _fred("DFF")
    dff = dff.sort_index()
    if getattr(dff.index, "tz", None) is not None:
        dff.index = dff.index.tz_localize(None)
    dff = dff.astype(float)

    dff_daily = dff.reindex(px.index, method="ffill").bfill()
    rf = dff_daily / 100.0 / 252.0
    rf.name = "rf"

    return px, rf


def _last_trading_day_of_month(idx: pd.DatetimeIndex) -> np.ndarray:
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
    px = prices[TICKERS].astype(float).sort_index()
    rf = rf.reindex(px.index).astype(float).bfill().fillna(0.0)

    rets = px.pct_change().fillna(0.0)
    rets_arr = rets.to_numpy()
    rf_arr = rf.to_numpy()

    idx = px.index
    T = len(idx)

    bench_rets = rets_arr @ W_TGT

    rebal_mask = _last_trading_day_of_month(idx)

    V = 1.0
    w = W_TGT.copy()
    c = 1.0 - w.sum()

    out_ret = np.zeros(T)
    out_turnover = np.zeros(T)
    out_w = np.zeros((T, 3))

    for t in range(T):
        r = rets_arr[t]
        rrf = rf_arr[t]

        growth = float(np.dot(w, 1.0 + r) + c * (1.0 + rrf))
        V_new = V * growth

        if V_new > 0:
            w_drift = (V / V_new) * w * (1.0 + r)
        else:
            w_drift = w.copy()
        c_drift = 1.0 - w_drift.sum()

        daily_ret = growth - 1.0

        if rebal_mask[t]:
            lo = max(0, t - VOL_WINDOW + 1)
            window = bench_rets[lo : t + 1]
            if len(window) >= 2:
                sigma = float(np.std(window, ddof=1)) * ANN
            else:
                sigma = 0.0

            if sigma > SIGMA_TGT and sigma > 0:
                scale = SIGMA_TGT / sigma
                w_hat = scale * W_TGT
            else:
                w_hat = W_TGT.copy()

            traded = float(np.sum(np.abs(w_hat - w_drift)))
            cost = HALF_SPREAD * traded * V_new

            V_post = V_new - cost
            if V_post <= 0:
                V_post = V_new

            # Post-trade weights are exactly the target weights; the cost is
            # absorbed by the reduction in total portfolio value (cash).
            w_post = w_hat.copy()
            c_post = 1.0 - w_post.sum()

            turnover = 0.5 * traded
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

    # Restrict output to the backtest window.
    result = result.loc[result.index >= pd.Timestamp(BACKTEST_START)]
    return result
