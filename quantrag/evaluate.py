import numpy as np
import pandas as pd

# ponytail: metric definitions follow the common daily-backtest convention (geometric excess return,
# SR = r_e / sigma, per-year LQ, annual turnover); make them per-paper when a paper defines them differently.


def _ann(rp, rf):
    t = len(rp)
    r = float(np.prod(1 + rp) ** (252 / t) - 1)
    r_e = float(np.prod((1 + rp) / (1 + rf)) ** (252 / t) - 1)
    sigma = float(rp.std(ddof=0) * np.sqrt(252))
    return r, r_e, sigma


def metrics(res, rf):
    rp, rf = res["ret"], rf.reindex(res.index).fillna(0.0)
    r, r_e, sigma = _ann(rp, rf)
    nav = (1 + rp).cumprod()
    yearly = [(_ann(rp[g], rf[g])) for _, g in rp.groupby(rp.index.year).groups.items()]
    sr_y = [re_ / s for _, re_, s in yearly if s > 0]
    return {
        "r": r,
        "r_e": r_e,
        "sigma": sigma,
        "MDD": float((1 - nav / nav.cummax()).max()),
        "TO": float(res["turnover"].groupby(res.index.year).sum().mean()),
        "SR": r_e / sigma,
        "LQ": float(np.quantile(sr_y, 0.25)),
        "days": len(rp),
    }


def compare(ours, gold, headline, tolerance):
    rows = {}
    for k, ref in gold.items():
        rows[k] = {"ours": round(ours[k], 4), "paper": ref, "abs_delta": round(ours[k] - ref, 4),
                   "rel_delta": round((ours[k] - ref) / abs(ref), 4) if ref else None}
    rel = rows[headline]["rel_delta"]
    return {"metrics": rows, "headline": headline, "sharpe_gap": rows["SR"]["abs_delta"] if "SR" in rows else None,
            "reproduced": rel is not None and abs(rel) <= tolerance}


if __name__ == "__main__":
    idx = pd.bdate_range("2020-01-01", periods=504)
    res = pd.DataFrame({"ret": np.full(504, 0.0004), "turnover": 0.0}, index=idx)
    m = metrics(res, pd.Series(0.0, index=idx))
    assert abs(m["r"] - (1.0004 ** 252 - 1)) < 1e-9 and m["MDD"] == 0 and m["sigma"] < 1e-12
    res.iloc[10, 0] = -0.1
    assert abs(metrics(res, pd.Series(0.0, index=idx))["MDD"] - 0.1) < 1e-9
    c = compare({"SR": 0.6}, {"SR": 0.68}, "SR", 0.2)
    assert c["reproduced"] and abs(c["sharpe_gap"] + 0.08) < 1e-9
    assert not compare({"SR": 0.5}, {"SR": 0.68}, "SR", 0.2)["reproduced"]
