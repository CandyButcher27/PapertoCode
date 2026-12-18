import importlib.util
import json
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from quantrag.evaluate import metrics


def unit_checks(res, start, end):
    fails = []
    if not isinstance(res, pd.DataFrame) or not {"ret", "turnover"} <= set(res.columns):
        return ["backtest() must return a DataFrame with 'ret' and 'turnover' columns"]
    w = res[[c for c in res.columns if c.startswith("w_")]]
    if w.shape[1] == 0:
        fails.append("no 'w_<TICKER>' weight columns")
    try:
        vals = res[["ret", "turnover"]].astype(float).to_numpy()
        if not np.isfinite(vals).all():
            fails.append("NaN or inf in ret/turnover")
    except (TypeError, ValueError):
        fails.append("ret/turnover are not numeric")
    if (w < -1e-6).any().any():
        fails.append(f"negative weights (shorting), min {w.min().min():.4f}")
    if (w.sum(axis=1) > 1.01).any():
        fails.append(f"weights sum above 1 (leverage), max {w.sum(axis=1).max():.4f}")
    if (res["turnover"] < -1e-12).any():
        fails.append("negative turnover")
    if not res.index.is_monotonic_increasing or res.index.has_duplicates:
        fails.append("index not strictly increasing")
    if abs((res.index[0] - pd.Timestamp(start)).days) > 7 or abs((pd.Timestamp(end) - res.index[-1]).days) > 7:
        fails.append(f"window {res.index[0].date()}..{res.index[-1].date()} does not match spec {start}..{end}")
    return fails


def lookahead_check(strategy, prices, rf, full):
    cut = full.index[int(len(full) * 0.6)]
    part = strategy.backtest(prices.loc[:cut], rf.loc[:cut])
    common = part.index.intersection(full.index)
    cols = [c for c in full.columns if c in part.columns]
    diff = (part.loc[common, cols] - full.loc[common, cols]).abs().max().max()
    if len(common) < len(full.loc[:cut]) - 1 or diff > 1e-8:
        return [f"look-ahead: rerun on data truncated at {cut.date()} differs from full run by {diff:.3g}"]
    return []


def main(workdir):
    workdir = Path(workdir)
    spec = json.loads((workdir / "window.json").read_text())
    out = {"ran": False, "unit_failures": [], "lookahead_failures": [], "metrics": None, "error": None}
    try:
        mod = importlib.util.spec_from_file_location("strategy", workdir / "strategy.py")
        strategy = importlib.util.module_from_spec(mod)
        mod.loader.exec_module(strategy)
        prices, rf = strategy.load_data()
        res = strategy.backtest(prices, rf)
        out["ran"] = True
        out["unit_failures"] = unit_checks(res, spec["start"], spec["end"])
        if not out["unit_failures"]:
            out["metrics"] = metrics(res, rf)
            out["lookahead_failures"] = lookahead_check(strategy, prices, rf, res)
            res.to_csv(workdir / "backtest.csv")
    except Exception:
        out["error"] = traceback.format_exc()[-4000:]
    (workdir / "result.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
