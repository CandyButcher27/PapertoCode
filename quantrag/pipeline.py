import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from pydantic import BaseModel

from quantrag.evaluate import compare
from quantrag.llm import chat
from quantrag.retrieve import Retriever

ROOT = Path(__file__).resolve().parent.parent
SANDBOX_TIMEOUT = 1800


class Param(BaseModel):
    name: str
    value: str
    source: str


class ISPEC(BaseModel):
    objective: str
    equations: list[str]
    algorithm: list[str]
    data: list[str]
    params: list[Param]
    metrics: list[str]
    assumptions: list[str]
    open_questions: list[str]


class Queries(BaseModel):
    queries: list[str]


CONTRACT = """Write one file, strategy.py, for Python 3.11. Available packages: pandas, numpy, scipy, cvxpy, yfinance, requests.
It must define:

load_data() -> tuple[pd.DataFrame, pd.Series]
  prices: daily adjusted close prices, tz-naive DatetimeIndex, one column per ticker, covering the backtest window
          plus any warm-up history the strategy needs.
  rf: daily risk-free simple return for each trading day, same index as prices.
  Get all data through the provided cached helpers, never by calling yfinance or FRED directly:
    from quantrag.data import prices, fred
    prices(tickers: list[str], start: str, end: str) -> pd.DataFrame  # Yahoo Finance adjusted close, end exclusive
    fred(series_id: str) -> pd.Series  # FRED series as published (e.g. 'DFF' is an annual rate in percent)

backtest(prices, rf) -> pd.DataFrame
  index: the trading days of the backtest window (start inclusive, end exclusive), taken from prices.index.
  columns: 'ret'      daily portfolio simple return net of trading costs, with uninvested cash earning rf;
           'turnover' turnover on that day as the paper defines it, 0 on days without trading;
           'w_<TICKER>' weight of each asset at the end of the day.
  It must be causal. The harness reruns backtest() on prices and rf truncated at a date inside the window and
  requires identical output on the overlapping dates.

Do not compute performance metrics, plot, or print. Do not download or copy the paper authors' code repository
or any other external implementation: implement from the specification. Reply with the complete file in a single
```python code block."""


def numbered(hits):
    return "\n\n".join(f"### Excerpt {i + 1}\n{h['text']}" for i, h in enumerate(hits))


def gather(retriever, queries, k=4):
    hits, seen = [], set()
    for q in queries:
        for h in retriever.search(q, k=k):
            if h["id"] not in seen:
                seen.add(h["id"])
                hits.append(h)
    return hits


def analyst(retriever, task, ispec=None, feedback=None):
    llm = chat()
    head = f"Task: {task}\n\nPaper outline (section summaries):\n{retriever.outline()}\n\n"
    if ispec:
        head += f"Current ISPEC:\n{ispec.model_dump_json(indent=1)}\n\nFeedback from the last run:\n{feedback}\n\n"
    queries = llm.with_structured_output(Queries).invoke(
        head + "You are the research analyst. Write 6 to 10 search queries for the paper's knowledge base that will "
        "retrieve every detail needed to implement the task exactly as the paper did it: universe and data source, "
        "dates, rebalancing rule, weighting rule, cost model, cash and risk-free handling, volatility targeting or "
        "other overlays, warm-up rules, and how each metric is defined."
        + (" Focus on what the feedback says went wrong." if feedback else "")
    ).queries
    hits = gather(retriever, queries)
    prompt = (
        head + f"Retrieved excerpts:\n{numbered(hits)}\n\n"
        "Write the implementation specification (ISPEC). Be exact: copy equations as LaTeX with a one-line meaning, "
        "give the algorithm as ordered steps, and give every parameter with its value and the section or table it "
        "came from. Put anything the paper does not state in assumptions, with the default you chose. List remaining "
        "doubts in open_questions. Describe only what the paper does; never adjust the method to reach a number."
    )
    spec = llm.with_structured_output(ISPEC).invoke(prompt)
    if spec.open_questions:
        more = [h for h in gather(retriever, spec.open_questions, k=3) if h["id"] not in {x["id"] for x in hits}]
        if more:
            spec = llm.with_structured_output(ISPEC).invoke(
                prompt + f"\n\nDraft ISPEC:\n{spec.model_dump_json(indent=1)}\n\nExcerpts for the open questions:\n"
                f"{numbered(more)}\n\nRevise the ISPEC, resolving the open questions these excerpts answer."
            )
    return spec, queries


def coder(ispec, prev_code=None, feedback=None):
    prompt = f"You are a quantitative developer. Implement this specification.\n\nISPEC:\n{ispec.model_dump_json(indent=1)}\n\n{CONTRACT}"
    if prev_code:
        prompt += f"\n\nYour previous strategy.py:\n```python\n{prev_code}\n```\n\nWhat went wrong:\n{feedback}\n\nFix it."
    text = chat().invoke(prompt).content
    text = text if isinstance(text, str) else "".join(b.get("text", "") for b in text if isinstance(b, dict))
    blocks = re.findall(r"```python\n(.*?)```", text, re.S)
    return max(blocks, key=len) if blocks else text


def sandbox(workdir, code, window):
    (workdir / "strategy.py").write_text(code, encoding="utf-8")
    (workdir / "window.json").write_text(json.dumps(window))
    env = os.environ | {"PYTHONPATH": str(ROOT)}
    try:
        p = subprocess.run([sys.executable, "-m", "quantrag.sandbox_runner", str(workdir)], cwd=workdir, env=env,
                           capture_output=True, text=True, timeout=SANDBOX_TIMEOUT)
        (workdir / "stderr.txt").write_text(p.stderr[-20000:], encoding="utf-8")
    except subprocess.TimeoutExpired:
        return {"ran": False, "error": f"timed out after {SANDBOX_TIMEOUT}s", "unit_failures": [], "lookahead_failures": [], "metrics": None}
    rf = workdir / "result.json"
    if not rf.exists():
        return {"ran": False, "error": p.stderr[-4000:], "unit_failures": [], "lookahead_failures": [], "metrics": None}
    return json.loads(rf.read_text())


def validate(result, gold, target):
    checks = {"runs": result["ran"] and not result["error"], "unit_tests": not result["unit_failures"],
              "no_lookahead": not result["lookahead_failures"], "reproduction": False}
    cmp = None
    if result["metrics"] and checks["runs"] and checks["unit_tests"]:
        cmp = compare(result["metrics"], gold["targets"][target]["metrics"], gold["headline"], gold["tolerance"])
        checks["reproduction"] = cmp["reproduced"]
    notes = []
    if result["error"]:
        notes.append(f"Crash:\n{result['error']}")
    notes += [f"Unit test failed: {f}" for f in result["unit_failures"]]
    notes += [f"Look-ahead test failed: {f}" for f in result["lookahead_failures"]]
    if cmp and not cmp["reproduced"]:
        table = ", ".join(f"{k}: ours {v['ours']:.3f} vs paper {v['paper']}" for k, v in cmp["metrics"].items())
        notes.append(f"Reproduction failed ({gold['headline']} outside +/-{gold['tolerance']:.0%}). {table}. Find where "
                     "the implementation departs from the paper's method; do not tune parameters to hit the numbers.")
    return checks, cmp, "\n".join(notes)


def run(arxiv_id, target, max_iters=4):
    gold = json.loads((ROOT / "gold" / f"{arxiv_id}.json").read_text())
    task = gold["targets"][target]["task"]
    out = ROOT / "runs" / arxiv_id / f"{time.strftime('%Y%m%d-%H%M%S')}-{re.sub(r'[^A-Za-z0-9]+', '_', target)}"
    out.mkdir(parents=True)
    retriever = Retriever(arxiv_id)
    ispec, queries = analyst(retriever, task)
    code, feedback, history = None, None, []
    for it in range(1, max_iters + 1):
        work = out / f"iter{it}"
        work.mkdir()
        (work / "ispec.json").write_text(ispec.model_dump_json(indent=1), encoding="utf-8")
        (work / "queries.json").write_text(json.dumps(queries, indent=1), encoding="utf-8")
        code = coder(ispec, code, feedback)
        result = sandbox(work, code, gold["window"])
        checks, cmp, feedback = validate(result, gold, target)
        history.append({"iter": it, "checks": checks, "comparison": cmp, "feedback": feedback})
        print(f"[iter {it}] {checks}" + (f" SR gap {cmp['sharpe_gap']:+.3f}" if cmp else ""), flush=True)
        if all(checks.values()):
            break
        if it < max_iters:
            ispec, queries = analyst(retriever, task, ispec, feedback)
    last = history[-1]
    report = {
        "arxiv_id": arxiv_id, "target": target, "model": os.environ["QUANTRAG_MODEL"],
        "pass_at_1": all(history[0]["checks"].values()),
        "valid_at_1": all(v for k, v in history[0]["checks"].items() if k != "reproduction"),
        "final_pass": all(last["checks"].values()), "iterations": len(history),
        "final_comparison": last["comparison"], "history": history,
    }
    (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report, out
