# PapertoCode

<p align="center">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&duration=3000&pause=1000&color=58A6FF&center=true&vCenter=true&width=600&lines=arXiv+paper+in%2C+backtested+code+out;Read+the+paper.+Write+the+strategy.;Backtest+it.+Check+for+look-ahead.;Can+an+LLM+reproduce+the+Sharpe+ratio%3F" alt="arXiv paper in, backtested code out" />
</p>

PapertoCode reads a quantitative finance paper from arXiv, writes Python code that implements one of its strategies, backtests that code, and scores how closely the result matches the numbers the paper reports.

It answers one question per run: given only the paper, can an LLM reproduce the paper's reported performance?

## Results so far

All runs use DeepSeek-V4.1-Flash. A run passes when its Sharpe ratio is within ±20% of the paper's and it passes the unit and look-ahead checks. The last column applies a stricter test: every reported metric within ±20%.

| Paper | Target | Pass@1 | Final pass | Iterations | Sharpe (ours / paper) | All metrics within ±20% |
|---|---|---|---|---|---|---|
| [2610.36491](https://arxiv.org/abs/2610.36491) | SPY/AGG/GLD equal weights | yes | yes | 1 | 0.676 / 0.68 | yes |
| [2610.36491](https://arxiv.org/abs/2610.36491) | SPY/AGG 60/40 fixed weights | yes | yes | 1 | 0.514 / 0.52 | yes |
| [2610.36491](https://arxiv.org/abs/2610.36491) | SPY buy-and-hold vc8 | no | yes | 2 | 0.447 / 0.53 | **no**: volatility 0.19 vs 0.09, max drawdown 0.55 vs 0.20 |
| [2609.07946](https://arxiv.org/abs/2609.07946) | 50/30/20 fixed weights | no | yes | 2 | 0.698 / 0.70 | yes |
| [2609.07946](https://arxiv.org/abs/2609.07946) | 60/40 VC | no | no (look-ahead) | 4 | 0.715 / 0.71 | yes |
| [2609.07946](https://arxiv.org/abs/2609.07946) | Simple Markowitz | yes | yes | 1 | 0.807 / 0.91 | **no**: volatility 0.147 vs 0.093, max drawdown 0.29 vs 0.16, turnover 0.83 vs 2.79 |

What the table shows:

- Fixed-weight portfolios reproduce closely, usually on the first attempt.
- The Sharpe-only pass rule is too weak. The vc8 and Simple Markowitz code did not apply the paper's volatility control, yet landed within 20% on Sharpe. Their volatility and drawdown give them away.
- The look-ahead check flags strategies that rebalance on the last trading day of a month or year. When the data is cut off mid-month, the last day of the truncated data looks like a month end, so the truncated run rebalances one day the full run does not. The final 60/40 VC attempt matches every reported metric within 0.7% and fails only this check, so the failure is likely a false positive in the harness, not look-ahead in the strategy.

Each run, including the generated `strategy.py` and the specification it was written from, is in [`runs/`](runs/).

## How it works

The architecture diagram is in [`docs/architecture.html`](docs/architecture.html) (download and open it in a browser).

**Offline: build a knowledge base for the paper** (`quantrag/ingest.py`)

1. Download the paper's HTML render from arXiv (LaTeXML output), falling back to the PDF.
2. Parse it into sections, equations, algorithms, tables and code listings, keeping the section hierarchy and cross-references.
3. Ask the LLM for a short summary of every section, saying what it contributes to an implementation. This is the document map.
4. Split the text into parent chunks (about 6,000 characters) and child chunks (about 1,200 characters).
5. Index the child chunks twice: dense embeddings in FAISS (`BAAI/bge-small-en-v1.5`) and sparse BM25.

**Online: implement, test, refine** (`quantrag/pipeline.py`)

1. **Analyst.** Given the task and the document map, the LLM writes 6 to 10 search queries. Retrieval fuses dense and BM25 results with reciprocal rank fusion, reranks them with a cross-encoder (`BAAI/bge-reranker-base`), and returns the parent chunks. The Analyst turns the excerpts into an implementation specification (ISPEC): objective, equations, ordered algorithm, data, parameters with their source, metrics, assumptions and open questions. It then retrieves again for the open questions and revises the ISPEC.
2. **Coder.** The LLM writes `strategy.py` from the ISPEC alone, against a fixed contract: `load_data()` returns prices and the risk-free rate, `backtest()` returns daily net returns, turnover and weights.
3. **Harness.** The code runs in a subprocess. The harness checks that it runs, passes unit checks, and has no look-ahead: it reruns the backtest on data cut off partway through and requires identical output on the overlapping dates. The harness, not the LLM, computes the metrics (`quantrag/evaluate.py`).
4. **Validation.** The headline metric (Sharpe ratio) must be within ±20% of the paper's value. If any check fails, the failure goes back to the Analyst and the Coder, and the loop repeats, up to 4 times.

Each run reports Pass@1 (all checks pass on the first attempt), whether the final attempt passed, and the Sharpe gap.

## Gold data

The paper's reported numbers live in `gold/<arxiv_id>.json`. They are copied by hand from the paper's LaTeX source, never from anything this pipeline produces, so a run cannot grade itself. Each file gives the backtest window, the headline metric, the tolerance, and one or more targets, each with a task description and the reported metrics.

```json
{
  "window": {"start": "2005-01-01", "end": "2025-01-01"},
  "headline": "SR",
  "tolerance": 0.2,
  "targets": {
    "SPY/AGG/GLD equal weights": {
      "task": "Implement and backtest the SPY/AGG/GLD portfolio with the Equal weights strategy, ...",
      "metrics": {"r": 0.08, "sigma": 0.09, "MDD": 0.24, "TO": 0.17, "SR": 0.68, "LQ": 0.49}
    }
  }
}
```


## Running it

### On GitHub Actions

1. Add a repository secret `DEEPINFRA_API_KEY`.
2. Go to Actions → run → Run workflow, and enter the arXiv ID, the target name from the gold file, and the maximum number of iterations. Or from the command line:

   ```
   gh workflow run run -f arxiv_id=2610.36491 -f target="SPY/AGG 60/40 fixed weights"
   ```

The workflow ingests the paper if `kb/<arxiv_id>/` is not in the repository yet, runs the pipeline, and commits the run's results under `runs/` back to the branch it ran on. The knowledge base is not committed by the workflow, because it holds the paper's text and most arXiv papers do not allow redistribution; commit `kb/<arxiv_id>/` yourself only for papers under an open license. A run of one target takes about 15 minutes, plus a few minutes for ingest.

### Locally

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```
pip install uv
uv sync
```

Create `.env`:

```
DEEPINFRA_API_KEY=...
QUANTRAG_MODEL=deepinfra:deepseek-ai/DeepSeek-V4.1-Flash
```

Then:

```
uv run --env-file .env python -m quantrag ingest 2610.36491
uv run --env-file .env python -m quantrag run 2610.36491 --target "SPY/AGG/GLD equal weights"
```

Results land in `runs/<arxiv_id>/<timestamp>-<target>/`: `report.json` for the run, and per iteration the ISPEC, the search queries, the generated `strategy.py`, the harness result and stderr.

`QUANTRAG_MODEL` takes any LangChain `provider:model` string (for example `anthropic:<model>` or `openai:<model>`, with that provider's API key set). The `deepinfra:` prefix routes to DeepInfra's OpenAI-compatible endpoint.

### Cost

With DeepSeek-V4.1-Flash, ingesting a paper costs a few cents, and a run costs about $0.03 when it passes first time and up to about $0.25 when it uses all 4 iterations. Embeddings and reranking run locally on CPU.

## Data

Prices come from Yahoo Finance through `yfinance` and the risk-free rate from FRED, both cached in `data_cache/`. The cache is not committed; the workflow keeps it in the GitHub Actions cache. Generated code must fetch data through `quantrag.data.prices` and `quantrag.data.fred`.

## Limitations

- The sandbox is a plain subprocess with a 30 minute timeout. It does not block network or file access, so read generated code before running it on your own machine. The GitHub Actions runner is a throwaway VM, which is the safer place to run it.
- Metric definitions in `quantrag/evaluate.py` follow 2610.36491. A paper that defines metrics differently needs its own definitions.
- Only papers whose results can be rebuilt from free daily data (Yahoo Finance, FRED) are in scope.

## Credits

The knowledge base in `kb/2610.36491/` is derived from *Simple Portfolios that Deliver Consistent Decent Returns* by Oskar Edén Wallberg and Alexander Karolin ([arXiv:2610.36491](https://arxiv.org/abs/2610.36491)), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
