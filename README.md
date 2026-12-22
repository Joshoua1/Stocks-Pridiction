# Indexwise

Explore how often a NIFTY 50 direction model makes a call, how often those calls are correct, and how much evidence supports each result. The dashboard runs locally in a browser without a server or API key.

![Indexwise showing the NIFTY 50 chart, a 10-session outlook and historical results](docs/dashboard.png)

The screenshot shows a saved example. The date in the upper right tells you which session the dashboard covers.

## Run the dashboard

Use Python 3.12 and PowerShell from the repository root. The first run downloads public daily prices from Yahoo Finance through yfinance. Later runs reuse the local cache.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe india.py
Start-Process .\india.html
~~~

On macOS or Linux, use python3.12 to create the environment, replace .\.venv\Scripts\python.exe with .venv/bin/python and open india.html in a browser.

| Task | Command with the environment activated |
| --- | --- |
| Fetch new data and rebuild | python india.py --refresh |
| Rebuild without network access | python india.py --offline |
| See all options | python india.py --help |
| Run the offline tests | python -m unittest discover -s tests -v |

Refresh explicitly when you want new sessions. The downloader excludes the current Indian calendar day. A failed download or rejected history leaves the existing cache in place. On first-run failure, retry later or replay an existing snapshot. A ten-year extract is too short.

## Read the results

Select 5, 10 or 20 trading sessions. The up score estimates whether the closing index will be higher after that many observed sessions. The model calls up at scores of at least 80%, down at 20% or less, and otherwise abstains.

- **Precision** measures how many calls in one direction were right. A flat close counts as a miss. No calls means precision is undefined.
- **Coverage** measures how often the model made a call. Compare each direction with its base rate across all test dates.
- **Forecast log** shows individual outcomes and lets you export filtered rows. Changing the historical cutoff leaves logged calls unchanged.

The model combines logistic regression, a random forest and histogram gradient boosting. It derives trend, momentum and volatility features from NIFTY 50 (^NSEI) and India VIX (^INDIAVIX). It carries missing VIX readings forward for at most five sessions.

Each horizon has four chronological test blocks of 250 dates. The training window expands. A separate 400-session window calibrates ensemble scores before each block. Both splits exclude labels that would still be unknown at prediction time. The latest outlook uses a separate refit.

Overlapping horizons share market moves. A cluster of correct calls can reflect one trend. The backtest measures direction, excludes transaction costs and provides no guarantee of returns. This project is for research and places no orders.

## Reproduce a run

Every successful build archives the exact input CSV under data/snapshots/ and records the input and prediction SHA-256 fingerprints in data/run.json. Keep that file, the matching snapshot and the Git revision together. Use the same Python and dependency versions for comparisons.

~~~powershell
$run = Get-Content data/run.json -Raw | ConvertFrom-Json
$id = $run.input_sha256
.\.venv\Scripts\python.exe india.py --snapshot "data/snapshots/$id.csv" --sha256 $id
if ($LASTEXITCODE -ne 0) { throw "Replay failed" }
$replay = Get-Content "data/runs/$id/run.json" -Raw | ConvertFrom-Json
$run.predictions_sha256 -eq $replay.predictions_sha256
~~~

True means the prediction CSV files match byte for byte. The replay writes its own dashboard under data/runs/ and leaves the active cache and paper log untouched. The dashboard itself can differ because the paper log is excluded from replays.

Fresh downloads can change as the provider revises prices. A new clone needs the original CSV to reproduce a specific historical run. The repository excludes snapshots, exports and paper records. The checksum verifies file contents, so even different line endings change the input fingerprint. Other hardware or numerical libraries may produce small differences.

## Project layout

| Path | Purpose |
| --- | --- |
| india.py | Command-line entry point |
| indexwise/market.py | Download checks, cache and snapshot archive |
| indexwise/model.py | Feature engineering, training, calibration and evaluation |
| indexwise/dashboard.py | Paper records and report generation |
| indexwise/dashboard.html | Self-contained dashboard template |
| tests/ | Offline tests with synthetic prices |
| research/ | Separate S&P 500 notebook experiments |
| data/ | Local prices, predictions, paper history and run metadata |
| india.html | Generated dashboard with embedded data |

The paper log keeps the first saved outlook per date and horizon and resolves it on later runs. It omits days when the script did not run. The generated dashboard includes these records. Review it before sharing.

## Optional S&P 500 notebooks

Install the extra dependencies from the repository root, then launch Jupyter inside the research folder.

~~~powershell
.\.venv\Scripts\python.exe -m pip install -r research/requirements.txt
Set-Location research
..\.venv\Scripts\python.exe -m notebook
~~~

Run stocks.ipynb first to create sp500.csv, then comparison.ipynb to compare models. For offline use, supply at least 5,001 complete daily rows since 1990 with Date, Open, High, Low, Close and Volume columns. These notebooks use a separate data source and do not affect the India dashboard.
