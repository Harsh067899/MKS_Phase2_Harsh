# Celeris Demand Control Tower
 
MKS AI/ML Hackathon, Phase 2 · Demand Forecasting & Planning Control Tower
 
**Live demo:** https://forecastformks.streamlit.app
 
Celeris knew what it shipped, not what customers wanted. This project rebuilds demand from a messy ERP extract, forecasts November 2026 to May 2028 for every SKU and region, and explains every number.
 
The forecast file is [`outputs/submission.csv`](outputs/submission.csv): 58,219 rows, one per row of `test.csv`.
 
## Results on the hackathon data
 
| Step | Result |
|---|---|
| Cleaning | 248,248 raw rows became 245,548, one per Date-SKU-Region. Every fix is logged with an evidence grade. |
| Cleaning check | Matches `Shipped_Units` in the stockouts file on 99.4% of 5,803 rows, measured before that file is used. |
| Lost data | Record_ID order locates 982 lost rows and restores 737 blank regions. |
| Demand, not shipments | On 3,672 months with known demand, the stockout correction cuts error from 0.338 to 0.112. |
| Forecast accuracy | WAPE 0.321, against 0.345 for the cycle baseline and 0.359 for seasonal naive. Rolling backtests, 19 months ahead, from three origins. |
| Ranges | P10 to P90 holds 82% of actual values on the held-out backtest (target 80%). |
 
Accuracy is measured against our own rebuilt demand, because the true forecast-window values are not available. More limits are listed in [`outputs/method_note.md`](outputs/method_note.md).
 
## How it works
 
1. **Clean with evidence.** Each correction is graded: Proven (a business rule), Confirmed (a second field or file), Inferred (statistics) or Unknown (left missing).
2. **Rebuild demand.** Shipments stay as recorded. Demand is restored from the stockouts file, and estimated from the month's fill rate where a shortage is known but unlisted.
3. **Register anomalies.** Errors, supply limits, demand events, structural changes and master-data conflicts, each with a reason and the action taken.
4. **Forecast in two layers.** A cycle baseline carries order size, ordering cycle and seasonality. One LightGBM model across all series learns the adjustment.
5. **Validate without the future.** Each backtest is trained only on months up to its origin. The model is used because it beat both benchmarks.
## Run it
 
```
pip install -r requirements.txt
streamlit run app/Home.py
```
 
The dashboard reads the files in `outputs/`, which are included in this repo.
 
To rebuild everything from the raw files, put the seven hackathon CSVs in `data/raw` (do not re-save them from Excel) and run:
 
```
python run.py --data data/raw --out outputs
```
 
This takes about 15 minutes. The raw files are not part of this repo.
 
To run the tests:
 
```
pip install pytest
python -m pytest -q
```
 
## The dashboard
 
One app with shared filters (family, region, channel, customer, SKU).
 
| Section | What it shows |
|---|---|
| Start here | The story in six steps and the key findings |
| Executive overview | Units and revenue from history into the forecast, and the mix |
| What happened | Data health, demand explorer, anomaly monitor, stockouts and lost sales, macro lead/lag |
| What will happen | Forecast and accuracy, lifecycle |
| Why this forecast | The reasoning behind any single forecast, in words and charts |
| Decisions | Planner worklist, cover planner, live what-if |
| Download | Every output file |
 
## Repo layout
 
```
run.py            one command for the whole pipeline
celeris/          cleaning, demand ledger, anomalies, forecast, model, insights
app/Home.py       Streamlit dashboard
outputs/          pipeline results the dashboard reads, including submission.csv
tests/            tests on synthetic data with planted errors
scripts/          data profiler
```
 
## Main output files
 
| File | What it holds |
|---|---|
| `submission.csv` | The forecast |
| `forecast.parquet` | Per forecast row: P10, P50, P90 and what moved the number |
| `demand_ledger.parquet` | Shipments, recorded demand and estimated demand per row |
| `anomaly_register.csv` | Every flagged point: type, reason, action, evidence grade |
| `issues.parquet` | One row per correction: raw value, clean value, grade, evidence |
| `model_p50.txt` | The trained model, reloaded by the what-if and explanation views |
| `run_report.json`, `dq_report.json` | All checks, backtest scores and data-quality counts |
| `method_note.md` | Method, results and limits, written from the run |
 