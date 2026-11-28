# Celeris Demand Control Tower

Setup

    pip install pandas numpy pytest pyarrow lightgbm streamlit plotly

Run (put the seven CSV files in `data/raw`, untouched; do not re-save them from Excel)

    python run.py --data data/raw --out outputs

Dashboard (after a run; it reads only the `outputs` folder). Sections: Start here, Executive overview, What happened, What will happen, Decisions, Download

    streamlit run app/Home.py

Test

    python -m pytest -q

After a run, send back `outputs/run_report.json`.

Outputs so far

| File | What it holds |
|---|---|
| `clean_sales.csv` | One row per Date-SKU-Region, with grade and fix codes |
| `issues.csv` | One row per correction: field, raw value, clean value, grade, evidence |
| `quarantine.csv` | Rows whose key could not be resolved |
| `dq_report.json` | Machine-readable data-quality report and self-checks |
| `clean_macro.csv`, `clean_events.csv`, `event_months.csv` | Cleaned reference files |
| `demand_ledger.csv` | Shipments, recorded demand and estimated demand per row, with the source of every difference |
| `forecast_params.csv` | Per series: ordering cycle, order rate, deseasonalised order size |
| `submission.csv` | One forecast per row of `test.csv`, from the trained model if it beats the baseline in the rolling backtest |
| `submission_baseline.csv` | The baseline's forecast, kept for comparison |
| `forecast.csv` | Per test row: P10, P50, P90, baseline, and the receipt (units added or removed by each group of drivers) |
| `series_profile.csv` | Per series: ordering cycle, demand class, usual order size, recent trend |
| `model_p50.txt`, `forecast_features.csv` | The trained model and the feature rows it forecast from; the dashboard's what-if view reloads both |
| `insights.json`, `lead_lag.csv`, `method_note.md` | Findings with their numbers, the macro lead/lag study, and a method note filled in from the run |
| `anomaly_register.csv` | Every flagged point: type, reason, action taken, evidence grade |
| `run_report.json` | Cleaning counts, ledger checks, backtest and submission checks |

Design and build plan are in `docs/`.
