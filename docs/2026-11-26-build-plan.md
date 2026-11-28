# Celeris Demand Control Tower: Build Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the seven raw Celeris files into a traceable demand ledger, a 19-month forecast with ranges, a valid `submission.csv` and a planner dashboard, all from one command.

**Architecture:** A staged pipeline in the `celeris` package. Each stage reads the previous stage's output file and writes one of its own plus a small JSON report. The dashboard reads only `outputs/`.

**Tech stack:** Python 3.11, pandas, numpy, statsforecast, LightGBM, ruptures, pytest, Streamlit, Plotly.

**Spec:** `docs/2026-11-26-celeris-control-tower-design.md`

## Global constraints

- Forecast key is Date × SKU × Region. `test.csv` has 58,219 unique keys, 3,068 series, 595 SKUs.
- Submission: one row per `test.csv` row, non-negative integers, no blanks.
- Read every CSV as text with `keep_default_na=False`. The region alias `NA` (207 rows) otherwise becomes missing.
- Business rules 1 to 7 in the statement are binding. One documented exception to rule 1: 30 rows carry the year 2062 in `Date`; `Load_Timestamp` (always the month after delivery) and the `Year` column both say 2026.
- Forecast unconstrained demand (rule 7). `Units_Sold` equals `Shipped_Units` on 5,574 of 5,636 listed stockout rows, so raw history is constrained.
- No number reaches the dashboard unless a pipeline file holds it. No correction without a row in `issues`.
- Work must be finished by 29 Nov 2026, 11:59 PM IST.

## What the profile established (26 Nov, full files)

| Area | Fact | Used by |
|---|---|---|
| Duplicates | 2,946 identical rows; 736 Record_IDs reloaded with a later timestamp (732 change the units) | Task 2 |
| Record_ID | IDs run 1 to 245,548 in SKU, region, month order. 985 IDs are absent; in 925 of 927 in-series gaps the ID gap equals the month gap | Task 2: lost rows, blank regions |
| Dates | Six formats, all parse. 246 rows with a wrong Month column, 30 with year 2062 | Task 2 |
| Labels | Region 31 spellings and 745 blanks; channel 17 spellings; 12 customers under 220 spellings; SKU variants incl. lost leading zeros | Task 2 |
| Units | 3,362 blank (2,572 recoverable from revenue ÷ price), 218 dashes, 497 negative, 44 with commas. No fractional units | Task 2 |
| Scale errors | Revenue ÷ (units × price) equals 0.01 on 696 rows (units or price ×100), 0.1 on 295 (units or price ×10), 10 on 437 (revenue ×10; units are right) | Task 2 |
| Pack of ten | Some rows hold units per ten at ten times the list price, rounded (4 for 35). The exact value is lost; estimate is ten times the entry, within 5, unless the stockouts file lists the month | Task 2 |
| Prices | Yearly rises match the calendar (2.0, 2.5, 5.0, 9.0, 4.5, 3.7, 3.7 %). The 6 % surcharge of Jul to Dec 2022 explains about 13,100 off-mode rows and is legitimate. Real errors: ×100 on 561, ×10 on 389, ×0.89 on 498 | Task 2, revenue forecast |
| Future prices | Calendar gives +4.5 % on 1 Jan 2027 and +4.0 % on 1 Jan 2028 | Task 6 |
| Order cycles | About 83 % of series order monthly, 10 % every second month, 8 % quarterly; cycles are regular (0.93 to 0.95) | Tasks 5, 6 |
| Stockouts file | 5,830 rows; 4,314 are Electrical Assemblies, Mar 2021 to Sep 2022, roughly half of that family's series-months in the window. 34.8 % of requested units were lost, 7.2 % backordered | Task 3 |
| Backorders | 1,321 rows carry a backorder; the next month is listed for 251 (carried-in matches on all) and unlisted for 1,070, where units run 12 % above the series median. 64 rows have carried-in units with no listed previous month | Task 3 |
| Lifecycle | 138 SKUs launched inside the history, sales start in the launch month. 9 replacements; successors launch 2 to 3 months before the predecessor's EOL | Task 6 |
| Test file | 156 rows fall after an EOL month (forecast 0). 117 rows belong to three planned launches with no history (PMP-020, PTC-029, THM-012). Customer is constant inside the window | Task 6 |
| Events | 68 events, 10 in the forecast window, incl. Orion Driveline North America shutdown Jul to Aug 2027. Lunar New Year and Ramadan move by weeks each year | Tasks 5, 6 |
| Macro | Forecast-window values move a third as much per month as history, so they are projections. Fixes: 2019 auto production in fractions, PMI 4.79 in May 2023, duplicate June 2022, five blanks | Tasks 2, 7 |
| Master | One Precision Machined Parts SKU sits under the wrong business unit; one SKU sells 1 to 4 months before its launch date | Tasks 2, 4 |

## Review focus

1. A file opened and re-saved in Excel changes date text. The cleaner must still parse it or stop with a clear message.
2. A SKU or region the label tables do not know must go to quarantine, never be guessed or dropped silently.
3. A series with no clean rows has no usual order size; scale-error arbitration must fall back to the SKU, then to the whole file.
4. A test series with no history, or with fewer than 12 months, must still get a forecast and a receipt.
5. A stage re-run on unchanged inputs must write identical outputs.

## Files

```
run.py                     one command; runs every finished stage in order
celeris/config.py          label tables, dates, thresholds
celeris/normalize.py       text to canonical values (dates, SKU, region, channel, customer)
celeris/clean.py           Task 2: sales cleaner, issue log, self-checks
celeris/clean_ref.py       Task 2: macro indicators, events calendar
celeris/ledger.py          Task 3
celeris/anomalies.py       Task 4
celeris/features.py        Task 5
celeris/forecast.py        Task 6
celeris/backtest.py        Task 7
app/                       Task 8: Streamlit dashboard
scripts/profile.py         Task 1
tests/make_fixture.py      synthetic data with planted errors and the truth
tests/test_*.py            one file per stage
```

## Tasks

- [x] **Task 1: Profile.** `scripts/profile.py` → `outputs/profile.json`. Run on the real files 26 Nov.

- [x] **Task 2: Clean.** Run on the real files: 245,548 clean rows (the full Record_ID range), key unique, nothing quarantined, 5,792 of 5,830 listed stockout rows equal to `Shipped_Units` before the file is used. Of the 38 misses, 36 are pack-of-ten rounding and 2 were an arbitration flaw, now fixed along with 11 currency rows.
  - Produces: `clean_sales(train, master, test, stockouts) -> (clean, log, quarantine, checks)`; `clean_macro(macro) -> (frame, notes)`; `clean_events(events) -> (events, event_months)`.
  - Writes: `clean_sales`, `issues`, `quarantine.csv`, `clean_macro`, `clean_events`, `event_months`, `dq_report.json`.
  - `clean_sales` columns: `Date, SKU_ID, Region, Product_Family, Business_Unit, SKU_Description, Customer_Name, Sales_Channel, Units_Sold, List_Price_USD, Revenue_USD, Units_Raw, Record_ID, Row_Status, Grade, Fixes`. `Units_Sold` is missing where the value is unknown; `Row_Status` is `observed` or `lost_row`.
  - Accept on real data: key unique; `Units_Sold` equals `Shipped_Units` on at least 99.5 % of listed stockout rows; nothing in quarantine without a reason; counts in `dq_report.json` agree with the table above.

- [ ] **Task 3: Demand ledger.** Built and tested on the fixture; awaiting a run on the real files. `build_ledger(clean, stockouts) -> (ledger, report)`, adding `Shipments, Recorded_Demand, Demand, Demand_Source, Demand_Grade, Backorder_In, Train_Use`. The shortage months are corrected only if the report shows unlisted shipments sitting at the constrained level.
  - Listed month: `Demand = Requested_Units`. Following unlisted month: subtract the backorder; if the result is negative, leave it and grade Unknown.
  - Unlisted Electrical Assemblies months in Mar 2021 to Sep 2022: `Demand = Shipments ÷ fill rate`, fill rate learned per month from the listed rows; grade Inferred.
  - Lost rows and unknown units: estimated from the series' cycle and level; grade Inferred; excluded from model training.
  - Test `test_hide_and_recover`: hide 20 % of listed stockout rows, require the estimate's WAPE against `Requested_Units` to beat using shipments as demand, and report both.

- [x] **Task 4: Anomalies.** Built: `celeris/anomalies.py` writes `anomaly_register.csv` (data errors, supply limits, demand events explained from the calendar, structural changes, master-data conflicts). Original spec: `detect(ledger, events, issues) -> register` with `Type` in `data_error, supply_limit, demand_event, structural_change, lifecycle, unknown` and `Action` in `fixed, modelled, excluded, kept`.
  - Expected value in pass one is the series' median by cycle position and calendar month.
  - Tests: planted bulk orders are flagged `demand_event` and kept; no fixed error reappears; every calendar event with a demand effect has at least one register row.

- [ ] **Task 5: Features and drivers.** `make_features(ledger, macro, events, event_months, master, origin) -> frame` uses only months up to `origin` for anything learned. `lead_lag(ledger, macro) -> findings`.
  - Intermittency class from ADI 1.32 and CV² 0.49. Cycle period, phase and stability from the current customer's months. Holiday features are `Share_Of_Month` from `event_months`. Macro at lags 0 to 12.
  - A lead/lag finding is kept only if its sign and lag hold in three separate periods.
  - Test `test_no_future_leak`: features for origin T are identical when months after T are altered.

- [ ] **Task 6: Forecast.** First slice built: ordering cycle, family-region seasonality and recent order size, with seasonal naive and a flat mean as benchmarks, one 19-month backtest from Mar 2025, and a valid `submission.csv` from whichever method has the lowest WAPE. Full version: `fit(ledger, features, origin) -> model`; `predict(model, keys, horizon=19) -> frame` with `P10, P50, P90, Baseline, Seasonality, Offset, Macro, Events, Lifecycle, Customer_Channel, Other, Order_Month`.
  - Baselines: seasonal naive and ETS; Croston-SBA and TSB as intermittent benchmarks.
  - Rules: 0 after an EOL month (156 test rows); planned launches start from `Replaces_SKU` with a ramp learned from the six past replacements; 2027 and 2028 list prices from the calendar.
  - Tests: receipt factors multiply to `P50` within 1e-6; `submission.csv` has 58,219 rows matching `test.csv` keys, whole and non-negative.

- [ ] **Tasks 5 to 7, first full pass built** (`celeris/model.py`): 38 features per series and month ahead; one LightGBM model across all series predicting demand ÷ usual order size, weighted so the L1 objective equals WAPE; rolling backtest at Mar 2024, Sep 2024 and Mar 2025, each trained only on months up to its origin; P10 and P90 from quantile models with coverage measured; an additive receipt per forecast that sums to P50. The submission switches to the model only if it beats the cycle baseline on average WAPE. Still open: lead/lag study, macro and customer run two ways, 13 origins with the last two held out.

- [ ] **Task 7: Backtest.** `backtest(ledger, origins) -> frame`. Origins every 3 months from Mar 2022 to Mar 2025; the last two held out. Macro and customer each run two ways (as in the file, frozen at origin).
  - Reports WAPE and bias by family, region, horizon, demand type and lifecycle status, and P10 to P90 coverage. The driver layer ships only if it beats the baseline-only forecast on the held-out origins.

- [x] **Task 8: Dashboard.** Built: `app/Home.py`, five required views plus worklist, stockouts and lost sales, lifecycle and download; run headlessly in `tests/test_app.py`. Original spec: `streamlit run app/Home.py`. Five required views, then worklist, procurement plan (demand side), what-if, stockouts and lost sales, data download.
  - Test: every figure on a view equals the value in its source file for a fixed filter.

- [ ] **Task 9: Package.** `claims.json` (each on-screen insight with its test), method note, README with setup, final submission check.

## Tier coverage

| Workstream | Core | Advanced | Expert |
|---|---|---|---|
| Cleaning | Task 2 | Task 2 (reconcile, units, currency, missing rows, indicators) | Task 2 tests, `run.py`, `dq_report.json` |
| Anomalies | Task 4 | Tasks 3 and 4 (breaks, pre-buy, holidays, stockouts, unconstrained demand) | Task 4 (cycle changes, customer switches, lost accounts, master vs transactions) |
| Features | Task 5 | Task 5 (lead/lag, events, lifecycle) | Task 5 (lag stability, EV shift) |
| Forecasting | Task 6 baselines, Task 7 | Tasks 6 and 7 (intermittent, global model, rolling origin) | Task 6 (launches, EOL, events, ranges, totals) |
| Dashboard | Task 8 five views | two optional views | four optional views, deployed |

## How we work

Each stage is written and tested here against `tests/make_fixture.py`, then run on the real files, and its JSON report comes back before the next stage starts. The fixture grows whenever the real data shows a pattern it lacks.
