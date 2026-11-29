# Celeris Demand Control Tower: Design
 
This document describes what was built: the high-level design, the low-level design, the decisions behind it and what is new in the approach. Every figure comes from the pipeline's run on the hackathon data (`outputs/run_report.json`).
 
## 1. The problem in one paragraph
 
Celeris plans procurement, production and inventory from monthly forecasts per SKU and region. Its only history is an ERP extract of shipments. Each number in it mixes three things: what customers wanted, what Celeris could supply, and what the ERP recorded wrongly. A forecast trained on that mix repeats past shortages and data errors. So the work has two halves: first rebuild demand with evidence, then forecast it and explain it.
 
## 2. High-level design
 
```mermaid
flowchart TD
  A["7 raw CSV files"] --> B["Clean with evidence<br/>clean.py, clean_ref.py"]
  B --> C["Demand ledger<br/>ledger.py"]
  C --> D["Anomaly register<br/>anomalies.py"]
  C --> E["Cycle baseline<br/>forecast.py"]
  E --> F["LightGBM model, backtest, ranges, receipts<br/>model.py"]
  F --> G["Findings, lead/lag, method note<br/>insights.py"]
  B --> O[("outputs folder")]
  C --> O
  D --> O
  F --> O
  G --> O
  O --> H["Dashboard<br/>app/Home.py"]
  O --> S["submission.csv"]
```
 
Design rules that hold across the system:
 
| Rule | How it is enforced |
|---|---|
| One command rebuilds everything | `python run.py --data <raw> --out outputs` |
| No correction without a record | Every fix writes a row to `issues` with raw value, clean value, grade and evidence |
| No number on screen that the pipeline did not write | The dashboard reads only files in `outputs/` |
| No use of the future | Each backtest blanks all months after its origin; a test alters those months and checks nothing changes |
| The model must earn its place | `submission.csv` comes from the model only if it beats the baseline in the backtest |
 
### Stages
 
| Stage | Input | Output | Purpose |
|---|---|---|---|
| Clean | `train`, `sku_master`, `test` keys, `inventory_stockouts`, `macro_indicators`, `events_calendar` | `clean_sales`, `issues`, `quarantine`, `clean_macro`, `clean_events`, `event_months`, `dq_report.json` | One row per Date-SKU-Region, every fix graded |
| Ledger | `clean_sales`, stockouts | `demand_ledger` | Shipments kept; demand rebuilt with its source |
| Anomalies | ledger, issues, events | `anomaly_register` | What each unusual point is, why, and what was done |
| Baseline | ledger | `forecast_params`, `submission_baseline.csv` | Ordering cycle, order size, seasonality per series |
| Model | ledger, macro, events, master | `forecast`, `series_profile`, `model_p50.txt`, `forecast_features`, `submission.csv` | Adjustment to the baseline, ranges, receipts, backtest |
| Insights | everything above | `insights.json`, `lead_lag`, `method_note.md`, `run_report.json` | Findings computed from the data |
| Dashboard | `outputs/` | Streamlit app | History, forecast, explanation, decisions |
 
## 3. Low-level design
 
### 3.1 Cleaning (`celeris/clean.py`, `celeris/normalize.py`)
 
All files are read as text with `keep_default_na=False`. A default read turns the region alias `NA` (207 rows) into a missing value.
 
Evidence grades:
 
| Grade | Meaning |
|---|---|
| Proven | A business rule in the statement settles it |
| Confirmed | A second field or file agrees |
| Inferred | Statistical judgement |
| Unknown | Not resolved; the value is left missing |
 
Order of operations in `clean_sales`:
 
| Step | Rule | Rows on the real data |
|---|---|---|
| Exact duplicates | Drop identical rows | 2,946 |
| Reloads | Same Record_ID: keep the latest `Load_Timestamp` (rule 2) | 736 |
| Dates | Six formats parsed to a month. `Month` column recomputed from `Date` (rule 1) | 9,821 formats, 246 months |
| Year typo | `Date` in 2062: corrected only when `Load_Timestamp` and the `Year` column agree on the real month | 30 |
| SKU | Case, separators, lost leading zeros; the result must exist in `sku_master` | 3,683 |
| Region | Alias table for the six regions | 6,117 |
| Blank region | Recovered from Record_ID order (below) | 737 |
| Channel, customer | Alias table; customer typos matched to the nearest known name | 3,683 and 2,455 |
| Prices | List price per SKU and year = most common price across regions (rule 4), with the Jul to Dec 2022 surcharge handled separately | 999 decimal shifts, 498 in another currency |
| Units | Three-way check of units, price and revenue (below) | see table |
| Lost rows | Record_ID gaps (below) | 982 |
| Stockouts file | Measured against `Shipped_Units` first, then used to fill what cleaning could not | 63 |
 
**Record_ID order.** IDs run 1 to 245,548 in SKU, region, month order. Two uses:
 
- `recover_region`: a row with a blank region is placed in the neighbouring series whose month sequence it continues.
- `lost_rows`: a gap in the IDs inside a series that equals a gap in its months is a transaction missing from the extract. The row is added with unknown units.
**Units, price and revenue** (`resolve_units`). Fixed rules where the direction of the error is known:
 
| Pattern | Decision | Grade | Rows |
|---|---|---|---|
| Units blank, revenue ÷ list price is whole | Units = revenue ÷ list price | Proven | 2,545 |
| Units exactly 10 or 100 times revenue ÷ list price | Units error; use revenue ÷ list price | Proven | 358 |
| Revenue exactly 10 times units × list price | Revenue error; keep units | Inferred | 425 |
| Price ten times list, row internally consistent, units far below the series' usual order | Entered per pack of ten and rounded; units ≈ 10 × entry (within 5) | Inferred | 385 |
| Price at a fixed fraction of list (0.89 on every such row), row internally consistent | Price entered in another currency; price and revenue corrected, units kept | Proven (price) | 498 |
| Negative units and revenue | Sign error | Inferred | 491 |
| Dash or blank units with price 0 | No order | Inferred | 667 |
| Units and revenue both blank on a priced row | Left missing | Unknown | 332 |
 
Real one-off orders reconcile with revenue, so they pass through untouched.
 
Reference files (`clean_ref.py`): macro duplicate month dropped, 2019 auto production converted from fractions to percent, a decimal slip in PMI fixed, five blanks interpolated. Events get day-level start and end, the share of each month they cover, and a flag for whether they are knowable in advance.
 
### 3.2 Demand ledger (`celeris/ledger.py`)
 
Each row keeps `Shipments`, `Recorded_Demand`, `Demand`, `Demand_Source`, `Demand_Grade` and `Train_Use`.
 
| Case | Demand | Rows |
|---|---|---|
| Month listed in the stockouts file | `Requested_Units` | 5,830 |
| Month after a listed backorder, not itself listed | Shipments minus the backorder; left as shipped if that would be negative | 1,034 (14 unclear) |
| Electrical Assemblies, Mar 2021 to Sep 2022, not listed | Shipments ÷ that month's median fill rate | 1,643 |
| Lost row or unknown units | Estimated from the series' cycle for display; excluded from training | 1,287 |
| Everything else | Shipments | 235,740 |
 
The unlisted shortage months are corrected only because the data supports it: their shipments sit at 0.81 of the series' normal level, the same as listed stockout months (0.80), while listed requested units sit at 1.23.
 
`detect_cycle` looks at the last 24 months and accepts a 1, 2 or 3-month ordering cycle if it explains at least 85% of them. Otherwise the series is treated as irregular with an order rate.
 
### 3.3 Anomaly register (`celeris/anomalies.py`)
 
| Type | Source | Rows |
|---|---|---|
| Data error | Value-changing fixes from the cleaning log, plus lost rows | 10,322 |
| Supply limit | Ledger rows where demand differs from shipments | 8,521 |
| Demand event | Order months at 2.5 times or 0.4 times the series' rolling median, explained from the events calendar (disruption, holiday, customer event, logistics, early buying, payback) or kept as a one-off order | 3,921 |
| Unexplained | Low months with no stockout and no calendar event; kept and flagged | 2,696 |
| Structural change | Customer switch, ordering-cycle change, permanent level change, lost account (no order for 6 or more months after 12 or more order months), level shift in order size (two stretches of at least 12 order months that differ by 1.5 times or more) | see `run_report.json` |
| Master data conflict | Sales before the master launch date; a family under the wrong business unit | 2 |
 
Each row carries a reason, the action taken and an evidence grade. Errors are fixed; events are kept.
 
### 3.4 Cycle baseline (`celeris/forecast.py`)
 
Per series, at a given origin:
 
- **Seasonality:** twelve factors per family and region from the last three full calendar years.
- **Level:** mean deseasonalised order size over the order months of the last 12 months (falling back to 24, then all history).
- **Forecast:** `Level × season × on-cycle month × order rate`.
It is scored against simpler benchmarks: seasonal naive, a flat 12-month mean, and two intermittent-demand methods, Croston-SBA and TSB. The backtest also reports irregular series on their own.
 
### 3.5 Trained model (`celeris/model.py`)
 
| Item | Choice |
|---|---|
| Algorithm | LightGBM, one model across all 3,083 series |
| Target | Demand ÷ Level, clipped to 0 to 8 |
| Loss | L1, each row weighted by Level, which makes it the same as WAPE in units |
| Shape | Direct multi-horizon: one row per series and month ahead (1 to 19), horizon as a feature |
| Training rows | 22 origins, every 3 months from Jun 2021; 1,288,694 rows in total |
| Settings | 300 trees, learning rate 0.06, 48 leaves, at least 200 rows per leaf, fixed seed |
 
Features (44):
 
| Group | Features |
|---|---|
| Order pattern | months ahead, calendar month, seasonal factor, on-cycle flag, order rate, baseline pattern, cycle period, regular flag |
| Demand history | order-size variability, zero share, 6-month trend, year-on-year change, months since last order, last order vs usual, months of history |
| Macro | each of 8 indicators three months before the target month, and its change since the origin |
| Events | holiday share of the month, list-price rise this and next year, rise announced, customer shutdown |
| Lifecycle | SKU age, months to end of life |
| Customer and channel | customer, channel |
| Product and region | family, region, powertrain, size class |
 
Other parts:
 
- **Backtest:** origins Mar 2024, Sep 2024 and Mar 2025, each 19 months ahead, each trained only on rows whose target month is at or before the origin.
- **Ranges:** quantile models at 10% and 90%, widened by a factor set on one backtest (Sep 2024) and checked on another (Mar 2025).
- **Receipts:** LightGBM's exact per-feature contributions are grouped and multiplied by Level, so each forecast is `offset + group contributions` in units. The largest gap between the parts and the forecast is below 1e-11.
- **Special rows:** zero after an end-of-life month (156 rows); planned launches borrow their predecessor's profile through `Replaces_SKU` (117 rows); series too short to size borrow the family-region median (19 rows).
- **Hand-over months:** a successor launches a few months before its predecessor ends. In past replacements the two shared one stream of demand, so in those months the forecast is split between them using the share past successors took. The rule applies only if the history shows the combined demand staying near the earlier level.
- **Silent accounts:** a series with no order for 6 or more months is forecast at zero only if that beat the model on such series in every backtest that had any. Otherwise the model's number stands and the series is flagged.
- **Rule factor:** each forecast row records whether a business rule scaled it, so the saved model, the what-if and the explanation stay consistent.
- **Hierarchy check:** family, region and overall totals are compared in every run.
- **Saved artefacts:** `model_p50.txt` and `forecast_features`, reloaded by the dashboard for the what-if and feature-by-feature views.
### 3.6 Insights (`celeris/insights.py`)
 
- **Findings:** each is computed from the data, and its headline depends on what the number shows.
- **Lead/lag:** year-on-year demand growth per family against each indicator 0 to 12 months earlier. A link is marked stable only if it keeps its sign and at least 0.4 in both halves of the history and at least 0.5 overall. 18 of 56 pairs pass; with that many tested, some pass by chance.
- **Method note:** written from the run's numbers.
### 3.7 Dashboard (`app/Home.py`)
 
One Streamlit app with shared filters (family, region, channel, customer, SKU).
 
| Section | Views |
|---|---|
| Start here | Story, what is different, key findings |
| Executive overview | Units and revenue from history into forecast; mix |
| What happened | Data health and data detective, demand explorer, anomaly monitor, stockouts and lost sales, demand drivers |
| What will happen | Forecast and accuracy, lifecycle |
| Why this forecast | One forecast explained in words, a waterfall, month by month, and feature by feature |
| Decisions | Planner worklist, cover planner, live what-if |
| Download | Every output file |
 
### 3.8 Tests (`tests/`)
 
`make_fixture.py` generates synthetic data with the same error families as the real files and keeps the truth. The tests check recovery per error family, that real bulk orders are kept, that lost rows are found, that the ledger is closer to true demand than shipments, that features do not change when the future is altered, that receipts add up, that the saved model reproduces the forecast, and that every dashboard section runs.
 
## 4. Key decisions and trade-offs
 
| # | Decision | Alternative | Why |
|---|---|---|---|
| 1 | Forecast rebuilt demand | Forecast shipments | Rule 7 asks for unconstrained demand. Shipments as demand carry a 0.338 error on known months |
| 2 | Fix only with evidence; otherwise flag | Fix anything that looks odd | A real ten-times order looks like a unit error. Revenue tells them apart |
| 3 | Fixed rules per error family | Pick the value nearest the series' usual size | The nearest-value rule failed in low-shipment months; the stockouts file showed which direction each error runs |
| 4 | Measure cleaning against `Shipped_Units` before using that file | Use it straight away | Using it first would make the 99.4% score meaningless |
| 5 | Correct the dated-2062 rows | Follow rule 1 literally | `Date` itself is wrong there; two other fields agree on 2026 |
| 6 | Two layers: baseline plus model | One tree model on everything | Trees cannot extend a level beyond what they have seen; 19 months is long |
| 7 | One model across all series | One statistical model per series | At most 94 months per series; about a quarter do not order monthly; new SKUs have no history |
| 8 | Direct multi-horizon | Forecast one month and feed it back | No compounding of errors across 19 steps |
| 9 | L1 loss, weighted by Level | Squared error | It matches WAPE, the metric the statement names. It won on WAPE in every backtest (0.321 vs 0.328) |
| 10 | Bottom-up totals | Reconcile separate forecasts per level | Every total is a sum of the same SKU-region rows, so all levels add up by construction |
| 11 | Additive receipt in units | Multiplicative factors | Works with zero months and adds up exactly |
| 12 | Calibrate ranges on one backtest, check on another | Calibrate and check on the same one | Coverage rose from 74% to 82% on data the calibration never saw |
| 13 | Safety buffer sized for one month | Sum the monthly margins over 19 months | A buffer is held and topped up, not bought again each month |
| 14 | Model replaces the baseline only if it wins | Always use the model | The more complex method has to prove itself |
| 15 | Zero forecast for silent accounts only if the backtest supports it | Always zero, or never | A customer who stopped may come back; the data decides |
| 16 | Split demand between predecessor and successor in hand-over months | Forecast both at full level | Past replacements show one stream of demand, not two |
 
## 5. What is new in this approach
 
- **An answer key for cleaning.** `Shipped_Units` in the stockouts file is what `train.csv` should show. Cleaning matches it on 99.4% of 5,803 rows before that file is used. The 36 misses are all pack-of-ten rounding, which cannot be recovered from `train.csv`.
- **Record_ID as evidence.** The ID sequence locates 982 lost rows and restores 737 blank regions.
- **Demand correction that is measured.** On 3,672 months where requested units are known, the fill-rate estimate cuts error from 0.338 to 0.112 with 0.7% bias.
- **Grades and receipts.** Every correction has an evidence grade; every forecast has a receipt that adds up to it. The dashboard recomputes the feature-level reasoning live from the saved model.
- **Findings that cannot overclaim.** Each headline is conditional on its number.
- **A leak test.** The months after a backtest origin are altered and the features must not change.
None of this is a new algorithm. The contribution is in how standard methods are combined and checked.
 
## 6. Results
 
| Measure | Result |
|---|---|
| Clean rows | 245,548 from 248,248 raw; key unique; none quarantined |
| Cleaning vs answer key | 99.4% |
| Model WAPE, average of three backtests | 0.321 |
| Cycle baseline | 0.345 |
| Seasonal naive | 0.359 |
| Error on monthly totals | 5% to 10% |
| P10 to P90 coverage on the held-out backtest | 82% (target 80%) |
| What moves the forecast | Order pattern 58%, demand history 18%, macro 10%, product and region 8%, events 4% |
| Submission | 58,219 rows, whole and non-negative, keys match `test.csv` |
 
## 7. Limits
 
- Accuracy is measured against our own rebuilt demand; the true forecast-window values are not available.
- Bias moved from -10% to +6% across the three backtests. The model does not foresee turns in overall demand.
- Three backtest origins overlap in time, so they are not three independent tests.
- The what-if view shows how the model responds. It is not a causal estimate, and the response to an indicator is not always one-directional.
- Lead/lag links are associations. Many pairs were tested. The global model uses a fixed 3-month macro lag across indicators rather than family-specific lags from the lead/lag scan.
- The planned customer shutdown in 2027 is cut by about two-thirds. That rests on one earlier customer event, a strike, so the cut may be too deep.
- **AI-use disclosure:** AI coding assistants were used to help structure, refactor, debug, and test the pipeline and Streamlit dashboard; all modelling choices, business-rule checks, backtest validations, and reported figures were verified directly on the data and test suite.
- The model reads every indicator three months before the delivery month. The lead/lag study finds that the best lag differs by family (most often one month, sometimes twelve). Feeding family-specific lags into the model is the next step; it was not done because it needs retraining and a fresh backtest.
- The hand-over split for planned launches is learned from six past replacements.
- 2,696 low months in the anomaly register have no explanation and are flagged for review.
- Level shifts and lost accounts are detected with fixed thresholds, set in `celeris/config.py`.
- The cover planner is demand-side only: the data has no stock on hand, lead times or order minimums.
- Forecast revenue assumes the 2026 list price plus the calendar's planned rises.
 