# Celeris Demand Control Tower: Design

Date: 26 Nov 2026 · Status: approved; assumptions checked against the full data on 26 Nov · Owner: Harsh

## 1. What we are building and why

Celeris planners decide procurement, production and inventory from monthly forecasts per SKU and region. The only history they have is an ERP extract of shipments. Each number in it mixes three things: real demand, supply limits (stockouts and backorders), and record errors.

We are building a system that:

1. rebuilds the best evidence-supported estimate of unconstrained demand for every eligible SKU, region and month, keeping the original shipment figure, the evidence and the reason for every change;
2. forecasts demand for Nov 2026 to May 2028 (19 months) as a set of named parts, so each number can be explained;
3. shows a planner where to look, whether to trust a number, and what to do.

The aim is a finale seat (top 10 to 15 of 122) with a solution that is working, correct and explainable, as opposed to a black-box forecast.

## 2. Who it is for

| Person | Needs | Gets |
|---|---|---|
| Planner | Which of about 3,000 forecasts need a decision, and why | Worklist, one-sentence reason, confidence label, suggested action |
| Manager | Headline, risk and money | Executive overview, lost sales in dollars, value of the P90 cover |
| Jury | Proof of rigour | Tests, backtest, claims table, one-command run |

## 3. Goals, non-goals, anti-goals

**Goals**

- Core, Advanced and Expert tiers on all five workstreams.
- Every correction and every forecast number traceable to its evidence.
- One command rebuilds everything. The dashboard reads only pipeline outputs.
- Every screen gives the answer in a sentence before it shows a chart.

**Non-goals** (my calls; say if you disagree)

- A free-text chat assistant.
- Deep learning models.
- Planner edits or overrides saved back into the system.

**Anti-goals** (each would make this a failure even if it runs)

- A number on the dashboard that the pipeline did not produce.
- A fix with no recorded reason.
- A driver claim with no test behind it.
- Forecasting shipments instead of demand (breaks Rule 7).
- Filling missing rows with zero (breaks Rule 3).

## 4. Constraints

From the statement and the HackerEarth rules:

- Submission: one row for every row of `test.csv` (58,219), non-negative integers, no blanks.
- Forecast grain: Date × SKU × Region, the key in `sample_submission.csv`. The statement gives each SKU-region one customer at a time, so customer and channel are attributes, not extra key columns. Stage 1 asserts that `test.csv` has exactly one row per Date-SKU-Region and stops if it does not.
- Dashboard: any tool, runs locally with documented setup, reads pipeline outputs. One app with a training-data part and a prediction part that share the same filters (family, SKU, region, channel, customer). History and forecast sit on one continuous timeline with the forecast clearly marked.
- Business rules 1 to 7 are binding.
- Solo entry. Work done inside the hackathon window, which closes 29 Nov 2026, 11:59 PM IST. Open-source libraries allowed.
- Not stated anywhere yet: how entries are scored, and what is uploaded besides the CSV.

## 5. Approaches considered

| | Approach | Strength | Weakness |
|---|---|---|---|
| A | One global LightGBM model, SHAP, charts | Fast to build, accurate at short range | Trees cannot extend a trend past what they were trained on (19 months is long). Explanations come after the fact. Cleaning, anomalies and forecast stay disconnected. |
| B | Classical statistics per series only | Readable, handles trend and seasonality | Cannot share learning across 3,000 series. Weak on macro, events and new launches. |
| C | Demand ledger plus layered readable model | One explanation serves cleaning, anomalies and forecasting. Every number has a receipt. | More parts to build, though each is small and testable. |

**Chosen: C.** It matches what was asked for in conversation: a readable model that backs up its claims and lets the thinking be traced. Safeguard: the ML driver layer stays only if the backtest shows it beats the forecast without it.

## 6. Deliverables

| # | Deliverable | Form | Workstream |
|---|---|---|---|
| 1 | Submission | `submission.csv` | Forecasting |
| 2 | Pipeline | Code repo, one command, tests, README | All |
| 3 | Demand ledger | Parquet: recorded value, corrected value, unconstrained demand, reason, evidence grade | Cleaning, Anomalies |
| 4 | Data-quality report | JSON plus a readable summary | Cleaning |
| 5 | Anomaly register | Parquet: type, error or event, evidence, action taken | Anomalies |
| 6 | Driver findings | Lead/lag table per family with a stability check | Features |
| 7 | Backtest report | WAPE and bias by family, region and horizon, model against baselines | Forecasting |
| 8 | Forecast file | P10, P50, P90 and the parts behind each number | Forecasting |
| 9 | Dashboard | Streamlit app: 5 required views plus optional views | Dashboard |
| 10 | Method note | Short document for the jury | All |

## 7. Workflow

```mermaid
flowchart TD
  A["7 raw CSV files"] --> B["1. Profile"]
  B --> C["2. Clean with business rules"]
  C --> D["3. Rebuild true demand (ledger)"]
  D --> E["4. Anomaly register"]
  E --> F["5. Features and drivers"]
  F --> G["6. Forecast"]
  G --> H["7. Backtest"]
  H -->|"keep ML layer only if it wins"| G
  G --> I["8. Check and package"]
  I --> J[("outputs folder")]
  J --> K["Dashboard: history part"]
  J --> L["Dashboard: forecast part"]
  J --> M["submission.csv"]
```

| Stage | What it does | Output | How we check it |
|---|---|---|---|
| 1. Profile | Reads all 7 files. Counts, ranges, label variants, gaps. | `profile.json` | Totals match the file sizes in the statement |
| 2. Clean | Date is authoritative. De-duplicate on Record_ID, keep latest Load_Timestamp. Standardise labels. Reconcile units × price = revenue using the price rule. Fix unit and currency errors. Build the expected grid from lifecycle dates and region opening, then classify every missing row. Clean the indicators. | `clean_sales.parquet`, `dq_report.json` | Pass/fail test per business rule. Every raw row is accounted for: kept, merged, fixed, or set aside in a quarantine table with a reason. |
| 3. Rebuild demand | Keeps three columns: shipments, recorded demand, estimated demand. Listed stockouts: demand = Requested_Units, which the statement defines as true demand for the month. The file defines backordered units as shipped in the following month, so they are removed from that month and not counted twice. If the result would be negative, nothing is subtracted and the month is graded Unknown. Unlisted stockouts: detect, estimate, grade as Inferred. | `demand_ledger.parquet` | Hide some listed stockouts, check the method finds them and recovers the number. This measures the method on listed months only and does not prove every unlisted one is found. |
| 4. Anomalies | Three steps. Detect: flag points far from expected, and structural breaks. Classify: data error, supply limit, demand event, structural change, lifecycle, or unknown. Act: fix only with evidence, otherwise keep the value and label it. | `anomaly_register.parquet` | Known events from the calendar are found. Fixed errors do not reappear. |
| 5. Features and drivers | Calendar, lags, rolling statistics, intermittency class, ordering cycle, lifecycle, events, macro at several lags. Lead/lag study per family. | `features.parquet`, `driver_findings.json` | A lag is kept only if it holds in separate time periods |
| 6. Forecast | Baselines, order timing, baseline size, driver model, ranges. Lifecycle rules applied. | `forecast.parquet`, `submission.csv` | Zero after EOL. No sales before launch. Family and region totals equal the sum of their SKUs. |
| 7. Backtest | Rolling origin, 19 months ahead, one origin every 3 months from Mar 2022 to Mar 2025 (13 origins). Reported by horizon, family, region, demand type and lifecycle status, always next to the baselines. Checks that the P10 to P90 range holds about 80% of actual values. | `backtest.parquet` | Each origin is forecast using only what was knowable then (see notes) |
| 8. Check and package | Validates the submission and builds the claims table. | `claims.json` | Row count and keys match `test.csv`; integers, no blanks |

Two points on the flow:

- **Two passes.** Finding anomalies needs an expected value, and a good expected value needs clean data. Pass one uses a simple robust seasonal profile to flag points. Pass two fits the real models with those points handled.
- **Backtest truth.** Accuracy is measured against rebuilt demand, because that is what Rule 7 asks us to forecast. We also report it against raw shipments so the effect of our corrections is visible.
- **Macro in the backtest.** The real forecast uses the macro values the file gives for the forecast window. If those are projections, a backtest fed with actual later values would flatter the model. So the backtest runs two ways, with actual later values and with values frozen at the origin, and the gap shows how much the forecast depends on macro being right.
- **Overlap.** The 13 origins overlap in time, so they are not 13 independent tests. They show stability, and the report says so.
- **Point in time.** For each origin, everything learned from the data is recomputed using only months up to that origin: stockout estimates, anomaly flags, cycles, seasonal indexes and driver lags. The reference files carry no record of when each fact became known, so the rule there is by type. Planned items (price changes, holidays, announced EOL and launch dates) count as known in advance. Unplanned ones (disruptions, supply constraints) count only once they have started.
- **Held-out origins.** The two latest origins are not used to choose models or set ranges. The reported accuracy and coverage come from them, by horizon and demand type. The spread across all origins is reported too, and no claim of independent proof is made.
- **Customer and channel in the backtest.** The real task hands us the customer and channel for every forecast month in `test.csv`, so a backtest that knows them matches the real task. As a check, the backtest also runs with both frozen at the origin, and the gap shows how much the forecast leans on that knowledge.

## 8. The model

| Job | Method | Question it answers |
|---|---|---|
| Order timing | Cycle detection per SKU-region. TSB (a Croston-type method) for irregular buyers. | Will this customer order this month? |
| Baseline size | Level and trend of order size, measured on order months only, with seasonality taken out | How big is a normal order? |
| Seasonality | Monthly index estimated separately from the baseline: a blend of the SKU’s own pattern and its family-region pattern, leaning on the SKU only as far as its history supports | How does the time of year change it? |
| Drivers | LightGBM, one model across all SKUs, trained on actual ÷ baseline forecast in log scale. Each baseline forecast used in training is made from an earlier origin, so it never saw the month it is compared with. Trained on order months only, where the ratio is defined; whether an order happens is the timing model’s job. Rows built on Inferred demand get a lower training weight. Known future customer and channel from `test.csv` are features. | How do macro, events, lifecycle and the EV shift move demand? |
| Explanation | SHAP contributions from the driver model | How much did each driver add or remove? |
| Ranges | Backtest errors grouped by horizon and demand type | What are P10, P50 and P90? |
| Anomalies | Robust outlier test on unexplained demand, plus change-point detection | Is this point abnormal, and since when? |

Rules that keep it correct:

- **Receipt.** Forecast = baseline × seasonality × model offset × one factor per feature group, on order months. Every factor is stored with the forecast. Baseline and seasonality come from the statistical decomposition and are counted once. The rest come from the driver model: the offset is its base value, and every feature belongs to exactly one group (macro, events, lifecycle, customer and channel, other). Each group’s factor is its summed SHAP contributions converted from log scale. A test checks that the factors multiply back to the forecast for every row. The receipt labels these as what the model used. Driver findings are worded as “has tended to come before”, never as causes, because nothing in this data can prove a cause.
- **Sharp or smooth.** Exact order months are predicted only for series with a stable cycle, measured on the current customer’s history because a customer change can reset the cycle. Others get chance of an order × order size. In both cases the order size is the receipt value above, which is a size given that an order happens. Croston-SBA and TSB already include the chance of an order, so they are used only as benchmarks and never multiplied by it again.
- **Point forecast.** The driver model is fit with squared error on a log scale, so converting its output back gives a median-type order size, not an average. An average-type version multiplies by a correction factor measured on out-of-sample errors. Median-type forecasts suit an absolute-error score but can sit at zero for irregular buyers and under-forecast totals. The choice is made per demand type from backtest WAPE and bias, and revisited once the scoring metric is known.
- **Totals.** Family, region and company forecasts are sums of SKU-region forecasts. Ranges are not summed (the sum of P90s is not the P90 of the sum); ranges for totals come from backtest errors at that level.
- **New and ending SKUs.** A launch with no history starts from the SKU it replaces, once that link is checked against the transactions, with a launch ramp estimated from past replacements. Without a predecessor it starts from similar SKUs in its family and size class. Nothing is forecast after an EOL month or before a launch month. Both dates are months in `sku_master.csv`, and whether the EOL month itself carries sales is checked on the data.
- **Evidence grades.** Each correction is Proven (a business rule), Confirmed (a second file) or Inferred (statistics).
- **Confidence label.** Three separate ratings on the receipt: data quality (share of history that is Inferred or unresolved; Proven and Confirmed fixes do not lower it), past accuracy (backtest results for that kind of series) and future uncertainty (width of the range, cycle stability). The worklist shows one label, which is the weakest of the three. Cut-offs come from the backtest (for example, thirds of past error), not from chosen numbers. The label is a cautious display rule, not a probability.
- **Wording.** Explanations are filled in from stored numbers. No LLM writes them.
- **Fallback.** If a series has too little history or the driver model cannot score it, the forecast is the statistical baseline alone, and the receipt says so.
- **Run record.** Every output file carries the run ID, settings and training cut-off that produced it.

## 9. Dashboard

One Streamlit app, two parts, shared filters.

| View | Part | Shows | Status |
|---|---|---|---|
| Executive overview | Both | Units and revenue from history into forecast on one timeline. Mix by family, region, channel. Headline 19-month forecast. | Required |
| Data health | Training | Issues by type and file, rows affected, before and after cleaning | Required |
| Demand explorer | Training | Drill-down family → SKU → region → customer. Seasonality, zero months, lifecycle. | Required |
| Anomaly monitor | Training | Flagged points on the series with type, reason, action | Required |
| Forecast and accuracy | Prediction | Forecast against history. Backtest WAPE and bias by family, region, horizon. | Required |
| Planner worklist | Prediction | Ranked forecasts needing a decision, with reason, confidence, action | Optional 1 |
| Procurement plan (demand side) | Prediction | Demand to plan for (P50) and to cover (P90), with the value of the gap. It is not an order quantity, because the data has no stock on hand, lead times or minimum order sizes. | Optional 2 |
| What-if | Prediction | Shift PMI or EV adoption, see which families move | Optional 3 |
| Stockouts and lost sales | Training | Delayed units (backordered, shipped later) and lost units (never shipped), shown separately as the stockouts file records them, in units and dollars by reason, period, family. Estimated stockouts are labelled as estimates. | Optional 4 |
| Lead/lag heatmap, lifecycle, data download | Both | Remaining optional views from the statement | If cheap |

The pasted statement had the “must show” text for Data health and Forecast and accuracy mixed together. The table above is my reading; please confirm against the original.

Calls I made:

- What-if uses scenarios computed by the pipeline, so the app stays read-only. Scenarios stay inside the range seen in history, and the app says so.
- History charts show shipments and rebuilt demand as two labelled lines, never blended.
- Worklist rank = units at stake × a risk factor (from the confidence ratings) × an urgency factor (how soon a dated event such as an EOL or a customer change falls). Volume leads, so a small series with a wide range does not outrank a large one. The exact factors are set in the build plan and shown in the app.
- Revenue forecast carries the last price forward and applies price changes from the events calendar. To be verified on the data.

## 10. What makes it different

- One ledger feeds cleaning, anomalies, forecast and dashboard, instead of four separate pieces.
- Every forecast has a receipt and a confidence label.
- Every correction has an evidence grade, checked by hide-and-recover where possible.
- Every insight on screen is in a claims table with the test that supports it.
- The app opens on what the planner should do, with plain wording.

## 11. Tech

| Purpose | Tool | Why |
|---|---|---|
| Language | Python 3.11 | Standard for this work |
| Data | pandas, pyarrow (Parquet) | Data size is small enough to stay simple |
| Baselines and intermittent methods | statsforecast | Seasonal naive, ETS, Croston and TSB, fast over thousands of series |
| Driver model | LightGBM | Strong on tabular data. Built-in SHAP contributions. |
| Structural breaks | ruptures | Standard change-point detection |
| Tests | pytest | One test per rule and per check |
| Run | Python command (`python run.py`) | Works the same on Windows, macOS, Linux |
| Settings | `celeris/config.py` | Label tables and thresholds in one place, none buried in code |
| Dashboard | Streamlit, Plotly | Quick to build, interactive, free to deploy |
| Versioning | Git, GitHub | History shows the work was done in the window |

## 12. Repo layout

```
celeris/
  run.py            one command for the whole pipeline
  celeris/config.py thresholds and settings
  data/raw/         the 7 CSV files
  src/celeris/      profile, clean, ledger, anomalies, features,
                    forecast, backtest, package
  tests/            rule tests and stage checks
  outputs/          everything the dashboard reads
  app/              Streamlit app
  docs/             this design, method note
```

## 13. Build order

1. **End to end at Core.** Profile, core cleaning, two baselines, a valid submission, five required views.
2. **Demand truth.** Reconciliation, missing rows, stockout rebuild, full anomaly register.
3. **Readable model.** Order timing, driver model, ranges, receipts, rolling backtest.
4. **Planner layer.** Worklist, procurement plan, what-if, lost sales, polish, deploy.

A valid submission exists after step 1 and is replaced as each step improves it. The build plan will list every Core, Advanced and Expert item from the statement with the deliverable that covers it and the test that proves it.

## 14. Left to the builder

Thresholds, the exact feature list, LightGBM settings, chart styling, wording of sentence templates, and file names inside each stage.

## 15. Open items

- **Data inspected on 26 Nov.** All seven files were profiled in full. The facts the pipeline relies on, with their counts, are in the build plan (`docs/2026-11-26-build-plan.md`). Two findings go beyond what this design assumed: Record_IDs run in SKU, region, month order, which recovers blank regions and locates lost rows; and the stockouts file works as an answer key for the cleaning, because `Units_Sold` should equal `Shipped_Units` on every listed row.
- **Scoring and upload items** are unknown.
- **Row counts, resolved:** `macro_indicators.csv` has two rows for June 2022. `sku_master.csv` has 601 distinct SKUs, so nothing is duplicated there.
