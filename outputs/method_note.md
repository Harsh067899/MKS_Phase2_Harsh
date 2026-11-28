# Celeris Demand Control Tower: method note

Every figure below was written by the pipeline on its last run.

## Approach

1. **Clean with evidence.** Each correction is logged with its raw value, clean value and a grade: Proven (a business rule), Confirmed (a second field or file), Inferred (statistics) or Unknown (left missing).
2. **Rebuild demand.** Shipments are kept as recorded. Demand is restored from the stockouts file where it lists the month, and estimated from the month's fill rate where the shortage is known but unlisted.
3. **Register anomalies.** Errors, supply limits, demand events, structural changes and master-data conflicts are listed with reason and action.
4. **Forecast in two layers.** A cycle baseline carries order size, ordering cycle and seasonality. One LightGBM model across all series learns the adjustment from history, macro, events, lifecycle, customer and product features.
5. **Validate without the future.** Rolling backtests forecast 19 months ahead, each trained only on months up to its origin. The model is used only because it beat both benchmarks.

## Results

- 248,248 raw rows became 245,548 clean rows, one per Date-SKU-Region, with 0 quarantined.
- **Cleaning checked against an independent answer key:** 99.4%. 5,767 of 5,803 listed stockout rows equal Shipped_Units before that file is used. The misses are entries rounded to packs of ten.
- **Record_ID order recovers what the extract lost:** 982 rows. IDs run in SKU, region, month order, so a gap pins down a missing transaction. The same order restored 737 blank regions.
- **Shipments understate demand; the correction is measured:** 0.338 to 0.112. On 3,672 months where requested units are known, estimating demand from the month's fill rate cuts the error by this much, with +0.7% bias.
- **The chip shortage hid demand in Electrical Assemblies:** 79,676 units. 34% of that family's demand from 2021-03 to 2022-09 never appeared as shipments. A forecast trained on shipments would carry that shortfall forward.
- **Stockouts cost real sales:** $82.1M. 81,827 units were never shipped in listed stockout months, valued at list price. A further 16,886 were only delayed.
- **Many zero months are scheduled, not random:** 17% of series. 294 series order every second month and 238 quarterly. Forecasting the cycle beats averaging across it.
- **Customers bought early before the announced 2023 price rise:** +18% then -13%. December 2022 against the Decembers either side, then January 2023 against the Januaries either side. It is the only rise the calendar shows as announced ahead.
- **Demand is moving from combustion to electric parts:** EV +246%, Universal +7%, ICE -23%. Change in units from 2022 to 2025 by powertrain application, existing regions only.
- **Strongest macro link that holds in both halves of the history:** New_Vehicle_Orders_Index leads Electrical Assemblies by 1 months. Correlation +0.94 overall, +0.96 and +0.74 in the two halves. 18 of 56 family-indicator pairs pass. With that many pairs tried at 13 lags each, some pass by chance, so this is a lead to check and not a rule.
- **The trained model beats both benchmarks in every backtest:** 0.321 WAPE. Against 0.345 for the cycle baseline and 0.359 for seasonal naive, 19 months ahead from 3 origins. Monthly totals are off by 5% to 10%.
- **Ordering behaviour, not the economy, drives the forecast:** Order pattern 58%, Macro 10%. Share of forecast movement by driver group: Order pattern 58%, Demand history 18%, Macro 10%, Product and region 8%, Events 4%, Customer and channel 1%, Lifecycle 1%.
- P10 to P90 holds 82% of actual values on the 2025-03 backtest after widening by x1.15 (target 80%).

## Limits

- Accuracy is measured against our own rebuilt demand, because the true forecast-window values are not available.
- Pack-of-ten entries were rounded in the source; their units are within 5 of the true value unless the stockouts file lists the month.
- Receipts show what the model used. They are not proof of cause.
- The procurement view is demand-side only: the data has no stock on hand, lead times or order minimums.
- Forecast revenue assumes the 2026 list price plus the calendar's planned rises.
