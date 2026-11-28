"""Findings, the macro lead/lag study and the method note. Every number is computed here from pipeline data."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from . import normalize as N

MEA = "Middle East & Africa"   # opened in Jan 2022; left out of year-on-year comparisons so its launch is not read as growth


def lead_lag(ledger: pd.DataFrame, macro: pd.DataFrame, max_lag: int = 12) -> pd.DataFrame:
    """Year-on-year demand growth per family against each indicator 0 to 12 months earlier."""
    L = ledger[ledger["Region"] != MEA]
    fam = L.pivot_table(index="_mi", columns="Product_Family", values="Demand", aggfunc="sum").sort_index()
    growth = np.log(fam.where(fam > 0)).diff(12)
    mac = macro.assign(_mi=macro["Date"].map(N.ym_to_mi)).set_index("_mi").drop(columns="Date").sort_index()
    x = mac.copy()
    for c in mac.columns:
        if "YoY" not in c:
            x[c] = mac[c].diff(12)
    rows = []
    for f in growth.columns:
        for c in x.columns:
            best = None
            for lag in range(max_lag + 1):
                s = pd.concat([growth[f], x[c].shift(lag)], axis=1).dropna()
                if len(s) < 36:
                    continue
                r = float(s.corr().iloc[0, 1])
                if best is None or abs(r) > abs(best[1]):
                    best = (lag, r, s)
            if best is None:
                continue
            lag, r, s = best
            mid = s.index[len(s) // 2]
            r1, r2 = float(s[s.index < mid].corr().iloc[0, 1]), float(s[s.index >= mid].corr().iloc[0, 1])
            rows.append({"Product_Family": f, "Indicator": c, "Lag_Months": lag, "Correlation": round(r, 3), "First_Half": round(r1, 3), "Second_Half": round(r2, 3),
                         "Stable": bool(np.sign(r1) == np.sign(r2) == np.sign(r) and min(abs(r1), abs(r2)) >= 0.4 and abs(r) >= 0.5), "Months": int(len(s))})
    return pd.DataFrame(rows)


def build_insights(ledger: pd.DataFrame, issues: pd.DataFrame, macro: pd.DataFrame, master: pd.DataFrame, report: dict):
    L = ledger
    price = L["List_Price_USD"].fillna(0)
    listed, unl = L["Demand_Source"] == "stockouts_file", L["Demand_Source"] == "unlisted_shortage_estimate"
    a, b = N.ym_to_mi(C.SHORTAGE["start"]), N.ym_to_mi(C.SHORTAGE["end"])
    win = (L["Product_Family"] == C.SHORTAGE["family"]) & L["_mi"].between(a, b)
    rev = issues[issues["field"] == "Revenue_USD"] if len(issues) else pd.DataFrame(columns=["raw", "clean"])
    stake = {
        "lost_units_listed": float(L.loc[listed, "Lost_Units"].sum()), "lost_sales_usd_listed": float((L.loc[listed, "Lost_Units"] * price[listed]).sum()),
        "delayed_units_listed": float(L.loc[listed, "Backordered_Units"].sum()),
        "unmet_units_unlisted_estimate": float((L.loc[unl, "Demand"] - L.loc[unl, "Shipments"]).sum()),
        "unmet_usd_unlisted_estimate": float(((L.loc[unl, "Demand"] - L.loc[unl, "Shipments"]) * price[unl]).sum()),
        "shortage_demand_hidden_units": float((L.loc[win, "Demand"] - L.loc[win, "Shipments"]).sum()),
        "shortage_demand_hidden_share": float((L.loc[win, "Demand"] - L.loc[win, "Shipments"]).sum() / max(L.loc[win, "Demand"].sum(), 1)),
        "revenue_misreported_usd": float((pd.to_numeric(rev["raw"], errors="coerce") - pd.to_numeric(rev["clean"], errors="coerce")).abs().sum()),
        "revenue_rows_corrected": int(len(rev)),
    }
    core = L[L["Region"] != MEA]
    tot = core.groupby("Date")["Demand"].sum()

    def vs(month, others):
        ref = np.mean([tot.get(o, np.nan) for o in others])
        return float(tot.get(month, np.nan) / ref - 1) if ref and not np.isnan(ref) else None
    pre = {"dec_2022_vs_neighbouring_decembers": vs("2022-12", ["2021-12", "2023-12"]), "jan_2023_vs_neighbouring_januaries": vs("2023-01", ["2022-01", "2024-01"])}
    ms = master.assign(SKU_ID=N.canon_sku(master["SKU_ID"])).drop_duplicates("SKU_ID").set_index("SKU_ID")
    pw = core.assign(Powertrain=core["SKU_ID"].map(ms["Powertrain_Application"]), Year=core["Date"].str[:4]).pivot_table(index="Powertrain", columns="Year", values="Demand", aggfunc="sum")
    ev = {k: float(pw.at[k, "2025"] / pw.at[k, "2022"] - 1) for k in pw.index if "2022" in pw and "2025" in pw and pw.at[k, "2022"] > 0}
    y26 = L[L["Date"].str[:4] == "2026"]
    mea = float(y26.loc[y26["Region"] == MEA, "Demand"].sum() / max(y26["Demand"].sum(), 1))
    ll = lead_lag(L, macro)
    ck, led, sub = report["clean"]["checks"], report["ledger"], report["submission"]
    key_share = ck["answer_key_units_equal_shipped"] / max(ck["answer_key_stockout_rows_matched"], 1)
    hr = led.get("hide_and_recover", {})
    cyc = sub.get("series_by_cycle", {})
    n_series = max(sum(cyc.values()), 1)
    F = []

    def add(title, value, detail, evidence):
        F.append({"title": title, "value": value, "detail": detail, "evidence": evidence})
    add("Cleaning checked against an independent answer key", f"{key_share:.1%}", f"{ck['answer_key_units_equal_shipped']:,} of {ck['answer_key_stockout_rows_matched']:,} listed stockout rows equal Shipped_Units before that file is used. The misses are entries rounded to packs of ten.", "run_report.json: clean.checks")
    add("Record_ID order recovers what the extract lost", f"{ck['lost_rows_added']:,} rows", f"IDs run in SKU, region, month order, so a gap pins down a missing transaction. The same order restored {report['clean']['issues'].get('region_blank_recovered', 0):,} blank regions.", "issues.csv, demand_ledger.csv")
    if hr:
        add("Shipments understate demand; the correction is measured", f"{hr['wape_using_shipments_as_demand']:.3f} to {hr['wape_using_shipments_over_fill_rate']:.3f}", f"On {hr['rows']:,} months where requested units are known, estimating demand from the month's fill rate cuts the error by this much, with {hr['bias_using_shipments_over_fill_rate']:+.1%} bias.", "run_report.json: ledger.hide_and_recover")
    add("The chip shortage hid demand in Electrical Assemblies", f"{stake['shortage_demand_hidden_units']:,.0f} units", f"{stake['shortage_demand_hidden_share']:.0%} of that family's demand from {C.SHORTAGE['start']} to {C.SHORTAGE['end']} never appeared as shipments. A forecast trained on shipments would carry that shortfall forward.", "demand_ledger.csv")
    add("Stockouts cost real sales", f"${stake['lost_sales_usd_listed'] / 1e6:,.1f}M", f"{stake['lost_units_listed']:,.0f} units were never shipped in listed stockout months, valued at list price. A further {stake['delayed_units_listed']:,.0f} were only delayed.", "demand_ledger.csv: Lost_Units, Backordered_Units")
    if cyc:
        add("Many zero months are scheduled, not random", f"{(cyc.get('2-month', 0) + cyc.get('3-month', 0)) / n_series:.0%} of series", f"{cyc.get('2-month', 0):,} series order every second month and {cyc.get('3-month', 0):,} quarterly. Forecasting the cycle beats averaging across it.", "series_profile.csv")
    if pre["dec_2022_vs_neighbouring_decembers"] is not None and pre["jan_2023_vs_neighbouring_januaries"] is not None:
        early = pre["dec_2022_vs_neighbouring_decembers"] > 0.05 and pre["jan_2023_vs_neighbouring_januaries"] < -0.03
        add("Customers bought early before the announced 2023 price rise" if early else "No clear early buying before the announced 2023 price rise",
            f"{pre['dec_2022_vs_neighbouring_decembers']:+.0%} then {pre['jan_2023_vs_neighbouring_januaries']:+.0%}",
            "December 2022 against the Decembers either side, then January 2023 against the Januaries either side. It is the only rise the calendar shows as announced ahead.", "demand_ledger.csv, events calendar")
    if ev:
        shift = "EV" in ev and "ICE" in ev and ev["EV"] > ev["ICE"] + 0.05
        add("Demand is moving from combustion to electric parts" if shift else "Demand by powertrain application, 2022 to 2025", ", ".join(f"{k} {v:+.0%}" for k, v in sorted(ev.items(), key=lambda kv: -kv[1])), "Change in units from 2022 to 2025 by powertrain application, existing regions only.", "demand_ledger.csv, sku_master.csv")
    stable = ll[ll["Stable"]].assign(a=lambda d: d["Correlation"].abs()).sort_values("a", ascending=False) if len(ll) else ll
    if len(stable):
        r = stable.iloc[0]
        add("Strongest macro link that holds in both halves of the history", f"{r['Indicator']} leads {r['Product_Family']} by {int(r['Lag_Months'])} months",
            f"Correlation {r['Correlation']:+.2f} overall, {r['First_Half']:+.2f} and {r['Second_Half']:+.2f} in the two halves. {int(len(stable))} of {len(ll)} family-indicator pairs pass. With that many pairs tried at 13 lags each, some pass by chance, so this is a lead to check and not a rule.", "lead_lag.csv")
    elif len(ll):
        add("No macro link is stable across the history", f"0 of {len(ll)} pairs", "Each family-indicator pair was tested at lags of 0 to 12 months. None keeps its sign and strength in both halves, so no macro claim is made.", "lead_lag.csv")
    m = report.get("model", {})
    if "backtest" in m:
        b = m["backtest"]
        tw = [b[o]["monthly_totals_wape"]["model_median"] for o in b if o[:2] == "20"]
        g = m["forecast"]["share_of_movement_by_group"]
        wins = all(b[o]["methods"]["model_median"]["all"]["wape"] < min(b[o]["methods"]["cycle_baseline"]["all"]["wape"], b[o]["methods"]["seasonal_naive"]["all"]["wape"]) for o in b if o[:2] == "20")
        add("The trained model beats both benchmarks in every backtest" if wins else "The trained model against the benchmarks", f"{b['average_wape']['model_median']:.3f} WAPE", f"Against {b['average_wape']['cycle_baseline']:.3f} for the cycle baseline and {b['average_wape']['seasonal_naive']:.3f} for seasonal naive, 19 months ahead from {len(tw)} origins. Monthly totals are off by {min(tw):.0%} to {max(tw):.0%}.", "run_report.json: model.backtest")
        top = sorted(g.items(), key=lambda kv: -kv[1])[:3]
        add("Ordering behaviour, not the economy, drives the forecast" if top[0][0] == "Order pattern" and g.get("Macro", 0) < 0.2 else "What drives the forecast", f"{top[0][0]} {top[0][1]:.0%}, Macro {g.get('Macro', 0):.0%}", "Share of forecast movement by driver group: " + ", ".join(f"{k} {v:.0%}" for k, v in sorted(g.items(), key=lambda kv: -kv[1])) + ".", "forecast.csv receipts")
    out = {"findings": F, "value_at_stake": stake, "early_buying": pre, "powertrain_change_2022_to_2025": ev, "mea_share_of_2026_demand": mea,
           "lead_lag_pairs": int(len(ll)), "lead_lag_stable_pairs": int(ll["Stable"].sum()) if len(ll) else 0}
    return out, ll


def method_note(ins: dict, report: dict) -> str:
    ck = report["clean"]["checks"]
    lines = ["# Celeris Demand Control Tower: method note", "",
             "Every figure below was written by the pipeline on its last run.", "",
             "## Approach", "",
             "1. **Clean with evidence.** Each correction is logged with its raw value, clean value and a grade: Proven (a business rule), Confirmed (a second field or file), Inferred (statistics) or Unknown (left missing).",
             "2. **Rebuild demand.** Shipments are kept as recorded. Demand is restored from the stockouts file where it lists the month, and estimated from the month's fill rate where the shortage is known but unlisted.",
             "3. **Register anomalies.** Errors, supply limits, demand events, structural changes and master-data conflicts are listed with reason and action.",
             "4. **Forecast in two layers.** A cycle baseline carries order size, ordering cycle and seasonality. One LightGBM model across all series learns the adjustment from history, macro, events, lifecycle, customer and product features.",
             "5. **Validate without the future.** Rolling backtests forecast 19 months ahead, each trained only on months up to its origin. The model is used only because it beat both benchmarks.",
             "", "## Results", "",
             f"- {ck['rows_in']:,} raw rows became {ck['rows_out']:,} clean rows, one per Date-SKU-Region, with {ck['quarantined']:,} quarantined."]
    lines += [f"- **{f['title']}:** {f['value']}. {f['detail']}" for f in ins["findings"]]
    m = report.get("model", {})
    if "backtest" in m:
        rc = m["backtest"]["range_calibration"]
        lines.append(f"- P10 to P90 holds {rc['coverage_after'][rc['checked_on']]:.0%} of actual values on the {rc['checked_on']} backtest after widening by x{rc['widening_factor']} (target 80%).")
    lines += ["", "## Limits", "",
              "- Accuracy is measured against our own rebuilt demand, because the true forecast-window values are not available.",
              "- Pack-of-ten entries were rounded in the source; their units are within 5 of the true value unless the stockouts file lists the month.",
              "- Receipts show what the model used. They are not proof of cause.",
              "- The procurement view is demand-side only: the data has no stock on hand, lead times or order minimums.",
              "- Forecast revenue assumes the 2026 list price plus the calendar's planned rises."]
    return "\n".join(lines) + "\n"
