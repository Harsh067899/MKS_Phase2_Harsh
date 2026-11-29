"""Stages 5 to 7: features, one LightGBM model across all series on top of the cycle baseline,
rolling-origin backtest, ranges and a receipt for every forecast.

The model predicts demand divided by the series' usual order size (Level). Rows are weighted by Level,
so the L1 objective is the same thing as WAPE in units."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from . import config as C
from . import normalize as N
from .forecast import H0, H1, croston_sba, fit, seasonal_naive, tsb

HORIZON = 19
BASE = H0 - 24                                   # first month held in the lookup arrays
SPAN = N.ym_to_mi(C.FC_END) + 13 - BASE
CATS = ["Product_Family", "Region", "Sales_Channel", "Customer_Name", "Powertrain_Application", "Size_Class"]
GROUPS = {"Order pattern": ["h", "moy", "season", "on", "rate", "base_norm", "Period", "Regular"],
          "Demand history": ["cv", "zero12", "trend6", "yoy", "since_last", "last_rel", "History_Months"],
          "Macro": ["m3_", "d_"], "Events": ["holiday", "rise_", "announced", "cust_event"],
          "Lifecycle": ["age", "to_eol"], "Customer and channel": ["Customer_Name", "Sales_Channel"],
          "Product and region": ["Product_Family", "Region", "Powertrain_Application", "Size_Class"]}
PARAMS = dict(n_estimators=300, learning_rate=0.06, num_leaves=48, min_child_samples=200, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.8, random_state=7, verbose=-1, n_jobs=-1)


def group_of(col: str) -> str:
    for g, keys in GROUPS.items():
        if any(col == k or (k.endswith("_") and col.startswith(k)) for k in keys):
            return g
    return "Other"


def make_context(ledger, master, macro, events, event_months, test) -> dict:
    ctx = {}
    mac = macro.assign(_mi=macro["Date"].map(N.ym_to_mi)).set_index("_mi").drop(columns="Date")
    ctx["macro"] = {c: mac[c].reindex(range(BASE, BASE + SPAN)).to_numpy(dtype=float) for c in mac.columns}
    em = event_months.assign(mi=event_months["Date"].map(N.ym_to_mi)).merge(events, on="Event_ID")
    hol = {}
    for r in em[(em["Event_Type"] == "Holiday") & (em["Scope_Type"] == "Region")].itertuples():
        hol.setdefault(r.Scope_Value, np.zeros(SPAN))
        if 0 <= r.mi - BASE < SPAN:
            hol[r.Scope_Value][r.mi - BASE] += r.Share_Of_Month
    ctx["holiday"] = hol
    rise = {int(r.Start_Day.year): float(r.Pct) for r in events[(events["Event_Type"] == "Price Change") & events["Description"].str.contains("Annual", case=False)].itertuples() if pd.notna(r.Pct)}
    years = (np.arange(BASE, BASE + SPAN) // 12)
    ctx["rise_this"] = np.array([rise.get(int(y), np.nan) for y in years])
    ctx["rise_next"] = np.array([rise.get(int(y) + 1, np.nan) for y in years])
    ann = {int(r.Start_Day.year) + 1 for r in events[events["Event_Type"] == "Announcement"].itertuples()}
    ctx["announced"] = np.array([float(int(y) + 1 in ann) for y in years])
    cust = {}
    for r in em[(em["Scope_Type"] == "Customer") & ~em["Open_Ended"]].itertuples():
        k = tuple(p.strip() for p in str(r.Scope_Value).split("|"))
        cust.setdefault(k, np.zeros(SPAN))
        if 0 <= r.mi - BASE < SPAN:
            cust[k][r.mi - BASE] = r.Share_Of_Month
    ctx["cust_event"] = cust
    ms = master.assign(SKU_ID=N.canon_sku(master["SKU_ID"])).drop_duplicates("SKU_ID").set_index("SKU_ID")
    ctx["launch"] = ms["Launch_Date"].map(lambda v: N.parse_month(v)[0]).astype(float)
    ctx["eol"] = ms["EOL_Date"].map(lambda v: N.parse_month(v)[0]).astype(float)
    ctx["sku"] = ms[["Product_Family", "Powertrain_Application", "Size_Class", "Replaces_SKU"]]
    last = ledger.sort_values("_mi").groupby(["SKU_ID", "Region"])[["Sales_Channel", "Customer_Name"]].last()
    tk = pd.DataFrame({"SKU_ID": N.canon_sku(test["SKU_ID"]), "Region": N.canon_region(test["Region"]), "Sales_Channel": N.canon_channel(test["Sales_Channel"]),
                       "Customer_Name": test["Customer_Name"]}).drop_duplicates(["SKU_ID", "Region"]).set_index(["SKU_ID", "Region"])
    ctx["hist_attrs"], ctx["test_attrs"] = last, tk
    vals = {"Product_Family": ms["Product_Family"], "Region": pd.Series(list(C.REGIONS)), "Sales_Channel": pd.Series(list(C.CHANNELS)),
            "Customer_Name": pd.concat([last["Customer_Name"], tk["Customer_Name"]]), "Powertrain_Application": ms["Powertrain_Application"], "Size_Class": ms["Size_Class"]}
    ctx["codes"] = {c: {v: i for i, v in enumerate(sorted(set(vals[c].dropna())))} for c in CATS}
    return ctx


def origin_table(D: pd.DataFrame, meta: pd.DataFrame, origin: int):
    """Everything known about each series at the origin. Months after the origin are blanked first."""
    cols = D.columns.to_numpy()
    Dm = D.copy()
    Dm.loc[:, cols[cols > origin]] = np.nan
    P = fit(Dm, meta, origin)
    S = P.attrs["S"]
    X = Dm.to_numpy(dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        l12, p12 = X[:, (cols > origin - 12) & (cols <= origin)], X[:, (cols > origin - 24) & (cols <= origin - 12)]
        pos = np.where(l12 > 0, l12, np.nan)
        P["cv"] = np.nanstd(pos, axis=1) / np.nanmean(pos, axis=1)
        P["zero12"] = np.nanmean(np.where(np.isnan(l12), np.nan, l12 == 0), axis=1)
        P["trend6"] = np.clip(np.nanmean(pos[:, 6:], axis=1) / np.nanmean(pos[:, :6], axis=1), 0.2, 5)
        prev = np.nansum(p12, axis=1)
        P["yoy"] = np.clip(np.nansum(l12, axis=1) / np.where(prev > 0, prev, np.nan), 0.2, 5)
        h, hc = X[:, cols <= origin], cols[cols <= origin]
        last = np.where(h > 0, hc, -1).max(axis=1)
        P["since_last"] = np.where(last >= 0, origin - last, 99)
        P["last_rel"] = np.where(last >= 0, h[np.arange(len(h)), np.clip(last - hc[0], 0, None)] / P["Level"].to_numpy(), np.nan)
        adi = 1 / np.clip(1 - P["zero12"], 1e-9, None)
        P["Demand_Class"] = np.select([(adi < 1.32) & (P["cv"] ** 2 < 0.49), (adi < 1.32), (P["cv"] ** 2 < 0.49)], ["smooth", "erratic", "intermittent"], "lumpy")
    Smat = np.vstack([S.get((f, r), S["_all"]) for f, r in zip(P["Product_Family"], P.index.get_level_values("Region"))])
    return P, Smat


def expand(P, Smat, ctx, origin: int, attrs: pd.DataFrame, horizon: int = HORIZON):
    """One row per series and month ahead. Uses only the origin table plus calendar facts about the target month."""
    K = len(P)
    idx, T = np.repeat(np.arange(K), horizon), np.tile(origin + np.arange(1, horizon + 1), K)
    sku, reg = P.index.get_level_values("SKU_ID").to_numpy(), P.index.get_level_values("Region").to_numpy()
    regular = P["Regular"].to_numpy(dtype=bool)[idx]
    on = np.where(regular, (T % P["Period"].to_numpy()[idx]) == P["Phase"].to_numpy()[idx], True).astype(float)
    season, rate, level = Smat[idx, T % 12], P["Order_Rate"].to_numpy()[idx], P["Level"].to_numpy()[idx]
    X = {"h": T - origin, "moy": T % 12 + 1, "season": season, "on": on, "rate": rate, "base_norm": season * on * np.where(regular, 1.0, rate),
         "Period": P["Period"].to_numpy()[idx], "Regular": regular.astype(float)}
    for c in ("cv", "zero12", "trend6", "yoy", "since_last", "last_rel", "History_Months"):
        X[c] = P[c].to_numpy(dtype=float)[idx]
    for c, arr in ctx["macro"].items():
        X["m3_" + c] = arr[T - 3 - BASE]
        X["d_" + c] = arr[T - 3 - BASE] - arr[origin - BASE]
    zero = np.zeros(SPAN)
    X["holiday"] = np.vstack([ctx["holiday"].get(r, zero) for r in reg])[idx, T - BASE]
    X["rise_this_year"], X["rise_next_year"], X["announced"] = ctx["rise_this"][T - BASE], ctx["rise_next"][T - BASE], ctx["announced"][T - BASE]
    a = attrs.reindex(P.index)
    X["cust_event"] = np.vstack([ctx["cust_event"].get((c, r), zero) for c, r in zip(a["Customer_Name"], reg)])[idx, T - BASE]
    X["age"] = T - ctx["launch"].reindex(sku).to_numpy()[idx]
    X["to_eol"] = np.nan_to_num(ctx["eol"].reindex(sku).to_numpy()[idx] - T, nan=999.0)
    cat = {"Product_Family": P["Product_Family"].to_numpy(), "Region": reg, "Sales_Channel": a["Sales_Channel"].to_numpy(), "Customer_Name": a["Customer_Name"].to_numpy(),
           "Powertrain_Application": ctx["sku"]["Powertrain_Application"].reindex(sku).to_numpy(), "Size_Class": ctx["sku"]["Size_Class"].reindex(sku).to_numpy()}
    for c in CATS:
        X[c] = np.array([ctx["codes"][c].get(v, -1) for v in cat[c]])[idx]
    frame = pd.DataFrame(X).astype("float32")
    for c in CATS:
        frame[c] = frame[c].astype("int32")
    info = pd.DataFrame({"_s": idx, "_mi": T, "_origin": origin, "Level": level, "Baseline": level * season * on * rate})
    return frame, info


def actual(D: pd.DataFrame, info: pd.DataFrame) -> np.ndarray:
    A = np.full(len(info), np.nan)
    ok = (info["_mi"] <= D.columns.max()).to_numpy()
    A[ok] = D.to_numpy(dtype=float)[info["_s"].to_numpy()[ok], info["_mi"].to_numpy()[ok] - D.columns.min()]
    return A


def build(D, meta, ctx, origins):
    Xs, Is = [], []
    for o in origins:
        P, Smat = origin_table(D, meta, o)
        X, info = expand(P, Smat, ctx, o, ctx["hist_attrs"])
        info["y"] = actual(D, info)
        Xs.append(X), Is.append(info)
    return pd.concat(Xs, ignore_index=True), pd.concat(Is, ignore_index=True)


def train(X, info, last_target: int, objective: str = "l1", alpha: float | None = None):
    import lightgbm as lgb
    m = (info["_mi"] <= last_target) & info["y"].notna() & (info["Level"] > 0)
    assert int(info.loc[m, "_mi"].max()) <= last_target
    y = np.clip(info.loc[m, "y"] / info.loc[m, "Level"], 0, 8)
    kw = dict(PARAMS, objective=objective, **({"alpha": alpha} if alpha is not None else {}))
    return lgb.LGBMRegressor(**kw).fit(X[m], y, sample_weight=info.loc[m, "Level"], categorical_feature=CATS), int(m.sum())


def metrics(f, a, mask=None):
    ok = ~np.isnan(a) & ~np.isnan(f) if mask is None else ~np.isnan(a) & ~np.isnan(f) & mask
    tot = a[ok].sum()
    return {"wape": round(float(np.abs(f[ok] - a[ok]).sum() / tot), 4), "bias": round(float((f[ok] - a[ok]).sum() / tot), 4), "rows": int(ok.sum())} if tot > 0 else None


def silent_series(D: pd.DataFrame, origin: int) -> np.ndarray:
    """True for a series that ordered often enough and then went quiet up to the origin."""
    X = D.to_numpy(dtype=float)[:, D.columns.to_numpy() <= origin]
    out = np.zeros(len(X), dtype=bool)
    for i, row in enumerate(X):
        r = row[~np.isnan(row)]
        pos = np.where(r > 0)[0]
        out[i] = len(pos) >= C.LOST_ACCOUNT["min_orders"] and len(r) - 1 - pos[-1] >= C.LOST_ACCOUNT["silent_months"]
    return out


def launch_overlap(out: pd.DataFrame, D: pd.DataFrame, ctx: dict, parts: list) -> dict:
    """A successor launches a few months before its predecessor ends. In those months the two share one stream of
    demand, so the forecast is split between them using the share successors took in past replacements."""
    rep_of = ctx["sku"]["Replaces_SKU"]
    pairs = {s: N.canon_sku(pd.Series([p])).iloc[0] for s, p in rep_of.items() if str(p).strip()}
    shares, ratios, X, cols = {}, [], D.to_numpy(dtype=float), {c: j for j, c in enumerate(D.columns)}
    row = {k: i for i, k in enumerate(D.index)}
    for s, p in pairs.items():
        la, eo = ctx["launch"].get(s), ctx["eol"].get(p)
        if pd.isna(la) or pd.isna(eo) or la > H1:
            continue
        for reg in {r for (k, r) in D.index if k == s}:
            if (p, reg) not in row:
                continue
            both, before = [], [X[row[(p, reg)], cols[m]] for m in range(int(la) - 6, int(la)) if m in cols]
            for m in range(int(la), int(min(eo, H1)) + 1):
                if m not in cols:
                    continue
                a, b = X[row[(s, reg)], cols[m]], X[row[(p, reg)], cols[m]]
                if not np.isnan(a) and not np.isnan(b) and a + b > 0:
                    shares.setdefault(m - int(la), []).append(a / (a + b))
                    both.append(a + b)
            if both and np.nanmean(before) > 0:
                ratios.append(float(np.mean(both) / np.nanmean(before)))
    ramp = {k: float(np.median(v)) for k, v in sorted(shares.items())}
    info = {"past_replacement_series": len(ratios), "successor_share_by_month_since_launch": {str(k): round(v, 3) for k, v in ramp.items()},
            "combined_demand_in_overlap_vs_before": round(float(np.median(ratios)), 3) if ratios else None, "applied": False, "units_before": 0.0, "units_after": 0.0}
    if not ramp or not ratios or np.median(ratios) >= 1.5:
        return info                                           # no evidence that the two share one stream: leave the forecast alone
    num = ["P50_raw", "P10", "P90"] + parts
    for s, p in pairs.items():
        la, eo = ctx["launch"].get(s), ctx["eol"].get(p)
        if pd.isna(la) or pd.isna(eo) or la <= H1:
            continue
        for k in range(0, int(eo) - int(la) + 1):
            share = ramp.get(k, ramp[max(ramp)] if k > max(ramp) else 0.5)
            new, old = (out["SKU_ID"] == s) & (out["_mi"] == la + k), (out["SKU_ID"] == p) & (out["_mi"] == la + k)
            old &= out["Region"].isin(out.loc[new, "Region"])
            info["units_before"] += float(out.loc[new | old, "P50_raw"].sum())
            out.loc[new, num] = out.loc[new, num] * share
            out.loc[old, num] = out.loc[old, num] * (1 - share)
            info["units_after"] += float(out.loc[new | old, "P50_raw"].sum())
    info["applied"] = True
    return info


def widen(lo, mid, hi, k):
    lo, hi = np.minimum(lo, mid), np.maximum(hi, mid)
    return np.clip(mid - k * (mid - lo), 0, None), mid + k * (hi - mid)


def coverage(lo, mid, hi, a, k) -> float:
    lo, hi = widen(lo, mid, hi, k)
    ok = ~np.isnan(a)
    return round(float(((a[ok] >= lo[ok]) & (a[ok] <= hi[ok])).mean()), 4)


def backtest(D, meta, ctx, X, info, eval_origins, with_ranges_at: int) -> dict:
    out, ranges = {}, {}
    for o in eval_origins:
        te = (info["_origin"] == o).to_numpy()
        a, lvl = info.loc[te, "y"].to_numpy(), info.loc[te, "Level"].to_numpy()
        h = (info.loc[te, "_mi"] - o).to_numpy()
        tr = (info["_origin"] < o).to_numpy()
        res = {"training_rows": 0, "methods": {}}
        preds = {"cycle_baseline": info.loc[te, "Baseline"].to_numpy()}
        P, _ = origin_table(D, meta, o)
        Dm = D.copy()
        Dm.loc[:, D.columns[D.columns > o]] = np.nan
        sn = seasonal_naive(Dm, o, np.arange(o + 1, o + HORIZON + 1)).to_numpy()
        preds["seasonal_naive"] = np.where(np.isnan(sn.ravel()), preds["cycle_baseline"], sn.ravel())
        fut = np.arange(o + 1, o + HORIZON + 1)
        preds["croston_sba"], preds["tsb"] = croston_sba(Dm, o, fut).to_numpy().ravel(), tsb(Dm, o, fut).to_numpy().ravel()
        for name, obj in (("model_median", "l1"), ("model_mean", "l2")):
            mdl, n = train(X[tr], info[tr], o, obj)
            res["training_rows"] = n
            preds[name] = np.clip(mdl.predict(X[te]), 0, None) * lvl
        for name, f in preds.items():
            res["methods"][name] = {"all": metrics(f, a), "by_horizon": {k: metrics(f, a, (h >= lo) & (h <= hi)) for k, (lo, hi) in {"1-6": (1, 6), "7-12": (7, 12), "13-19": (13, 19)}.items()}}
        fam = P["Product_Family"].to_numpy()[info.loc[te, "_s"].to_numpy()]
        res["model_median_by_family"] = {k: metrics(preds["model_median"], a, fam == k) for k in sorted(set(fam))}
        res["cycle_baseline_by_family"] = {k: metrics(preds["cycle_baseline"], a, fam == k) for k in sorted(set(fam))}
        regn = P.index.get_level_values("Region").to_numpy()[info.loc[te, "_s"].to_numpy()]
        res["model_median_by_region"] = {k: metrics(preds["model_median"], a, regn == k) for k in sorted(set(regn))}
        cls = P["Demand_Class"].to_numpy()[info.loc[te, "_s"].to_numpy()]
        res["model_median_by_demand_class"] = {k: metrics(preds["model_median"], a, cls == k) for k in sorted(set(cls))}
        irregular = np.isin(cls, ["intermittent", "lumpy"])
        res["irregular_series_only"] = {k: metrics(preds[k], a, irregular) for k in ("model_median", "cycle_baseline", "croston_sba", "tsb")}
        quiet = silent_series(D, o)[info.loc[te, "_s"].to_numpy()] & ~np.isnan(a)
        res["silent_accounts"] = {"series": int(silent_series(D, o).sum()), "rows": int(quiet.sum()), "actual_units": float(a[quiet].sum()),
                                  "model_abs_error": float(np.abs(preds["model_median"][quiet] - a[quiet]).sum()), "zero_forecast_abs_error": float(a[quiet].sum())}
        tot = pd.DataFrame({"mi": info.loc[te, "_mi"].to_numpy(), "a": a, "f": preds["model_median"], "b": preds["cycle_baseline"]}).dropna().groupby("mi").sum()
        res["monthly_totals_wape"] = {"model_median": round(float((tot["f"] - tot["a"]).abs().sum() / tot["a"].sum()), 4), "cycle_baseline": round(float((tot["b"] - tot["a"]).abs().sum() / tot["a"].sum()), 4)}
        if o in eval_origins[-2:]:
            lo = np.clip(train(X[tr], info[tr], o, "quantile", 0.1)[0].predict(X[te]), 0, None) * lvl
            hi = np.clip(train(X[tr], info[tr], o, "quantile", 0.9)[0].predict(X[te]), 0, None) * lvl
            ranges[o] = (lo, preds["model_median"], hi, a)
            res["p10_p90_coverage"] = coverage(lo, preds["model_median"], hi, a, 1.0)
        out[N.mi_to_ym(o)] = res
        print(f"  backtest {N.mi_to_ym(o)}: " + ", ".join(f"{k} {v['all']['wape']:.3f}" for k, v in res["methods"].items()), flush=True)
    cal, chk = eval_origins[-2], eval_origins[-1]
    k = next((float(k) for k in np.arange(1.0, 4.01, 0.05) if coverage(*ranges[cal], k) >= 0.80), 4.0)
    calibration = {"target": 0.80, "widening_factor": round(k, 2), "set_on": N.mi_to_ym(cal), "checked_on": N.mi_to_ym(chk),
                   "coverage_before": {N.mi_to_ym(o): coverage(*ranges[o], 1.0) for o in (cal, chk)},
                   "coverage_after": {N.mi_to_ym(o): coverage(*ranges[o], k) for o in (cal, chk)}}
    names = list(next(iter(out.values()))["methods"])
    out["average_wape"] = {k: round(float(np.mean([out[o]["methods"][k]["all"]["wape"] for o in out if o[:2] == "20"])), 4) for k in names}
    out["average_bias"] = {k: round(float(np.mean([out[o]["methods"][k]["all"]["bias"] for o in out if o[:2] == "20"])), 4) for k in names}
    out["range_calibration"] = calibration
    sa = [out[o]["silent_accounts"] for o in out if o[:2] == "20"]
    out["silent_account_rule"] = {"forecast_zero": bool(any(x["rows"] for x in sa) and all(x["zero_forecast_abs_error"] < x["model_abs_error"] for x in sa if x["rows"])),
                                  "rule": "Forecast zero for silent series only if that beats the model on those series in every backtest that has any"}
    return out


def final_forecast(D, meta, ctx, X, info, test, objective: str, k: float = 1.0, silent_zero: bool = False):
    """Train on everything, forecast the 19 months after the last month of history, attach ranges and receipts."""
    P, Smat = origin_table(D, meta, H1)
    want = ctx["test_attrs"].index
    new = [k for k in want if k not in P.index]
    pred_of = N.canon_sku(ctx["sku"]["Replaces_SKU"].where(ctx["sku"]["Replaces_SKU"].str.strip() != "", "ZZZ-999"))
    num = P.select_dtypes("number").columns
    P["Source"] = "own_history"
    for sku, reg in new:                                   # a series with no history borrows its predecessor's, else its family-region's
        p = pred_of.get(sku)
        if (p, reg) in P.index:
            row, src = P.loc[(p, reg)].copy(), "predecessor_same_region"
        elif isinstance(p, str) and p in P.index.get_level_values("SKU_ID"):
            row, src = P.xs(p, level="SKU_ID").iloc[0].copy(), "predecessor_other_region"
            row[num] = P.xs(p, level="SKU_ID")[num].median()
        else:
            fam = ctx["sku"]["Product_Family"].get(sku)
            peers = P[(P["Product_Family"] == fam) & (P.index.get_level_values("Region") == reg)]
            row, src = peers.iloc[0].copy(), "family_region_median"
            row[num] = peers[num].median()
            row["Period"], row["Phase"], row["Regular"] = 1, 0, True
        row["Product_Family"], row["History_Months"], row["Source"] = ctx["sku"]["Product_Family"].get(sku), 0, src
        P.loc[(sku, reg), :] = row
    P["Source"] = P["Source"].fillna("own_history")
    no_level = P["Level"].isna() | (P["Level"] <= 0)          # too little history to size an order: borrow the family-region's
    peers = P.groupby(["Product_Family", P.index.get_level_values("Region")])["Level"].transform("median")
    P.loc[no_level, "Level"] = peers[no_level].fillna(P["Level"].median())
    P.loc[no_level, "Source"] = "family_region_median"
    P["Period"], P["Phase"] = P["Period"].astype("int64"), P["Phase"].astype("int64")
    S = fit(D, meta, H1).attrs["S"]
    Smat = np.vstack([S.get((f, r), S["_all"]) for f, r in zip(P["Product_Family"], P.index.get_level_values("Region"))])
    attrs = pd.concat([ctx["test_attrs"], ctx["hist_attrs"][~ctx["hist_attrs"].index.isin(ctx["test_attrs"].index)]])
    Xf, inf = expand(P, Smat, ctx, H1, attrs)
    models = {"P50": train(X, info, H1, objective)[0], "P10": train(X, info, H1, "quantile", 0.1)[0], "P90": train(X, info, H1, "quantile", 0.9)[0]}
    lvl = inf["Level"].to_numpy()
    raw = {k: np.clip(m.predict(Xf), 0, None) * lvl for k, m in models.items()}
    contrib = models["P50"].predict(Xf, pred_contrib=True)
    rec = pd.DataFrame({g: 0.0 for g in list(GROUPS) + ["Other"]}, index=inf.index)
    for j, c in enumerate(Xf.columns):
        rec[group_of(c)] += contrib[:, j] * lvl
    rec["Model offset"] = contrib[:, -1] * lvl
    gap = float(np.abs(rec.sum(axis=1).to_numpy() - models["P50"].predict(Xf) * lvl).max())
    out = pd.concat([pd.DataFrame({"SKU_ID": P.index.get_level_values("SKU_ID").to_numpy()[inf["_s"]], "Region": P.index.get_level_values("Region").to_numpy()[inf["_s"]],
                                   "_mi": inf["_mi"], "Level": lvl, "Baseline": inf["Baseline"], "P50_raw": raw["P50"],
                                   "P10": widen(raw["P10"], raw["P50"], raw["P90"], k)[0], "P90": widen(raw["P10"], raw["P50"], raw["P90"], k)[1]}), rec], axis=1)
    out["Source"] = P["Source"].to_numpy()[inf["_s"]]
    out["Rule_Factor"] = 1.0                               # 1 = the model's own number; below 1 = scaled by a business rule
    overlap = launch_overlap(out, D, ctx, list(GROUPS) + ["Other", "Model offset", "Rule_Factor"])
    eol = out["SKU_ID"].map(ctx["eol"])
    after = eol.notna() & (out["_mi"] > eol)
    out.loc[after, ["P50_raw", "P10", "P90"]] = 0.0
    out.loc[after, "Source"] = "after_eol"
    out.loc[after, "Rule_Factor"] = 0.0
    quiet_keys = set(D.index[silent_series(D, H1)])
    quiet = np.array([k in quiet_keys for k in zip(out["SKU_ID"], out["Region"])]) & ~after.to_numpy()
    removed = float(out.loc[quiet, "P50_raw"].sum()) if silent_zero else 0.0
    if silent_zero:
        out.loc[quiet, ["P50_raw", "P10"]] = 0.0
        out.loc[quiet, "Source"] = "silent_account"
        out.loc[quiet, "Rule_Factor"] = 0.0
    out[["P50_raw", "P10", "P90"]] = out[["P50_raw", "P10", "P90"]].fillna(0.0)
    out["P50"] = np.floor(out["P50_raw"] + 0.5).astype("int64")
    t = pd.DataFrame({"SKU_ID": N.canon_sku(test["SKU_ID"]), "Region": N.canon_region(test["Region"]), "_mi": N.month_index(test["Date"])[0].astype("int64")})
    j = t.merge(out, how="left", on=["SKU_ID", "Region", "_mi"])
    sub = pd.DataFrame({"Date": test["Date"], "SKU_ID": test["SKU_ID"], "Region": test["Region"], "Units_Sold_Forecast": j["P50"].fillna(-1).astype("int64")})
    fc = j.assign(Date=test["Date"].to_numpy()).drop(columns="_mi")
    imp = pd.Series(np.abs(contrib[:, :-1] * lvl[:, None]).sum(axis=0), index=Xf.columns)
    checks = {"rows": int(len(sub)), "rows_equal_test": bool(len(sub) == len(test)), "all_rows_matched": bool(j["P50"].notna().all()),
              "non_negative_integers": bool((sub["Units_Sold_Forecast"] >= 0).all()), "keys_unique": bool(not sub.duplicated(["Date", "SKU_ID", "Region"]).any()),
              "rows_by_source": j["Source"].value_counts().to_dict(), "total_units_19_months": int(sub["Units_Sold_Forecast"].sum()),
              "total_p10_p90": [int(j["P10"].sum()), int(j["P90"].sum())], "zero_share": round(float((sub["Units_Sold_Forecast"] == 0).mean()), 4),
              "units_by_month": sub.groupby("Date")["Units_Sold_Forecast"].sum().to_dict(), "receipt_max_gap_units": gap,
              "share_of_movement_by_group": (imp.groupby(imp.index.map(group_of)).sum() / imp.sum()).round(4).sort_values(ascending=False).to_dict(),
              "top_features": (imp / imp.sum()).round(4).sort_values(ascending=False).head(15).to_dict(),
              "series_by_demand_class": P["Demand_Class"].value_counts().to_dict(), "objective": objective,
              "launch_overlap": overlap, "silent_accounts": {"series": int(len(quiet_keys)), "forecast_zero_applied": bool(silent_zero), "units_removed": round(removed, 1)}}
    fam = j["SKU_ID"].map(ctx["sku"]["Product_Family"])
    checks["hierarchy"] = {"total": int(sub["Units_Sold_Forecast"].sum()), "by_family": sub.groupby(fam.to_numpy())["Units_Sold_Forecast"].sum().astype(int).to_dict(),
                           "by_region": sub.groupby("Region")["Units_Sold_Forecast"].sum().astype(int).to_dict()}
    checks["hierarchy"]["adds_up"] = bool(sum(checks["hierarchy"]["by_family"].values()) == sum(checks["hierarchy"]["by_region"].values()) == checks["hierarchy"]["total"])
    feats = Xf.copy()
    feats.insert(0, "Key_Level", lvl)                       # key columns are prefixed: "Region" is also a model feature
    feats.insert(0, "Key_Date", [N.mi_to_ym(v) for v in inf["_mi"]])
    feats.insert(0, "Key_Region", P.index.get_level_values("Region").to_numpy()[inf["_s"]])
    feats.insert(0, "Key_SKU_ID", P.index.get_level_values("SKU_ID").to_numpy()[inf["_s"]])
    artifacts = {"booster": models["P50"].booster_, "features": feats, "macro_range": {c: [float(np.nanmin(a)), float(np.nanmax(a))] for c, a in ctx["macro"].items()}}
    return sub, fc, P.reset_index(), checks, artifacts


def run_model(ledger, D, meta, master, macro, events, event_months, test):
    ctx = make_context(ledger, master, macro, events, event_months, test)
    first, step = N.ym_to_mi(C.MODEL["first_origin"]), C.MODEL["origin_step"]
    evals = [N.ym_to_mi(o) for o in C.MODEL["eval_origins"]]
    origins = sorted(set(range(first, H1, step)) | set(evals))
    print(f"  building features for {len(origins)} origins", flush=True)
    X, info = build(D, meta, ctx, origins)
    bt = backtest(D, meta, ctx, X, info, evals, evals[-1])
    best = min(("model_median", "model_mean"), key=bt["average_wape"].get)
    objective = "l2" if best == "model_mean" else "l1"
    sub, fc, params, checks, artifacts = final_forecast(D, meta, ctx, X, info, test, objective, bt["range_calibration"]["widening_factor"], bt["silent_account_rule"]["forecast_zero"])
    report = {"origins_used": [N.mi_to_ym(o) for o in origins], "feature_rows": int(len(X)), "features": list(X.columns), "backtest": bt,
              "best_method_by_average_wape": best, "model_beats_cycle_baseline": bool(min(bt["average_wape"]["model_median"], bt["average_wape"]["model_mean"]) < bt["average_wape"]["cycle_baseline"]),
              "forecast": checks}
    report["macro_range"] = artifacts.pop("macro_range")
    return sub, fc, params, report, artifacts
