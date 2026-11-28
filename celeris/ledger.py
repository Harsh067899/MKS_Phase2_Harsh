"""Stage 3: the demand ledger. Shipments stay as recorded; Demand is the best supported estimate of what
customers asked for, with the source of every difference."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from . import normalize as N

KEY = ["SKU_ID", "Region", "_mi"]


def detect_cycle(mi: np.ndarray, d: np.ndarray):
    """(period, phase, regular, order_rate) from months and demand; NaN months are ignored."""
    ok = ~np.isnan(d)
    if ok.sum() < 6:
        return 1, 0, False, float((d[ok] > 0).mean()) if ok.any() else 1.0
    pos = d[ok] > 0
    for p in (1, 2, 3):
        for ph in range(p):
            on = (mi[ok] % p) == ph
            if (on == pos).mean() >= C.CYCLE_MIN_ACCURACY:
                return p, ph, True, float(pos[on].mean()) if on.any() else 1.0
    return 1, 0, False, float(pos.mean())


def wape(est, truth) -> float:
    return float(np.abs(est - truth).sum() / truth.sum())


def build_ledger(clean: pd.DataFrame, stock: pd.DataFrame):
    L = clean.copy()
    L["_mi"] = L["Date"].map(N.ym_to_mi)
    so = pd.DataFrame({"SKU_ID": N.canon_sku(stock["SKU_ID"]), "Region": N.canon_region(stock["Region"]), "_mi": N.month_index(stock["Date"])[0].astype("int64"),
                       "Requested_Units": N.to_number(stock["Requested_Units"]), "Carried_In_Units": N.to_number(stock["Carried_In_Units"]),
                       "Backordered_Units": N.to_number(stock["Backordered_Units"]), "Lost_Units": N.to_number(stock["Lost_Units"]),
                       "Stockout_Reason": stock["Reason"]}).drop_duplicates(KEY)
    L = L.merge(so, how="left", on=KEY)
    nxt = so.loc[so["Backordered_Units"] > 0, KEY + ["Backordered_Units"]].assign(_mi=lambda d: d["_mi"] + 1).rename(columns={"Backordered_Units": "Backorder_In"})
    L = L.merge(nxt, how="left", on=KEY).sort_values(KEY).reset_index(drop=True)
    L["Shipments"] = L["Units_Sold"]
    L["Recorded_Demand"] = L["Requested_Units"]
    L["Demand"], L["Demand_Source"], L["Demand_Grade"] = L["Shipments"], "shipments", L["Grade"]
    rep = {}

    listed = L["Requested_Units"].notna()
    L.loc[listed, "Demand"] = L.loc[listed, "Requested_Units"]
    L.loc[listed, ["Demand_Source", "Demand_Grade"]] = ["stockouts_file", "Confirmed"]

    carry = L["Backorder_In"].notna() & ~listed & L["Shipments"].notna()
    ok = carry & (L["Shipments"] >= L["Backorder_In"])
    L.loc[ok, "Demand"] = L.loc[ok, "Shipments"] - L.loc[ok, "Backorder_In"]
    L.loc[ok, ["Demand_Source", "Demand_Grade"]] = ["backorder_removed", "Confirmed"]
    L.loc[carry & ~ok, ["Demand_Source", "Demand_Grade"]] = ["backorder_unclear", "Unknown"]
    rep["listed_stockout_months"] = int(listed.sum())
    rep["backorder_removed_from_next_month"] = int(ok.sum())
    rep["backorder_larger_than_next_month_shipments"] = int((carry & ~ok).sum())

    # the shortage months the file does not list
    a, b = N.ym_to_mi(C.SHORTAGE["start"]), N.ym_to_mi(C.SHORTAGE["end"])
    fam = L["Product_Family"] == C.SHORTAGE["family"]
    win = fam & L["_mi"].between(a, b)
    ref_rows = fam & (L["_mi"].between(a - 12, a - 1) | L["_mi"].between(b + 1, b + 12)) & (L["Demand"] > 0)
    ref = L[ref_rows].groupby(["SKU_ID", "Region"])["Demand"].median().rename("_ref")
    L = L.merge(ref.reset_index(), how="left", on=["SKU_ID", "Region"])
    lw = win & listed & (L["Requested_Units"] > 0) & (L["_ref"] > 0)
    uw = win & ~listed & (L["Shipments"] > 0) & (L["_ref"] > 0)
    fill = (L.loc[lw, "Shipments"] / (L.loc[lw, "Requested_Units"] + L.loc[lw, "Carried_In_Units"])).groupby(L.loc[lw, "_mi"]).median()
    level = {"listed_requested_vs_normal": float((L.loc[lw, "Requested_Units"] / L.loc[lw, "_ref"]).median()),
             "listed_shipped_vs_normal": float((L.loc[lw, "Shipments"] / L.loc[lw, "_ref"]).median()),
             "unlisted_shipped_vs_normal": float((L.loc[uw, "Shipments"] / L.loc[uw, "_ref"]).median()) if uw.any() else None,
             "listed_rows": int(lw.sum()), "unlisted_rows": int(uw.sum()), "median_fill_rate": float(fill.median()) if len(fill) else None}
    constrained = bool(uw.any() and level["unlisted_shipped_vs_normal"] < (level["listed_requested_vs_normal"] + level["listed_shipped_vs_normal"]) / 2)
    rep["shortage_window"] = {**level, "unlisted_months_treated_as_constrained": constrained,
                              "rule": "Unlisted months count as constrained when their shipments sit nearer the listed shipped level than the listed requested level"}
    if lw.any():
        est = L.loc[lw, "Shipments"] / L.loc[lw, "_mi"].map(fill)
        rep["hide_and_recover"] = {"rows": int(lw.sum()), "wape_using_shipments_as_demand": round(wape(L.loc[lw, "Shipments"], L.loc[lw, "Requested_Units"]), 4),
                                   "wape_using_shipments_over_fill_rate": round(wape(est, L.loc[lw, "Requested_Units"]), 4),
                                   "bias_using_shipments_over_fill_rate": round(float((est.sum() - L.loc[lw, "Requested_Units"].sum()) / L.loc[lw, "Requested_Units"].sum()), 4)}
    if constrained:
        fix = win & ~listed & (L["Demand"] > 0)
        L.loc[fix, "Demand"] = (L.loc[fix, "Demand"] / L.loc[fix, "_mi"].map(fill).fillna(fill.median())).round()
        L.loc[fix, ["Demand_Source", "Demand_Grade"]] = ["unlisted_shortage_estimate", "Inferred"]
        rep["unlisted_shortage_months_estimated"] = int(fix.sum())

    # rows with no usable units: an estimate for the dashboard, never used for training
    L["Train_Use"] = L["Demand"].notna()
    miss = L["Demand"].isna()
    est_n = 0
    for _, g in L[L.groupby(["SKU_ID", "Region"])["Demand"].transform(lambda s: s.isna().any())].groupby(["SKU_ID", "Region"]):
        mi, d = g["_mi"].to_numpy(), g["Demand"].to_numpy(dtype=float)
        p, ph, regular, rate = detect_cycle(mi, d)
        for i in np.where(np.isnan(d))[0]:
            if regular and mi[i] % p != ph:
                val = 0.0
            else:
                near = d[(np.abs(mi - mi[i]) <= 6 * p) & (d > 0)]
                val = float(np.round(np.median(near) * (1.0 if regular else rate))) if len(near) else np.nan
            L.at[g.index[i], "Demand"] = val
            est_n += int(not np.isnan(val))
    L.loc[miss & L["Demand"].notna(), ["Demand_Source", "Demand_Grade"]] = ["estimated_missing_row", "Inferred"]
    L.loc[miss & L["Demand"].isna(), ["Demand_Source", "Demand_Grade"]] = ["unknown", "Unknown"]
    rep["missing_rows_estimated"], rep["missing_rows_left_unknown"] = est_n, int(L["Demand"].isna().sum())

    rep["rows_by_demand_source"] = L["Demand_Source"].value_counts().to_dict()
    rep["units_by_year"] = {y: {"shipments": float(g["Shipments"].sum()), "demand": float(g["Demand"].sum())} for y, g in L.groupby(L["Date"].str[:4])}
    rep["lost_units_listed"], rep["backordered_units_listed"] = float(L["Lost_Units"].sum()), float(L["Backordered_Units"].sum())
    rep["demand_minus_shipments_by_source"] = (L["Demand"] - L["Shipments"]).groupby(L["Demand_Source"]).sum().round(0).to_dict()
    return L.drop(columns=["_ref"]), rep
