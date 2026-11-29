"""Stage 6, first slice: a cycle-aware seasonal baseline, two simple benchmarks, a quick backtest and the submission file."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from . import normalize as N
from .ledger import detect_cycle

H0, H1 = N.ym_to_mi(C.HIST_START), N.ym_to_mi(C.HIST_END)


def to_wide(ledger: pd.DataFrame):
    use = ledger[ledger["Train_Use"]]
    D = use.pivot(index=["SKU_ID", "Region"], columns="_mi", values="Demand").reindex(columns=range(H0, H1 + 1))
    meta = ledger.sort_values("_mi").groupby(["SKU_ID", "Region"]).agg(Product_Family=("Product_Family", "last"), Customer_Name=("Customer_Name", "last"))
    return D.reindex(meta.index), meta


def seasonal_index(D: pd.DataFrame, meta: pd.DataFrame, origin: int) -> dict:
    """Twelve factors per family-region from the last three full calendar years before the origin."""
    last_dec = origin - ((origin + 1) % 12)
    cols = [c for c in range(last_dec - 35, last_dec + 1) if c in D.columns]

    def index(block):
        tot = block[cols].sum(axis=0, min_count=1).to_numpy(dtype=float).reshape(-1, 12)
        tot = tot[(~np.isnan(tot)).all(axis=1) & (tot.sum(axis=1) > 0)]
        if len(tot) == 0:
            return None
        s = (tot / tot.mean(axis=1, keepdims=True)).mean(axis=0)
        return s / s.mean()
    if len(cols) < 36:
        return {"_all": np.ones(12)}
    out = {"_all": index(D) if index(D) is not None else np.ones(12)}
    for key, idx in meta.groupby(["Product_Family", meta.index.get_level_values("Region")]).groups.items():
        s = index(D.loc[idx])
        out[key] = s if s is not None else out["_all"]
    return out


def fit(D: pd.DataFrame, meta: pd.DataFrame, origin: int) -> pd.DataFrame:
    """Per series: ordering cycle from the last 24 months, deseasonalised order size from the last 12."""
    S = seasonal_index(D, meta, origin)
    cols = np.array([c for c in D.columns if c <= origin])
    X = D[cols].to_numpy(dtype=float)
    rows = []
    for i, (sku, reg) in enumerate(D.index):
        s = S.get((meta.iat[i, 0], reg), S["_all"])
        w = cols > origin - 24
        p, ph, regular, rate = detect_cycle(cols[w], X[i, w])
        level = np.nan
        for span in (12, 24, 96):
            m = (cols > origin - span) & (X[i] > 0)
            if regular:
                m &= (cols % p) == ph
            if m.sum() >= min(3, span // 4):
                level = float(np.mean(X[i, m] / s[cols[m] % 12]))
                break
        rows.append((sku, reg, p, ph, regular, rate, level, int((~np.isnan(X[i])).sum())))
    P = pd.DataFrame(rows, columns=["SKU_ID", "Region", "Period", "Phase", "Regular", "Order_Rate", "Level", "History_Months"]).set_index(["SKU_ID", "Region"])
    P["Product_Family"] = meta["Product_Family"]
    P.attrs["S"] = S
    return P


def predict(P: pd.DataFrame, future: np.ndarray, mean_type: bool) -> pd.DataFrame:
    S = P.attrs["S"]
    out = np.zeros((len(P), len(future)))
    for i, ((sku, reg), r) in enumerate(P.iterrows()):
        s = S.get((r["Product_Family"], reg), S["_all"])[future % 12]
        on = ((future % r["Period"]) == r["Phase"]) if r["Regular"] else np.ones(len(future), bool)
        scale = r["Order_Rate"] if (mean_type or not r["Regular"]) else 1.0
        out[i] = r["Level"] * s * on * scale
    return pd.DataFrame(out, index=P.index, columns=future)


def seasonal_naive(D, origin, future):
    cols = {c: j for j, c in enumerate(D.columns)}
    X = D.to_numpy(dtype=float)
    out = np.full((len(D), len(future)), np.nan)
    for j, t in enumerate(future):
        src = t - 12 * int(np.ceil((t - origin) / 12))
        if src in cols:
            out[:, j] = X[:, cols[src]]
    return pd.DataFrame(out, index=D.index, columns=future)


def flat_mean(D, origin, future):
    m = D[[c for c in D.columns if origin - 12 < c <= origin]].mean(axis=1)
    return pd.DataFrame(np.repeat(m.to_numpy()[:, None], len(future), axis=1), index=D.index, columns=future)


def score(F: pd.DataFrame, A: pd.DataFrame, meta: pd.DataFrame, origin: int) -> dict:
    f, a = F.to_numpy(dtype=float), A.reindex(index=F.index, columns=F.columns).to_numpy(dtype=float)
    ok = ~np.isnan(a) & ~np.isnan(f)

    def m(mask):
        mask = mask & ok
        tot = a[mask].sum()
        return {"wape": round(float(np.abs(f[mask] - a[mask]).sum() / tot), 4), "bias": round(float((f[mask] - a[mask]).sum() / tot), 4), "rows": int(mask.sum())} if tot > 0 else None
    h = np.broadcast_to(F.columns.to_numpy() - origin, f.shape)
    fam = meta["Product_Family"].reindex(F.index).to_numpy()
    return {"all": m(np.ones_like(ok)), "by_horizon": {k: m((h >= lo) & (h <= hi)) for k, (lo, hi) in {"1-6": (1, 6), "7-12": (7, 12), "13-19": (13, 19)}.items()},
            "by_family": {k: m(np.broadcast_to((fam == k)[:, None], f.shape)) for k in sorted(set(fam))}}


def quick_backtest(D, meta) -> dict:
    origin = N.ym_to_mi(C.BACKTEST_ORIGIN)
    future = np.arange(origin + 1, origin + 20)
    Dh = D.copy()
    Dh.loc[:, [c for c in D.columns if c > origin]] = np.nan
    keep = Dh.notna().sum(axis=1) > 0
    Dh, A, mt = Dh[keep], D[keep][[c for c in future if c in D.columns]], meta[keep]
    P = fit(Dh, mt, origin)
    cyc = predict(P, future, False)
    methods = {"cycle_seasonal": cyc, "cycle_seasonal_mean_type": predict(P, future, True),
               "seasonal_naive": seasonal_naive(Dh, origin, future).fillna(cyc), "flat_12_month_mean": flat_mean(Dh, origin, future)}
    return {"origin": C.BACKTEST_ORIGIN, "horizon_months": 19, "truth": "ledger Demand, rows fit for training only",
            "series": int(keep.sum()), "methods": {k: score(v.fillna(0), A, mt, origin) for k, v in methods.items()}}


def make_submission(ledger: pd.DataFrame, test: pd.DataFrame, master: pd.DataFrame, method: str):
    D, meta = to_wide(ledger)
    P = fit(D, meta, H1)
    future = np.arange(H1 + 1, N.ym_to_mi(C.FC_END) + 1)
    F = predict(P, future, method.endswith("mean_type"))
    if method == "seasonal_naive":
        F = seasonal_naive(D, H1, future).fillna(F)
    elif method == "flat_12_month_mean":
        F = flat_mean(D, H1, future).fillna(F)

    t = pd.DataFrame({"SKU_ID": N.canon_sku(test["SKU_ID"]), "Region": N.canon_region(test["Region"]), "_mi": N.month_index(test["Date"])[0].astype("int64")})
    long = F.stack().rename("f").reset_index()
    long.columns = ["SKU_ID", "Region", "_mi", "f"]
    t = t.merge(long, how="left", on=["SKU_ID", "Region", "_mi"])
    t["source"] = np.where(t["f"].notna(), "own_history", "")

    ms = master.assign(SKU_ID=N.canon_sku(master["SKU_ID"])).drop_duplicates("SKU_ID").set_index("SKU_ID")
    pred = N.canon_sku(ms["Replaces_SKU"].where(ms["Replaces_SKU"].str.strip() != "", "XXX-000")).where(ms["Replaces_SKU"].str.strip() != "")
    fam_of = ms["Product_Family"]
    seas = P.attrs["S"]
    lvl_fam_reg = P.groupby(["Product_Family", P.index.get_level_values("Region")])["Level"].median()
    for i in t.index[t["f"].isna()]:
        sku, reg, mi = t.at[i, "SKU_ID"], t.at[i, "Region"], t.at[i, "_mi"]
        p = pred.get(sku)
        fam = fam_of.get(sku)
        s = seas.get((fam, reg), seas["_all"])[mi % 12]
        if isinstance(p, str) and (p, reg) in P.index and not np.isnan(P.at[(p, reg), "Level"]):
            r = P.loc[(p, reg)]
            on = (mi % r["Period"] == r["Phase"]) if r["Regular"] else True
            t.at[i, "f"], t.at[i, "source"] = r["Level"] * s * on * (1.0 if r["Regular"] else r["Order_Rate"]), "predecessor_same_region"
        elif isinstance(p, str) and p in P.index.get_level_values("SKU_ID") and P.xs(p, level="SKU_ID")["Level"].notna().any():
            t.at[i, "f"], t.at[i, "source"] = P.xs(p, level="SKU_ID")["Level"].mean() * s, "predecessor_other_regions"
        else:
            t.at[i, "f"], t.at[i, "source"] = lvl_fam_reg.get((fam, reg), P["Level"].median()) * s, "family_region_median"

    eol = t["SKU_ID"].map(ms["EOL_Date"].map(lambda v: N.parse_month(v)[0]))
    after = eol.notna() & (t["_mi"] > eol)
    t.loc[after, ["f", "source"]] = [0.0, "after_eol"]
    t["f"] = t["f"].fillna(0).clip(lower=0)
    sub = pd.DataFrame({"Date": test["Date"], "SKU_ID": test["SKU_ID"], "Region": test["Region"], "Units_Sold_Forecast": np.floor(t["f"] + 0.5).astype("int64")})
    checks = {"rows": int(len(sub)), "rows_equal_test": bool(len(sub) == len(test)), "no_blanks": bool(sub.notna().all().all()),
              "non_negative_integers": bool((sub["Units_Sold_Forecast"] >= 0).all()), "keys_unique": bool(not sub.duplicated(["Date", "SKU_ID", "Region"]).any()),
              "rows_by_source": t["source"].value_counts().to_dict(), "rows_after_eol_set_to_zero": int(after.sum()),
              "total_units_19_months": int(sub["Units_Sold_Forecast"].sum()), "zero_share": round(float((sub["Units_Sold_Forecast"] == 0).mean()), 4),
              "units_by_month": sub.groupby("Date")["Units_Sold_Forecast"].sum().to_dict(),
              "last_12_months_of_demand": float(D[[c for c in D.columns if c > H1 - 12]].sum().sum()),
              "series_by_cycle": P.assign(c=np.where(P["Regular"], P["Period"].astype(str) + "-month", "irregular")).groupby("c").size().to_dict(), "method": method}
    params = P.reset_index()
    params.attrs = {}
    return sub, params, checks


def croston_sba(D, origin, future, alpha: float = 0.1):
    """Croston's method with the Syntetos-Boylan correction: smoothed order size over smoothed gap between orders."""
    X = D[[c for c in D.columns if c <= origin]].to_numpy(dtype=float)
    out = np.full(len(X), np.nan)
    for i, row in enumerate(X):
        z = p = None
        gap = 1
        for v in row[~np.isnan(row)]:
            if v > 0:
                z, p = (v, gap) if z is None else (z + alpha * (v - z), p + alpha * (gap - p))
                gap = 1
            else:
                gap += 1
        if z is not None:
            out[i] = (1 - alpha / 2) * z / p
    return pd.DataFrame(np.repeat(out[:, None], len(future), axis=1), index=D.index, columns=future)


def tsb(D, origin, future, alpha: float = 0.1, beta: float = 0.1):
    """Teunter-Syntetos-Babai: smoothed chance of an order each month times smoothed order size."""
    X = D[[c for c in D.columns if c <= origin]].to_numpy(dtype=float)
    out = np.full(len(X), np.nan)
    for i, row in enumerate(X):
        z = b = None
        for v in row[~np.isnan(row)]:
            hit = float(v > 0)
            b = hit if b is None else b + beta * (hit - b)
            if v > 0:
                z = v if z is None else z + alpha * (v - z)
        if z is not None:
            out[i] = b * z
    return pd.DataFrame(np.repeat(out[:, None], len(future), axis=1), index=D.index, columns=future)
