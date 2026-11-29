"""Stage 2: clean train.csv into one row per Date-SKU-Region, with every change logged.

Evidence grades
  Proven     a business rule in the statement settles it
  Confirmed  a second field or file agrees (Load_Timestamp, Record_ID order, stockouts file, master)
  Inferred   statistical judgement
  Unknown    not resolved; value left missing
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from . import normalize as N

RANK = {g: i for i, g in enumerate(C.GRADES)}


class Log:
    """Row-level issue log plus per-row fix codes and worst grade."""

    def __init__(self):
        self.parts, self.counts = [], []

    def add(self, df, mask, field, issue, grade, evidence, raw=None, clean=None):
        mask = pd.Series(mask, index=df.index).fillna(False).astype(bool)
        n = int(mask.sum())
        self.counts.append({"file": "train.csv", "field": field, "issue": issue, "grade": grade, "rows": n, "evidence": evidence})
        if n == 0:
            return
        df.loc[mask, "_fixes"] = df.loc[mask, "_fixes"] + issue + ";"
        df.loc[mask, "_g"] = np.maximum(df.loc[mask, "_g"], RANK[grade])
        part = pd.DataFrame({"Record_ID": df.loc[mask, "_rid"], "csv_line": df.loc[mask, "_row"], "field": field, "issue": issue,
                             "grade": grade, "raw": "" if raw is None else pd.Series(raw, index=df.index)[mask].astype(str),
                             "clean": "" if clean is None else pd.Series(clean, index=df.index)[mask].astype(str), "evidence": evidence})
        self.parts.append(part)

    def count(self, file, field, issue, n, grade, evidence):
        self.counts.append({"file": file, "field": field, "issue": issue, "grade": grade, "rows": int(n), "evidence": evidence})

    def issues(self) -> pd.DataFrame:
        return pd.concat(self.parts, ignore_index=True) if self.parts else pd.DataFrame()


def _near(a, b, tol=0.005):
    return (a / b - 1).abs() <= tol


def list_prices(df: pd.DataFrame) -> pd.Series:
    """Rule 4: one price per SKU per year in every region, plus the 2022 surcharge. Take the most common value."""
    ok = df["_p"] > 0
    g = df[ok].groupby(["_sku", "_y", "_sur", df.loc[ok, "_p"].round(2)]).size().rename("n").reset_index()
    g = g.rename(columns={g.columns[3]: "_P"})
    best = g.loc[g.groupby(["_sku", "_y", "_sur"])["n"].idxmax(), ["_sku", "_y", "_sur", "_P"]]
    P = df[["_sku", "_y", "_sur"]].merge(best, how="left", on=["_sku", "_y", "_sur"])["_P"].to_numpy()
    P = pd.Series(P, index=df.index)
    other = best.assign(_sur=~best["_sur"], _P=np.where(best["_sur"], best["_P"] / C.SURCHARGE["factor"], best["_P"] * C.SURCHARGE["factor"]).round(2))
    fb = df[["_sku", "_y", "_sur"]].merge(other, how="left", on=["_sku", "_y", "_sur"])["_P"].to_numpy()
    return P.fillna(pd.Series(fb, index=df.index))


def recover_region(df: pd.DataFrame) -> pd.Series:
    """Record_IDs run in SKU, region, month order. A row with a blank region belongs to the neighbouring
    series whose month sequence it continues."""
    known = df[df["_reg"].notna() & df["_sku"].notna()].sort_values("_id")
    ids, skus, regs, mis = (known[c].to_numpy() for c in ("_id", "_sku", "_reg", "_mi"))
    out = {}
    for idx, x, s, m in df.loc[df["_reg"].isna() & df["_sku"].notna(), ["_id", "_sku", "_mi"]].itertuples():
        j = int(np.searchsorted(ids, x))
        cands = set()
        if j - 1 >= 0 and skus[j - 1] == s and mis[j - 1] + (x - ids[j - 1]) == m:
            cands.add(regs[j - 1])
        if j < len(ids) and skus[j] == s and mis[j] - (ids[j] - x) == m:
            cands.add(regs[j])
        if len(cands) == 1:
            out[idx] = cands.pop()
    return pd.Series(out, dtype=object)


def resolve_units(df: pd.DataFrame, log: Log) -> None:
    """Three-way check of units, price and revenue against the list price. Sets _U, _rev_clean."""
    u, p, r, P = df["_u"], df["_p"], df["_r"], df["_P"]
    neg = (u < 0) | (r < 0)
    log.add(df, neg, "Units_Sold", "sign_error", "Inferred", "Negative units and revenue; where the stockouts file lists the month it shows the same quantity positive", df["Units_Sold"], u.abs())
    u, r = u.abs(), r.abs()

    q = p / P
    shift = pd.Series(False, index=df.index)
    for k in C.SCALE_FACTORS:
        shift |= _near(q, k)
    log.add(df, shift, "Unit_Price_USD", "price_decimal_shift", "Proven", "Rule 4: price differs from the SKU-year list price by a power of ten", p, P)
    off = (p > 0) & P.notna() & ~_near(q, 1.0, 0.002) & ~shift
    log.add(df, off, "Unit_Price_USD", "price_other_currency", "Proven", "Rule 4: prices are in USD and the same in every region; this price is a fixed fraction of the list price, as when it is entered in another currency", p, P)

    # typical order size per series, from rows that reconcile untouched
    tidy = (u > 0) & ((u % 1) == 0) & _near(q, 1.0, 0.002) & ((r - u * P).abs() <= 0.02)
    med = df.loc[tidy].groupby(["_sku", "_reg"])["_u"].median().rename("_m")
    m = df[["_sku", "_reg"]].merge(med.reset_index(), how="left", on=["_sku", "_reg"])["_m"].to_numpy()
    m = pd.Series(m, index=df.index).fillna(df["_sku"].map(df.loc[tidy].groupby("_sku")["_u"].median())).fillna(float(u[tidy].median()))

    def whole(x):
        return x.where((x >= 0.5) & ((x - x.round()).abs() <= 0.011)).round()
    cands = pd.DataFrame({"revP": whole(r / P), "revp": whole(r / p.where(p > 0)), "raw": u.where((u > 0) & ((u % 1) == 0))})
    dist = np.log(cands.div(m, axis=0)).abs()
    has = cands.notna().any(axis=1)
    pick = dist.fillna(np.inf).to_numpy().argmin(axis=1)
    U = pd.Series(cands.to_numpy()[np.arange(len(df)), pick], index=df.index).where(has)
    by_rev = has & (cands[["revP", "revp"]].eq(U, axis=0).any(axis=1))

    whole_u = (u > 0) & ((u % 1) == 0)
    consistent = whole_u & (p > 0) & ((r - u * p).abs() <= 0.02)
    currency = consistent & off                      # revenue followed the off-list price; units untouched
    rev_x10 = whole_u & _near(q, 1.0, 0.002) & ((r - 10 * u * P).abs() <= 0.2)
    keep_raw = currency | rev_x10
    U = U.mask(keep_raw, u)
    by_rev = by_rev & ~keep_raw
    too_big = whole_u & _near(q, 1.0, 0.002) & cands["revP"].notna() & (u.eq(10 * cands["revP"]) | u.eq(100 * cands["revP"]))
    U = U.mask(too_big, cands["revP"])               # units are only ever inflated, never the revenue deflated
    log.add(df, rev_x10, "Revenue_USD", "revenue_scale_error", "Inferred", "Revenue is exactly ten times units x list price; units match the series, revenue does not", df["Revenue_USD"], (u * P).round(2))
    pack = consistent & _near(q, 10.0) & (U == 10 * u)

    zero_price = (p == 0) & ((r == 0) | r.isna())
    zero = (u == 0) & zero_price
    dash = df["Units_Sold"].str.strip().eq("-") & zero_price
    blank0 = df["_u"].isna() & ~dash & zero_price
    log.add(df, dash, "Units_Sold", "dash_as_zero", "Inferred", "Price and revenue are 0, as on every no-order row", df["Units_Sold"], 0)
    log.add(df, blank0, "Units_Sold", "blank_units_no_order", "Inferred", "Price and revenue are 0, as on every no-order row", df["Units_Sold"], 0)
    U = U.mask(zero | dash | blank0, 0.0)

    lost_price = (u > 0) & zero_price
    U = U.mask(lost_price, u.round())
    log.add(df, lost_price, "Unit_Price_USD", "price_and_revenue_missing", "Inferred", "Units present but price and revenue are 0; units kept, list price applied", p, P)

    live = ~(zero | dash | blank0 | lost_price)
    ratio = u / U
    scale = pd.Series(False, index=df.index)
    for k in C.SCALE_FACTORS:
        scale |= _near(ratio, k)
    blank_rec = live & u.isna() & by_rev
    noise = live & by_rev & u.notna() & (u != U) & ((u - U).abs() < 1) & ~scale
    scale = live & by_rev & u.notna() & (u != U) & scale
    pack = pack & scale
    scale = scale & ~pack
    conflict = live & by_rev & u.notna() & (u != U) & ~noise & ~scale & ~pack
    log.add(df, blank_rec, "Units_Sold", "units_blank_recovered", "Proven", "Units = revenue / list price, a whole number", df["Units_Sold"], U)
    log.add(df, scale, "Units_Sold", "units_scale_error", "Proven", "Units off by a power of ten against revenue / list price and the series' usual order size", df["Units_Sold"], U)
    log.add(df, pack, "Units_Sold", "units_pack_of_ten", "Inferred", "Units entered per pack of ten at ten times the list price and rounded; true value is within 5 of ten times the entry", df["Units_Sold"], U)
    log.add(df, noise, "Units_Sold", "units_decimal_noise", "Proven", "Units not whole; revenue / list price is whole", df["Units_Sold"], U)
    log.add(df, conflict, "Units_Sold", "units_revenue_conflict", "Inferred", "Units and revenue disagree; value nearer the series' usual order size kept", df["Units_Sold"], U)

    no_rev = live & ~has & u.notna()
    U = U.mask(no_rev, u.round())
    log.add(df, no_rev & ((u % 1) != 0), "Units_Sold", "units_rounded", "Inferred", "Units not whole and revenue cannot settle it", df["Units_Sold"], u.round())
    missing = live & U.isna()
    log.add(df, missing, "Units_Sold", "units_missing", "Unknown", "Units and revenue both blank on a priced row", df["Units_Sold"], "")

    rev_clean = (U * P).round(2).where(U > 0, 0.0).where(U.notna())
    rev_bad = U.notna() & (U > 0) & P.notna() & ((r.fillna(-1) - rev_clean).abs() > 0.02) & ~neg
    log.add(df, rev_bad, "Revenue_USD", "revenue_recomputed", "Proven", "Revenue = units x list price", df["Revenue_USD"], rev_clean)
    df["_U"], df["_rev_clean"], df["_m"] = U, rev_clean, m


def lost_rows(df: pd.DataFrame, master: pd.DataFrame, log: Log) -> pd.DataFrame:
    """A missing Record_ID inside a series is a transaction that was not migrated: the row exists, its value is unknown."""
    d = df.sort_values("_id")
    pid, psku, preg, pmi = d["_id"].shift(), d["_sku"].shift(), d["_reg"].shift(), d["_mi"].shift()
    gap = (d["_id"] - pid).fillna(1).astype("int64")
    same = (d["_sku"] == psku) & (d["_reg"] == preg)
    new, unresolved = [], 0
    for i, g in gap[(gap > 1) & same & ((d["_mi"] - pmi) == gap)].items():
        for k in range(1, g):
            new.append((d.at[i, "_sku"], d.at[i, "_reg"], int(pmi[i]) + k, int(pid[i]) + k))
    end = N.ym_to_mi(C.HIST_END)
    ms = master.assign(_sku=N.canon_sku(master["SKU_ID"])).drop_duplicates("_sku").set_index("_sku")
    launch = ms["Launch_Date"].map(lambda v: N.parse_month(v)[0])
    eol = ms["EOL_Date"].map(lambda v: N.parse_month(v)[0])
    first = df.groupby(["_sku", "_reg"])["_mi"].min()
    for i, g in gap[(gap > 1) & ~same & psku.notna()].items():
        c = g - 1
        a, b = (psku[i], preg[i]), (d.at[i, "_sku"], d.at[i, "_reg"])
        a_end = min(end, eol.get(a[0]) if pd.notna(eol.get(a[0])) else end)
        b_start = max(N.ym_to_mi(C.HIST_START), launch.get(b[0], 0) or 0, N.ym_to_mi(C.REGION_OPENED.get(b[1], C.HIST_START)))
        room_a, room_b = int(a_end - pmi[i]), int(first[b] - b_start)
        if room_a + room_b != c or room_a < 0 or room_b < 0:
            unresolved += c
            continue
        for k in range(1, room_a + 1):
            new.append((a[0], a[1], int(pmi[i]) + k, int(pid[i]) + k))
        for k in range(1, room_b + 1):
            new.append((b[0], b[1], int(first[b]) - k, int(d.at[i, "_id"]) - k))
    log.count("train.csv", "row", "lost_row_identified", len(new), "Confirmed", "Gap in the Record_ID sequence matches a gap in the series' months")
    log.count("train.csv", "row", "lost_row_position_unclear", unresolved, "Unknown", "Gap in Record_ID between two series; cannot tell which one lost the row")
    return pd.DataFrame(new, columns=["_sku", "_reg", "_mi", "_id"])


def clean_sales(train: pd.DataFrame, master: pd.DataFrame, test: pd.DataFrame, stock: pd.DataFrame):
    log = Log()
    df = train.copy()
    df["_row"] = np.arange(len(df)) + 2
    raw_cols = list(train.columns)

    dup = df.duplicated(subset=raw_cols, keep="first")
    log.count("train.csv", "row", "exact_duplicate_row", dup.sum(), "Proven", "Rule 2: the same row loaded twice")
    df = df[~dup].copy()
    df["_rid"], df["_ts"] = df["Record_ID"].str.strip(), N.parse_ts(df["Load_Timestamp"])
    df = df.sort_values(["_rid", "_ts", "_row"], kind="stable")
    keep = ~df.duplicated("_rid", keep="last")
    log.count("train.csv", "row", "superseded_by_later_load", (~keep).sum(), "Proven", "Rule 2: repeated Record_ID, latest Load_Timestamp kept")
    superseded = df[~keep][raw_cols + ["_row"]]
    df = df[keep].copy()
    df["_fixes"], df["_g"] = "", 0
    df["_id"] = df["_rid"].str.extract(r"(\d+)\s*$")[0].astype("int64")

    # dates
    df["_mi"], fmt = N.month_index(df["Date"])
    log.add(df, fmt != "YYYY-MM", "Date", "date_format", "Proven", "Same month written in another format", df["Date"], df["_mi"].map(lambda v: N.mi_to_ym(v) if pd.notna(v) else ""))
    expect = df["_ts"].dt.year * 12 + df["_ts"].dt.month - 2      # every row is loaded the month after delivery
    ycol, mcol = pd.to_numeric(df["Year"], errors="coerce"), pd.to_numeric(df["Month"], errors="coerce")
    typo = (df["_mi"] != expect) & (ycol == expect // 12)
    log.add(df, typo, "Date", "date_year_typo", "Confirmed", "Date is outside the extract; Load_Timestamp and the Year column agree on the real month", df["Date"], expect.map(N.mi_to_ym))
    df["_mi"] = df["_mi"].where(~typo, expect).astype("Int64")
    log.add(df, ~typo & (ycol != df["_mi"] // 12), "Year", "year_column_mismatch", "Proven", "Rule 1: Date is authoritative", df["Year"], df["_mi"] // 12)
    log.add(df, mcol != df["_mi"] % 12 + 1, "Month", "month_column_mismatch", "Proven", "Rule 1: Date is authoritative", df["Month"], df["_mi"] % 12 + 1)
    df["_date_vs_load_ok"] = df["_mi"] == expect

    # keys
    known = set(N.canon_sku(master["SKU_ID"]))
    df["_sku"] = N.canon_sku(df["SKU_ID"])
    df.loc[~df["_sku"].isin(known), "_sku"] = None
    log.add(df, df["_sku"].notna() & (df["SKU_ID"] != df["_sku"]), "SKU_ID", "sku_format", "Confirmed", "Case, spacing, separator or lost leading zeros; result exists in sku_master", df["SKU_ID"], df["_sku"])
    df["_reg"] = N.canon_region(df["Region"])
    log.add(df, df["_reg"].notna() & (df["Region"] != df["_reg"]), "Region", "region_label", "Proven", "Alias, case or spacing of one of the six regions", df["Region"], df["_reg"])
    rec = recover_region(df)
    blank = df["_reg"].isna()
    df.loc[rec.index, "_reg"] = rec
    log.add(df, blank & df["_reg"].notna(), "Region", "region_blank_recovered", "Confirmed", "Record_ID position and month sequence place the row in one series", df["Region"], df["_reg"])
    df["_chan"] = N.canon_channel(df["Sales_Channel"])
    log.add(df, df["_chan"].notna() & (df["Sales_Channel"] != df["_chan"]), "Sales_Channel", "channel_label", "Proven", "Alias, case or spacing of one of the four channels", df["Sales_Channel"], df["_chan"])
    names = df["Customer_Name"].value_counts()
    canon_cust = sorted(names[names >= 0.005 * len(df)].index)     # real names are frequent; every variant is rare. test.csv is not used
    df["_cust"], how = N.canon_customer(df["Customer_Name"], canon_cust)
    log.add(df, how == "format", "Customer_Name", "customer_label", "Proven", "Case, spacing or 'Inc.' suffix of a known customer", df["Customer_Name"], df["_cust"])
    log.add(df, how == "typo", "Customer_Name", "customer_typo", "Inferred", "Closest known customer name", df["Customer_Name"], df["_cust"])

    bad = df["_sku"].isna() | df["_reg"].isna() | df["_mi"].isna()
    quarantine = df[bad][raw_cols + ["_row"]].assign(reason=np.where(df.loc[bad, "_sku"].isna(), "SKU not resolved", np.where(df.loc[bad, "_reg"].isna(), "Region not resolved", "Date not resolved")))
    log.count("train.csv", "row", "quarantined", bad.sum(), "Unknown", "Key could not be resolved; row set aside, not used")
    df = df[~bad].copy()
    df["_mi"] = df["_mi"].astype("int64")

    # master attributes
    ms = master.assign(_sku=N.canon_sku(master["SKU_ID"])).drop_duplicates("_sku").set_index("_sku")
    bu_of = ms.groupby("Product_Family")["Business_Unit"].agg(lambda s: s.value_counts().index[0])
    fam = df["_sku"].map(ms["Product_Family"])
    log.add(df, df["Product_Family"].str.strip() == "", "Product_Family", "family_blank_filled", "Confirmed", "Taken from sku_master", "", fam)
    log.add(df, (df["Product_Family"].str.strip() != "") & (df["Product_Family"].str.strip() != fam), "Product_Family", "family_differs_from_master", "Confirmed", "sku_master used", df["Product_Family"], fam)
    log.add(df, df["Business_Unit"].str.strip() != fam.map(bu_of), "Business_Unit", "business_unit_fixed", "Proven", "Each family belongs to exactly one business unit", df["Business_Unit"], fam.map(bu_of))
    log.add(df, df["SKU_Description"].str.strip() == "", "SKU_Description", "description_blank_filled", "Confirmed", "Taken from sku_master", "", df["_sku"].map(ms["SKU_Description"]))
    df["_fam"], df["_bu"], df["_desc"] = fam, fam.map(bu_of), df["_sku"].map(ms["SKU_Description"])

    # numbers
    df["_u"], df["_p"], df["_r"] = N.to_number(df["Units_Sold"]), N.to_number(df["Unit_Price_USD"]), N.to_number(df["Revenue_USD"])
    log.add(df, df["Units_Sold"].str.contains(",", regex=False), "Units_Sold", "thousands_separator", "Proven", "Comma removed", df["Units_Sold"], df["_u"])
    df["_y"] = df["_mi"] // 12
    df["_sur"] = (df["_mi"] >= N.ym_to_mi(C.SURCHARGE["start"])) & (df["_mi"] <= N.ym_to_mi(C.SURCHARGE["end"]))
    df["_P"] = list_prices(df)
    resolve_units(df, log)

    # one row per key
    key = ["_mi", "_sku", "_reg"]
    clash = df.duplicated(key, keep=False)
    log.count("train.csv", "row", "key_clash_after_cleaning", clash.sum(), "Unknown", "Two different Record_IDs for one Date-SKU-Region; latest load kept")
    df = df.sort_values("_ts").drop_duplicates(key, keep="last")

    # lost rows, then the stockouts file as a second source
    lost = lost_rows(df, master, log)
    if len(lost):
        lost = lost[~lost.set_index(key).index.isin(df.set_index(key).index)]
        lost = lost.assign(_rid=lost["_id"].map(lambda v: f"CEL-{v:07d}"), _fixes="lost_row;", _g=RANK["Unknown"], _U=np.nan, _status="lost_row")
    df["_status"] = "observed"
    full = pd.concat([df, lost], ignore_index=True).sort_values(["_sku", "_reg", "_mi"]).reset_index(drop=True)
    for c in ("_cust", "_chan", "_fam", "_bu", "_desc"):
        full[c] = full.groupby(["_sku", "_reg"])[c].transform(lambda s: s.ffill().bfill())
    yr, sur = full["_mi"] // 12, (full["_mi"] >= N.ym_to_mi(C.SURCHARGE["start"])) & (full["_mi"] <= N.ym_to_mi(C.SURCHARGE["end"]))
    lp = full.assign(_y=yr, _sur=sur).dropna(subset=["_P"]).groupby(["_sku", "_y", "_sur"])["_P"].first().rename("_P2").reset_index()
    full["_P"] = full["_P"].fillna(pd.Series(full.assign(_y=yr, _sur=sur).merge(lp, how="left", on=["_sku", "_y", "_sur"])["_P2"].to_numpy(), index=full.index))

    so = stock.assign(_sku=N.canon_sku(stock["SKU_ID"]), _reg=N.canon_region(stock["Region"]), _mi=N.month_index(stock["Date"])[0].astype("int64"),
                      _ship=N.to_number(stock["Shipped_Units"]))
    full = full.merge(so[key + ["_ship"]].drop_duplicates(key), how="left", on=key)
    listed = full["_ship"].notna()
    key_checked = int((listed & full["_U"].notna()).sum())
    key_equal = int((listed & (full["_U"] == full["_ship"])).sum())
    key_miss = full.loc[listed & full["_U"].notna() & (full["_U"] != full["_ship"]), "_fixes"].value_counts().head(12).to_dict()
    fill = listed & (full["_U"].isna() | (full["_U"] != full["_ship"]))
    full.loc[fill, "_U"] = full.loc[fill, "_ship"]
    full.loc[fill, "_g"] = RANK["Confirmed"]
    full.loc[fill, "_fixes"] = full.loc[fill, "_fixes"] + "units_from_stockouts_file;"
    log.count("train.csv", "Units_Sold", "units_from_stockouts_file", fill.sum(), "Confirmed", "Shipped_Units in inventory_stockouts.csv is what train.csv should show")
    full["_rev_clean"] = (full["_U"] * full["_P"]).round(2).where(full["_U"] > 0, 0.0).where(full["_U"].notna())

    clean = pd.DataFrame({
        "Date": full["_mi"].map(N.mi_to_ym), "SKU_ID": full["_sku"], "Region": full["_reg"], "Product_Family": full["_fam"],
        "Business_Unit": full["_bu"], "SKU_Description": full["_desc"], "Customer_Name": full["_cust"], "Sales_Channel": full["_chan"],
        "Units_Sold": full["_U"], "List_Price_USD": full["_P"], "Revenue_USD": full["_rev_clean"],
        "Units_Raw": full["Units_Sold"].fillna(""), "Record_ID": full["_rid"], "Row_Status": full["_status"],
        "Grade": full["_g"].map(lambda v: C.GRADES[int(v)]), "Fixes": full["_fixes"].str.rstrip(";"),
    })

    checks = {
        "rows_in": int(len(train)), "rows_out": int(len(clean)), "observed": int((clean["Row_Status"] == "observed").sum()),
        "lost_rows_added": int((clean["Row_Status"] == "lost_row").sum()), "quarantined": int(len(quarantine)),
        "key_unique": bool(not clean.duplicated(["Date", "SKU_ID", "Region"]).any()),
        "series": int(clean.groupby(["SKU_ID", "Region"]).ngroups), "skus": int(clean["SKU_ID"].nunique()),
        "regions": sorted(clean["Region"].unique()), "customers": int(clean["Customer_Name"].nunique()),
        "channels": sorted(clean["Sales_Channel"].dropna().unique()),
        "date_range": [clean["Date"].min(), clean["Date"].max()],
        "units_missing": int(clean["Units_Sold"].isna().sum()),
        "units_not_whole_or_negative": int((clean["Units_Sold"].notna() & ((clean["Units_Sold"] % 1 != 0) | (clean["Units_Sold"] < 0))).sum()),
        "date_matches_load_month_share": round(float(df["_date_vs_load_ok"].mean()), 6),
        "answer_key_stockout_rows_matched": key_checked,
        "answer_key_units_equal_shipped": key_equal,
        "answer_key_mismatches_by_fix": key_miss,
        "stockout_rows_set_from_shipped_units": int(fill.sum()),
        "rows_by_grade": clean["Grade"].value_counts().to_dict(),
        "units_total_by_year": {str(y): float(v) for y, v in clean.groupby(clean["Date"].str[:4])["Units_Sold"].sum().items()},
        "price_and_revenue_missing_rows_vs_series_median": full.loc[full["_fixes"].str.contains("price_and_revenue_missing"), ["_U", "_m"]].eval("_U / _m").describe().round(3).to_dict(),
        "price_other_currency_ratio_top": (df.loc[df["_fixes"].str.contains("price_other_currency"), "_p"] / df.loc[df["_fixes"].str.contains("price_other_currency"), "_P"]).round(2).value_counts().head(10).to_dict(),
        "decimal_noise_size_quantiles": (df.loc[df["_fixes"].str.contains("units_decimal_noise"), "_u"].abs() - df.loc[df["_fixes"].str.contains("units_decimal_noise"), "_U"]).abs().quantile([.5, .9, 1]).round(3).to_dict(),
        "units_revenue_conflict_examples": df.loc[df["_fixes"].str.contains("units_revenue_conflict"), raw_cols].head(6).to_dict("records"),
        "superseded_examples": superseded.head(2).to_dict("records"),
    }
    raw_units = N.to_number(train["Units_Sold"])
    checks["before_after"] = {
        "Rows": [int(len(train)), int(len(clean))],
        "Distinct region spellings": [int(train["Region"].nunique()), int(clean["Region"].nunique())],
        "Distinct channel spellings": [int(train["Sales_Channel"].nunique()), int(clean["Sales_Channel"].nunique())],
        "Distinct customer spellings": [int(train["Customer_Name"].nunique()), int(clean["Customer_Name"].nunique())],
        "Distinct SKU spellings": [int(train["SKU_ID"].nunique()), int(clean["SKU_ID"].nunique())],
        "Distinct date formats": [int(N.month_index(train["Date"])[1].nunique()), 1],
        "Rows with blank or unreadable units": [int(raw_units.isna().sum()), int(clean["Units_Sold"].isna().sum())],
        "Rows with negative units": [int((raw_units < 0).sum()), int((clean["Units_Sold"] < 0).sum())],
        "Largest single quantity": [float(raw_units.max()), float(clean["Units_Sold"].max())],
        "Total units as recorded": [float(raw_units.sum()), float(clean["Units_Sold"].sum())],
    }
    first_sale = clean[clean["Units_Sold"] > 0].groupby("SKU_ID")["Date"].min()
    early = first_sale[first_sale < first_sale.index.map(ms["Launch_Date"])]
    checks["skus_selling_before_master_launch"] = {k: [v, ms.at[k, "Launch_Date"]] for k, v in early.items()}
    wrong_bu = ms[ms["Business_Unit"] != ms["Product_Family"].map(bu_of)]
    checks["master_rows_with_wrong_business_unit"] = wrong_bu.reset_index()[["_sku", "Product_Family", "Business_Unit"]].to_dict("records")
    return clean, log, quarantine, checks
