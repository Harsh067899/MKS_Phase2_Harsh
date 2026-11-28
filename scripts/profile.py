#!/usr/bin/env python3
"""
Celeris stage 1: profile the 7 raw files. Read-only, changes nothing.

    python profile.py --data data/raw --out outputs

Writes outputs/profile.json. Needs only pandas and numpy.
Every file is read as text so nothing is silently converted.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import traceback
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

FILES = {
    "train": ("train.csv", "train"),
    "test": ("test.csv", "test"),
    "macro": ("macro_indicators.csv", "macro"),
    "master": ("sku_master.csv", "master"),
    "events": ("events_calendar.csv", "event"),
    "stockouts": ("inventory_stockouts.csv", "stockout"),
    "sample": ("sample_submission.csv", "sample"),
}
HIST_END = "2026-10"
FC_START, FC_END = "2026-11", "2028-05"


# ---------------------------------------------------------------- helpers
def locate(data_dir: Path, key: str) -> Path | None:
    name, token = FILES[key]
    p = data_dir / name
    if p.exists():
        return p
    hits = [f for f in sorted(data_dir.glob("*.csv")) if token in f.name.lower()]
    return hits[0] if hits else None


def read_csv(path: Path) -> pd.DataFrame:
    df, enc_used = None, None
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding=enc)
            enc_used = enc
            break
        except UnicodeDecodeError:
            continue
    if df is None:
        raise ValueError(f"cannot decode {path}")
    if df.shape[1] == 1:
        for sep in ("\t", ";", "|"):
            alt = pd.read_csv(path, dtype=str, keep_default_na=False, encoding=enc_used, sep=sep)
            if alt.shape[1] > 1:
                df = alt
                break
    df.columns = [str(c).strip() for c in df.columns]
    return df


def num(s: pd.Series) -> pd.Series:
    x = s.astype(str).str.strip().str.replace(",", "", regex=False)
    x = x.str.replace(r"^[^\d\-.]+", "", regex=True)
    return pd.to_numeric(x, errors="coerce")


def top(s, n=20) -> dict:
    vc = pd.Series(s).value_counts(dropna=False).head(n)
    return {str(k): int(v) for k, v in vc.items()}


def norm_label(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.casefold().str.replace(r"\s+", " ", regex=True)


def norm_sku(s: pd.Series) -> pd.Series:
    x = s.astype(str).str.strip().str.upper().str.replace(r"[\s_]+", "-", regex=True)
    return x.str.replace(r"^([A-Z]{3})(\d{3})$", r"\1-\2", regex=True)


DATE_PATTERNS = [
    ("blank", re.compile(r"^$")),
    ("YYYY-MM", re.compile(r"^\d{4}-\d{1,2}$")),
    ("YYYY-MM-DD", re.compile(r"^\d{4}-\d{1,2}-\d{1,2}([ T].*)?$")),
    ("YYYY/MM", re.compile(r"^\d{4}/\d{1,2}$")),
    ("YYYY/MM/DD", re.compile(r"^\d{4}/\d{1,2}/\d{1,2}$")),
    ("N/N/YYYY", re.compile(r"^\d{1,2}/\d{1,2}/\d{4}$")),
    ("N-N-YYYY", re.compile(r"^\d{1,2}-\d{1,2}-\d{4}$")),
    ("MM/YYYY", re.compile(r"^\d{1,2}/\d{4}$")),
    ("MM-YYYY", re.compile(r"^\d{1,2}-\d{4}$")),
    ("Mon-YY", re.compile(r"^[A-Za-z]{3,9}[- /]\d{2,4}$")),
    ("YY-Mon", re.compile(r"^\d{2,4}[- /][A-Za-z]{3,9}$")),
    ("YYYYMM", re.compile(r"^(19|20)\d{2}(0[1-9]|1[0-2])$")),
]
MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}


def date_fmt(v: str) -> str:
    v = str(v).strip()
    for name, pat in DATE_PATTERNS:
        if pat.match(v):
            return name
    return "other"


def to_month(v: str):
    """Best-effort 'YYYY-MM' for analysis only. Ambiguous N/N/YYYY is read as M/D/YYYY."""
    v = str(v).strip()
    f = date_fmt(v)
    try:
        if f in ("YYYY-MM", "YYYY-MM-DD"):
            y, m = re.split(r"[-T ]", v)[:2]
        elif f in ("YYYY/MM", "YYYY/MM/DD"):
            y, m = v.split("/")[:2]
        elif f == "N/N/YYYY":
            a, b, y = v.split("/")
            m = a if int(a) <= 12 else b
        elif f == "N-N-YYYY":
            a, b, y = v.split("-")
            m = b if int(b) <= 12 else a
        elif f in ("MM/YYYY", "MM-YYYY"):
            m, y = re.split(r"[/-]", v)
        elif f == "Mon-YY":
            a, y = re.split(r"[- /]", v)
            m = MONTHS[a[:3].lower()]
        elif f == "YY-Mon":
            y, a = re.split(r"[- /]", v)
            m = MONTHS[a[:3].lower()]
        elif f == "YYYYMM":
            y, m = v[:4], v[4:]
        else:
            return None
        y, m = int(y), int(m)
        if y < 100:
            y += 2000
        if not (1 <= m <= 12 and 1990 <= y <= 2100):
            return None
        return f"{y:04d}-{m:02d}"
    except Exception:
        return None


def ym_to_mi(ym):
    return int(ym[:4]) * 12 + int(ym[5:7]) - 1 if isinstance(ym, str) else np.nan


def mi_to_ym(mi) -> str:
    mi = int(mi)
    return f"{mi // 12:04d}-{mi % 12 + 1:02d}"


def add_month(df: pd.DataFrame, col: str = "Date") -> pd.DataFrame:
    u = df[col].unique()
    df["_fmt"] = df[col].map({v: date_fmt(v) for v in u})
    df["_ym"] = df[col].map({v: to_month(v) for v in u})
    df["_mi"] = df["_ym"].map(ym_to_mi)
    return df


def fmt_report(df: pd.DataFrame, col: str) -> dict:
    out = {}
    f = df[col].map(date_fmt)
    for name, cnt in f.value_counts().items():
        ex = df.loc[f == name, col].drop_duplicates().head(3).tolist()
        out[name] = {"rows": int(cnt), "examples": ex}
    return out


def parse_ts(s: pd.Series) -> pd.Series:
    if int(pd.__version__.split(".")[0]) >= 2:
        return pd.to_datetime(s, errors="coerce", format="mixed")
    return pd.to_datetime(s, errors="coerce")


def basic(df: pd.DataFrame) -> dict:
    return {
        "rows": int(len(df)),
        "columns": list(df.columns),
        "blank_cells": {c: int((df[c].astype(str).str.strip() == "").sum()) for c in df.columns
                        if (df[c].astype(str).str.strip() == "").any()},
        "padded_cells": {c: int((df[c].astype(str) != df[c].astype(str).str.strip()).sum()) for c in df.columns
                         if (df[c].astype(str) != df[c].astype(str).str.strip()).any()},
        "exact_duplicate_rows": int(df.duplicated().sum()),
    }


def label_values(df: pd.DataFrame, cols, cap=80) -> dict:
    out = {}
    for c in cols:
        if c not in df.columns:
            continue
        raw = df[c].astype(str)
        n = norm_label(raw)
        variants = raw.groupby(n).nunique()
        out[c] = {
            "distinct_raw": int(raw.nunique()),
            "distinct_after_trim_and_case": int(n.nunique()),
            "values": top(raw, cap),
            "case_or_space_variants": {k: sorted(raw[n == k].unique().tolist())[:6]
                                       for k in variants[variants > 1].index[:25]},
        }
    return out


# ---------------------------------------------------------------- sales prep
def prep_sales(df: pd.DataFrame, with_values: bool) -> pd.DataFrame:
    t = add_month(df.copy())
    t["_sku"] = norm_sku(t["SKU_ID"])
    t["_reg"] = norm_label(t["Region"])
    t["_cust"] = norm_label(t["Customer_Name"]) if "Customer_Name" in t else ""
    t["_chan"] = norm_label(t["Sales_Channel"]) if "Sales_Channel" in t else ""
    if with_values:
        t["_rid"] = t["Record_ID"].astype(str).str.strip()
        t["_u"] = num(t["Units_Sold"])
        t["_p"] = num(t["Unit_Price_USD"])
        t["_r"] = num(t["Revenue_USD"])
        t["_ts"] = parse_ts(t["Load_Timestamp"])
    return t


def dedupe_record_id(t: pd.DataFrame) -> pd.DataFrame:
    has = t["_rid"] != ""
    d = t[has].sort_values(["_rid", "_ts"], kind="stable", na_position="first").drop_duplicates("_rid", keep="last")
    return pd.concat([d, t[~has]], ignore_index=True)


def one_per_key(d: pd.DataFrame) -> pd.DataFrame:
    k = d[d["_mi"].notna()].sort_values("_ts", kind="stable", na_position="first")
    k = k.drop_duplicates(["_mi", "_sku", "_reg"], keep="last").copy()
    k["_mi"] = k["_mi"].astype(int)
    return k


# ---------------------------------------------------------------- train sections
def sec_record_id(t):
    vc = t.loc[t["_rid"] != "", "_rid"].value_counts()
    rep = vc[vc > 1]
    out = {
        "blank_ids": int((t["_rid"] == "").sum()),
        "distinct_ids": int(vc.size),
        "ids_repeated": int(rep.size),
        "rows_in_repeated_ids": int(rep.sum()),
        "max_repeats": int(vc.max()) if len(vc) else 0,
        "pattern_counts": top(t["_rid"].str.replace(r"\d", "9", regex=True), 8),
    }
    if len(rep):
        g = t[t["_rid"].isin(rep.index)].groupby("_rid")
        out["repeats_where_units_differ"] = int((g["Units_Sold"].nunique() > 1).sum())
        out["repeats_where_timestamp_differs"] = int((g["Load_Timestamp"].nunique() > 1).sum())
        out["repeats_where_date_sku_region_differ"] = int(
            ((g["_ym"].nunique() > 1) | (g["_sku"].nunique() > 1) | (g["_reg"].nunique() > 1)).sum())
        out["repeats_fully_identical_rows"] = int((g.apply(lambda x: len(x.drop(columns=[c for c in x if c.startswith("_")]).drop_duplicates()) == 1)).sum())
        ex = rep.index[:2]
        out["examples"] = t[t["_rid"].isin(ex)][[c for c in t.columns if not c.startswith("_")]].to_dict("records")
    return out


def sec_dates(t):
    out = {"formats": fmt_report(t, "Date"), "unparsed_rows": int(t["_ym"].isna().sum())}
    ok = t["_ym"].notna()
    y = pd.to_numeric(t["Year"], errors="coerce")
    m = pd.to_numeric(t["Month"], errors="coerce")
    dy = t["_ym"].str[:4].astype(float)
    dm = t["_ym"].str[5:7].astype(float)
    out["year_disagrees_with_date"] = int((ok & (y != dy)).sum())
    out["month_disagrees_with_date"] = int((ok & (m != dm)).sum())
    out["year_values"] = top(t["Year"], 15)
    out["month_values"] = top(t["Month"], 20)
    out["date_range"] = [t.loc[ok, "_ym"].min(), t.loc[ok, "_ym"].max()]
    out["rows_outside_2019_01_to_2026_10"] = int((ok & ((t["_ym"] < "2019-01") | (t["_ym"] > HIST_END))).sum())
    bad = t[ok & ((y != dy) | (m != dm))]
    out["disagreement_examples"] = bad[["Date", "Year", "Month"]].head(5).to_dict("records")
    return out


def sec_sku(t):
    raw = t["SKU_ID"].astype(str)
    okp = raw.str.match(r"^[A-Z]{3}-\d{3}$")
    out = {
        "distinct_raw": int(raw.nunique()),
        "distinct_normalised": int(t["_sku"].nunique()),
        "rows_not_matching_AAA-999": int((~okp).sum()),
        "bad_pattern_examples": top(raw[~okp], 15),
        "still_bad_after_normalising": top(t.loc[~t["_sku"].str.match(r"^[A-Z]{3}-\d{3}$"), "_sku"], 10),
        "skus_per_prefix": top(t.drop_duplicates("_sku")["_sku"].str[:3], 12),
    }
    dn = t.groupby("_sku")["SKU_Description"].nunique()
    multi = dn[dn > 1]
    out["skus_with_more_than_one_description"] = int(multi.size)
    ex = {}
    for sku in multi.index[:4]:
        g = t[t["_sku"] == sku].groupby("SKU_Description")["_ym"].agg(["min", "max", "size"])
        ex[sku] = {d: [r["min"], r["max"], int(r["size"])] for d, r in g.iterrows()}
    out["description_examples_first_last_rows"] = ex
    fam = t.groupby("_sku")["Product_Family"].agg(lambda s: norm_label(s).nunique())
    out["skus_with_more_than_one_family_label"] = int((fam > 1).sum())
    return out


def sec_values(t):
    out = {}
    for col, v in (("Units_Sold", "_u"), ("Unit_Price_USD", "_p"), ("Revenue_USD", "_r")):
        raw = t[col].astype(str).str.strip()
        x = t[v]
        nonnum = (raw != "") & x.isna()
        pos = x[x > 0]
        out[col] = {
            "blank": int((raw == "").sum()),
            "non_numeric": int(nonnum.sum()),
            "non_numeric_examples": top(raw[nonnum], 8),
            "contains_comma": int(raw.str.contains(",").sum()),
            "negative": int((x < 0).sum()),
            "zero": int((x == 0).sum()),
            "non_integer": int(((x % 1) != 0).sum()) if col == "Units_Sold" else None,
            "positive_quantiles": {q: float(pos.quantile(p)) for q, p in
                                   (("p01", .01), ("p50", .5), ("p90", .9), ("p99", .99), ("p999", .999), ("max", 1))}
            if len(pos) else {},
        }

    def state(x, raw):
        return np.where(raw == "", "blank", np.where(x.isna(), "bad", np.where(x == 0, "0", np.where(x < 0, "neg", "pos"))))
    combo = pd.Series(state(t["_u"], t["Units_Sold"].str.strip())) + " | " + \
        pd.Series(state(t["_p"], t["Unit_Price_USD"].str.strip())) + " | " + \
        pd.Series(state(t["_r"], t["Revenue_USD"].str.strip()))
    out["units | price | revenue state"] = top(combo, 30)
    return out


def sec_reconcile(t):
    m = (t["_u"] > 0) & (t["_p"] > 0) & (t["_r"] > 0)
    ratio = t.loc[m, "_r"] / (t.loc[m, "_u"] * t.loc[m, "_p"])
    ok = (ratio - 1).abs() <= 0.005
    out = {
        "rows_checked": int(m.sum()),
        "rows_reconciling_within_half_pct": int(ok.sum()),
        "rows_not_reconciling": int((~ok).sum()),
        "ratio_revenue_over_units_x_price (top values)": top(ratio[~ok].map(lambda v: float(f"{v:.3g}")), 25),
        "not_reconciling_by_year": top(t.loc[ratio[~ok].index, "_ym"].str[:4], 10),
        "not_reconciling_by_region": top(t.loc[ratio[~ok].index, "Region"], 12),
    }
    b = t["_u"].isna() & (t["_p"] > 0) & (t["_r"] > 0)
    implied = t.loc[b, "_r"] / t.loc[b, "_p"]
    out["blank_units_with_price_and_revenue"] = int(b.sum())
    out["of_which_revenue_over_price_is_whole_number"] = int(((implied - implied.round()).abs() < 0.02).sum())
    b2 = (t["_u"] > 0) & (t["_p"] > 0) & t["_r"].isna()
    b3 = (t["_u"] > 0) & t["_p"].isna() & (t["_r"] > 0)
    out["blank_revenue_with_units_and_price"] = int(b2.sum())
    out["blank_price_with_units_and_revenue"] = int(b3.sum())
    return out


def sec_price(t):
    m = (t["_u"] > 0) & (t["_p"] > 0) & t["_ym"].notna()
    x = t.loc[m, ["_sku", "_ym", "_p", "Region"]].copy()
    x["_y"] = x["_ym"].str[:4]
    x["_p2"] = x["_p"].round(2)
    mode = x.groupby(["_sku", "_y"])["_p2"].agg(lambda s: s.value_counts().index[0]).rename("_mode")
    x = x.join(mode, on=["_sku", "_y"])
    ratio = x["_p2"] / x["_mode"]
    ok = (ratio - 1).abs() <= 0.005
    share = ok.groupby([x["_sku"], x["_y"]]).mean()
    out = {
        "rows_checked": int(len(x)),
        "rows_at_sku_year_modal_price": int(ok.sum()),
        "rows_off_modal_price": int((~ok).sum()),
        "sku_years": int(len(share)),
        "sku_years_with_under_80pct_at_mode": int((share < 0.8).sum()),
        "price_over_modal_price (top values)": top(ratio[~ok].map(lambda v: float(f"{v:.3g}")), 25),
        "off_price_by_region": top(x.loc[~ok, "Region"], 12),
        "off_price_by_month": top(x.loc[~ok, "_ym"], 12),
    }
    mp = mode.unstack("_y").sort_index(axis=1)
    chg = mp.pct_change(axis=1, fill_method=None) * 100
    out["yoy_modal_price_change_pct"] = {
        str(y): {"median": round(float(chg[y].median()), 2), "p10": round(float(chg[y].quantile(.1)), 2),
                 "p90": round(float(chg[y].quantile(.9)), 2), "skus": int(chg[y].notna().sum())}
        for y in chg.columns[1:] if chg[y].notna().any()}
    within = x.groupby(["_sku", "_y"])["_p2"].nunique()
    out["sku_years_with_single_price"] = int((within == 1).sum())
    return out


def sec_keys(d):
    v = d[d["_mi"].notna()]
    g = v.groupby(["_mi", "_sku", "_reg"])
    size = g.size()
    multi = size[size > 1]
    out = {
        "rows_after_record_id_dedupe": int(len(d)),
        "rows_with_unusable_date": int(d["_mi"].isna().sum()),
        "distinct_date_sku_region": int(size.size),
        "keys_with_more_than_one_row": int(multi.size),
        "rows_in_those_keys": int(multi.sum()),
    }
    if len(multi):
        mm = v.set_index(["_mi", "_sku", "_reg"]).loc[multi.index].reset_index()
        gg = mm.groupby(["_mi", "_sku", "_reg"])
        out["of_which_units_all_equal"] = int((gg["_u"].nunique(dropna=False) == 1).sum())
        out["of_which_customer_differs"] = int((gg["_cust"].nunique() > 1).sum())
        out["of_which_channel_differs"] = int((gg["_chan"].nunique() > 1).sum())
        out["of_which_raw_region_or_sku_text_differs"] = int(((gg["Region"].nunique() > 1) | (gg["SKU_ID"].nunique() > 1)).sum())
        out["of_which_raw_date_text_differs"] = int((gg["Date"].nunique() > 1).sum())
        first = multi.index[:2]
        ex = mm[mm.set_index(["_mi", "_sku", "_reg"]).index.isin(first)]
        out["examples"] = ex[[c for c in ex.columns if not c.startswith("_")]].to_dict("records")
    return out


def sec_grid(k, test_t):
    g = k.groupby(["_sku", "_reg"])["_mi"]
    s = pd.DataFrame({"first": g.min(), "last": g.max(), "n": g.nunique()})
    s["expected"] = s["last"] - s["first"] + 1
    s["missing"] = s["expected"] - s["n"]
    miss = Counter()
    have = k.groupby(["_sku", "_reg"])["_mi"].agg(set)
    for key, row in s[s["missing"] > 0].iterrows():
        for mi in set(range(int(row["first"]), int(row["last"]) + 1)) - have[key]:
            miss[mi] += 1
    hist_end = ym_to_mi(HIST_END)
    out = {
        "series_in_train": int(len(s)),
        "rows_expected_between_first_and_last": int(s["expected"].sum()),
        "rows_missing_inside_spans": int(s["missing"].sum()),
        "series_with_any_missing_month": int((s["missing"] > 0).sum()),
        "missing_per_series_quantiles": {q: float(s["missing"].quantile(p)) for q, p in (("p50", .5), ("p90", .9), ("max", 1))},
        "months_with_most_missing_rows": {mi_to_ym(m): c for m, c in miss.most_common(15)},
        "missing_rows_by_year": dict(sorted(Counter(mi_to_ym(m)[:4] for m in miss.elements()).items())),
        "series_first_month_by_year": top(s["first"].map(lambda v: mi_to_ym(v)[:4]).sort_values(), 12),
        "series_ending_at_2026_10": int((s["last"] == hist_end).sum()),
        "series_ending_earlier_by_year": top(s.loc[s["last"] < hist_end, "last"].map(lambda v: mi_to_ym(v)[:4]), 12),
        "first_month_by_region": {r: mi_to_ym(v) for r, v in k.groupby("_reg")["_mi"].min().items()},
        "series_by_region": top(s.reset_index()["_reg"], 12),
    }
    if test_t is not None:
        ts = test_t[test_t["_mi"].notna()].groupby(["_sku", "_reg"])["_mi"].agg(["min", "max", "nunique", "size"])
        a, b = set(s.index), set(ts.index)
        out["test"] = {
            "series_in_test": int(len(ts)),
            "in_test_and_train": int(len(a & b)),
            "in_test_not_in_train": int(len(b - a)),
            "in_train_not_in_test": int(len(a - b)),
            "in_train_ending_2026_10_but_not_in_test": int(len(set(s[s["last"] == hist_end].index) - b)),
            "in_test_but_train_ended_before_2026_10": int(len(b & set(s[s["last"] < hist_end].index))),
            "months_per_test_series": top(ts["nunique"], 20),
            "test_series_first_month": top(ts["min"].map(mi_to_ym), 20),
            "test_series_last_month": top(ts["max"].map(mi_to_ym), 20),
            "test_series_with_gaps": int((ts["max"] - ts["min"] + 1 != ts["nunique"]).sum()),
            "examples_in_test_not_in_train": [list(x) for x in sorted(b - a)[:8]],
        }
    return out


def sec_idgaps(k):
    x = k[["_rid", "_sku", "_reg", "_mi"]].copy()
    x["_n"] = pd.to_numeric(x["_rid"].str.extract(r"(\d+)\s*$")[0], errors="coerce")
    x = x.dropna(subset=["_n"]).sort_values("_n")
    n = x["_n"].to_numpy()
    same = (x["_sku"].to_numpy()[1:] == x["_sku"].to_numpy()[:-1]) & (x["_reg"].to_numpy()[1:] == x["_reg"].to_numpy()[:-1])
    dmi = np.diff(x["_mi"].to_numpy())
    did = np.diff(n)
    gap = did > 1
    return {
        "numeric_id_min_max": [int(n.min()), int(n.max())],
        "distinct_ids": int(len(np.unique(n))),
        "integers_missing_in_id_range": int(n.max() - n.min() + 1 - len(np.unique(n))),
        "neighbouring_ids_in_same_series_share": round(float(same.mean()), 4),
        "neighbouring_ids_same_series_and_next_month_share": round(float((same & (dmi == 1)).mean()), 4),
        "id_gaps": int(gap.sum()),
        "id_gaps_inside_one_series": int((gap & same).sum()),
        "id_gaps_inside_series_where_id_gap_equals_month_gap": int((gap & same & (did == dmi)).sum()),
        "month_gaps_inside_series_with_no_id_gap": int((same & (dmi > 1) & (did == 1)).sum()),
        "id_gap_sizes": top(did[gap].astype(int), 10),
    }


def _mode(a):
    v, c = np.unique(a, return_counts=True)
    return int(v[c.argmax()]), float(c.max() / c.sum())


def sec_cycles(k):
    rows = []
    pos = k[k["_u"] > 0].sort_values(["_sku", "_reg", "_mi"])
    for key, g in pos.groupby(["_sku", "_reg"], sort=False):
        mi = g["_mi"].to_numpy()
        gaps = np.diff(mi)
        if len(gaps) < 6:
            rows.append((0, np.nan, 0, 0))
            continue
        mode, share = _mode(gaps)
        recent = gaps[mi[1:] > mi.max() - 24]
        early = gaps[mi[1:] <= mi.max() - 24]
        rmode = _mode(recent)[0] if len(recent) >= 4 else 0
        emode = _mode(early)[0] if len(early) >= 4 else 0
        rows.append((mode, share, rmode, emode))
    c = pd.DataFrame(rows, columns=["mode", "share", "recent", "early"])
    known = c[c["mode"] > 0]
    both = c[(c["recent"] > 0) & (c["early"] > 0)]
    changed = both[both["recent"] != both["early"]]
    kk = k[k["_u"].notna()]
    return {
        "zero_share_all_rows": round(float((kk["_u"] == 0).mean()), 4),
        "zero_share_by_channel": {ch: round(float(v), 4) for ch, v in (kk["_u"] == 0).groupby(kk["_chan"]).mean().items()},
        "zero_share_by_year": {y: round(float(v), 4) for y, v in (kk["_u"] == 0).groupby(kk["_ym"].str[:4]).mean().items()},
        "series_with_enough_orders": int(len(known)),
        "series_too_sparse": int((c["mode"] == 0).sum()),
        "series_by_usual_gap_between_orders_months": top(known["mode"], 10),
        "mean_share_of_gaps_equal_to_usual_gap": {int(m): round(float(v), 3) for m, v in known.groupby("mode")["share"].mean().items()},
        "series_with_regularity_over_90pct": int((known["share"] >= 0.9).sum()),
        "series_with_regularity_under_60pct": int((known["share"] < 0.6).sum()),
        "series_where_last_24m_gap_differs_from_earlier": int((both["recent"] != both["early"]).sum()),
        "early_gap -> recent_gap (changes only)": top(changed["early"].astype(int).astype(str) + "->" + changed["recent"].astype(int).astype(str), 12),
    }


def sec_customers(k, test_t):
    g = k.sort_values("_mi").groupby(["_sku", "_reg"])
    ncust, nchan = g["_cust"].nunique(), g["_chan"].nunique()
    out = {
        "series_with_more_than_one_customer_in_train": int((ncust > 1).sum()),
        "customers_per_series": top(ncust, 8),
        "series_with_more_than_one_channel_in_train": int((nchan > 1).sum()),
        "distinct_customers": int(k["_cust"].nunique()),
        "customer_change_months (top)": {},
    }
    kk = k.sort_values(["_sku", "_reg", "_mi"])
    same = (kk["_sku"] == kk["_sku"].shift()) & (kk["_reg"] == kk["_reg"].shift())
    chg = same & (kk["_cust"] != kk["_cust"].shift())
    out["customer_changes_total"] = int(chg.sum())
    out["customer_change_months (top)"] = top(kk.loc[chg, "_ym"], 12)
    out["customer_changes_by_year"] = top(kk.loc[chg, "_ym"].str[:4].sort_values(), 12)
    if test_t is not None:
        last = g[["_cust", "_chan"]].last()
        tt = test_t[test_t["_mi"].notna()].sort_values("_mi").groupby(["_sku", "_reg"])
        first = tt[["_cust", "_chan"]].first()
        j = last.join(first, how="inner", lsuffix="_train", rsuffix="_test")
        out["test"] = {
            "series_compared": int(len(j)),
            "first_test_customer_differs_from_last_train": int((j["_cust_train"] != j["_cust_test"]).sum()),
            "first_test_channel_differs_from_last_train": int((j["_chan_train"] != j["_chan_test"]).sum()),
            "test_series_with_customer_change_inside_window": int((tt["_cust"].nunique() > 1).sum()),
            "test_series_with_channel_change_inside_window": int((tt["_chan"].nunique() > 1).sum()),
            "test_customers_not_seen_in_train": sorted(set(test_t["_cust"]) - set(k["_cust"]))[:10],
        }
    return out


def sec_lifecycle(k, test_t, master):
    ms = master.copy()
    ms["_sku"] = norm_sku(ms["SKU_ID"])
    ms["_launch"] = ms["Launch_Date"].map(to_month).map(ym_to_mi)
    ms["_eol"] = ms["EOL_Date"].map(to_month).map(ym_to_mi)
    m1 = ms.drop_duplicates("_sku").set_index("_sku")
    x = k.join(m1[["_launch", "_eol", "Product_Family", "Lifecycle_Status"]], on="_sku", rsuffix="_master")
    sold = x["_u"] > 0
    before, after = x["_mi"] < x["_launch"], x["_mi"] > x["_eol"]
    fam_diff = norm_label(x["Product_Family"]) != norm_label(x["Product_Family_master"].fillna(""))
    out = {
        "train_skus_not_in_master": sorted(set(k["_sku"]) - set(m1.index))[:15],
        "master_skus_not_in_train": int(len(set(m1.index) - set(k["_sku"]))),
        "master_skus_not_in_train_by_status": top(m1.loc[sorted(set(m1.index) - set(k["_sku"])), "Lifecycle_Status"], 8),
        "rows_before_launch": int(before.sum()),
        "rows_before_launch_with_units": int((before & sold).sum()),
        "skus_with_units_before_launch": int(x.loc[before & sold, "_sku"].nunique()),
        "months_before_launch (units>0)": top((x["_launch"] - x["_mi"])[before & sold].astype(int), 10),
        "rows_after_eol": int(after.sum()),
        "rows_after_eol_with_units": int((after & sold).sum()),
        "skus_with_units_after_eol": int(x.loc[after & sold, "_sku"].nunique()),
        "months_after_eol (units>0)": top((x["_mi"] - x["_eol"])[after & sold].astype(int), 10),
        "rows_in_eol_month_with_units": int(((x["_mi"] == x["_eol"]) & sold).sum()),
        "rows_in_eol_month_zero_units": int(((x["_mi"] == x["_eol"]) & (x["_u"] == 0)).sum()),
        "rows_where_family_differs_from_master": int((fam_diff & x["Product_Family_master"].notna()).sum()),
    }
    first_sale = k[k["_u"] > 0].groupby("_sku")["_mi"].min()
    lag = (first_sale - m1["_launch"]).dropna()
    out["first_sale_minus_launch_months (launch>=2019)"] = top(lag[m1["_launch"].reindex(lag.index) >= ym_to_mi("2019-01")].astype(int), 12)
    if test_t is not None:
        y = test_t[test_t["_mi"].notna()].join(m1[["_launch", "_eol", "Lifecycle_Status"]], on="_sku")
        out["test"] = {
            "test_skus_not_in_master": sorted(set(test_t["_sku"]) - set(m1.index))[:10],
            "test_rows_after_eol": int((y["_mi"] > y["_eol"]).sum()),
            "test_rows_in_eol_month": int((y["_mi"] == y["_eol"]).sum()),
            "test_rows_before_launch": int((y["_mi"] < y["_launch"]).sum()),
            "test_rows_by_lifecycle_status": top(y["Lifecycle_Status"], 8),
            "test_skus_by_lifecycle_status": top(y.drop_duplicates("_sku")["Lifecycle_Status"], 8),
            "test_skus_with_no_train_history": int(len(set(test_t["_sku"]) - set(k["_sku"]))),
            "test_skus_with_under_12_train_months": int((k.groupby("_sku")["_mi"].nunique().reindex(sorted(set(test_t["_sku"]))).fillna(0) < 12).sum()),
        }
    return out


def sec_outliers(k):
    pos = k[k["_u"] > 0]
    med = pos.groupby(["_sku", "_reg"])["_u"].median().rename("_med")
    x = pos.join(med, on=["_sku", "_reg"])
    r = x["_u"] / x["_med"]
    hi = r >= 5
    return {
        "positive_rows": int(len(x)),
        "rows_at_5x_series_median_or_more": int(hi.sum()),
        "rows_at_50x_or_more": int((r >= 50).sum()),
        "ratio_to_series_median (rounded, top)": top(r[hi].round().astype(int), 20),
        "high_rows_by_month": top(x.loc[hi, "_ym"], 12),
        "high_rows_by_region": top(x.loc[hi, "Region"], 10),
        "rows_at_a_fifth_of_median_or_less": int((r <= 0.2).sum()),
        "largest_examples": x.loc[r.sort_values(ascending=False).index[:5], ["Date", "SKU_ID", "Region", "Units_Sold", "Unit_Price_USD", "Revenue_USD", "_med"]].to_dict("records"),
    }


def sec_load(t):
    ok = t["_ts"].notna() & t["_mi"].notna()
    lm = t.loc[ok, "_ts"].dt.year * 12 + t.loc[ok, "_ts"].dt.month - 1
    lag = (lm - t.loc[ok, "_mi"]).astype(int)
    return {
        "timestamp_formats": top(t["Load_Timestamp"].astype(str).str.replace(r"\d", "9", regex=True), 8),
        "unparsed_timestamps": int(t["_ts"].isna().sum()),
        "load_month_minus_delivery_month": top(lag, 15),
        "rows_loaded_3_or_more_months_late": int((lag >= 3).sum()),
        "late_rows_by_load_month": top(t.loc[ok][lag >= 3]["_ts"].dt.strftime("%Y-%m"), 10),
    }


def sec_totals(k):
    kk = k[k["_u"].notna()].copy()
    kk["_y"] = kk["_ym"].str[:4]
    out = {
        "by_year": {y: {"rows": int(len(g)), "units": float(g["_u"].sum()), "series": int(g.groupby(["_sku", "_reg"]).ngroups)}
                    for y, g in kk.groupby("_y")},
        "units_by_month": {ym: float(v) for ym, v in kk.groupby("_ym")["_u"].sum().items()},
        "rows_by_month": {ym: int(v) for ym, v in kk.groupby("_ym").size().items()},
        "units_by_region_year": {r: {y: float(v) for y, v in g.groupby("_y")["_u"].sum().items()} for r, g in kk.groupby("_reg")},
        "units_by_family_year": {f: {y: float(v) for y, v in g.groupby("_y")["_u"].sum().items()} for f, g in kk.groupby(norm_label(kk["Product_Family"]))},
        "units_by_channel_year": {c: {y: float(v) for y, v in g.groupby("_y")["_u"].sum().items()} for c, g in kk.groupby("_chan")},
    }
    return out


# ---------------------------------------------------------------- other files
def sec_test(test, test_t):
    key = test_t.groupby(["_ym", "_sku", "_reg"]).size()
    return {
        "date_formats": fmt_report(test, "Date"),
        "date_range": [test_t["_ym"].min(), test_t["_ym"].max()],
        "distinct_date_sku_region": int(key.size),
        "keys_with_more_than_one_row": int((key > 1).sum()),
        "rows_per_month": {ym: int(v) for ym, v in test_t.groupby("_ym").size().items()},
        "skus": int(test_t["_sku"].nunique()),
        "raw_sku_pattern_fail": int((~test["SKU_ID"].astype(str).str.match(r"^[A-Z]{3}-\d{3}$")).sum()),
        "rows_by_region": top(test["Region"], 12),
        "rows_by_channel": top(test["Sales_Channel"], 12),
    }


def sec_macro(mac):
    m = add_month(mac.copy())
    cols = [c for c in mac.columns if c not in ("Date", "Year", "Month")]
    out = {
        "date_formats": fmt_report(mac, "Date"),
        "date_range": [m["_ym"].min(), m["_ym"].max()],
        "duplicate_months": top(m.loc[m["_ym"].duplicated(keep=False), "_ym"], 10),
        "unparsed_dates": m.loc[m["_ym"].isna(), "Date"].tolist()[:10],
    }
    have = set(m["_mi"].dropna().astype(int))
    want = set(range(ym_to_mi("2019-01"), ym_to_mi(FC_END) + 1))
    out["missing_months"] = [mi_to_ym(x) for x in sorted(want - have)]
    y = pd.to_numeric(m["Year"], errors="coerce")
    mo = pd.to_numeric(m["Month"], errors="coerce")
    ok = m["_ym"].notna()
    out["year_or_month_disagrees_with_date"] = m.loc[ok & ((y != m["_ym"].str[:4].astype(float)) | (mo != m["_ym"].str[5:7].astype(float))), ["Date", "Year", "Month"]].to_dict("records")[:10]
    m["_y"] = m["_ym"].str[:4]
    ind = {}
    for c in cols:
        raw = m[c].astype(str).str.strip()
        x = num(m[c])
        hist = x[m["_ym"] <= HIST_END]
        fut = x[m["_ym"] > HIST_END]
        ind[c] = {
            "blank_months": m.loc[raw == "", "_ym"].tolist(),
            "non_numeric": m.loc[(raw != "") & x.isna(), c].tolist()[:8],
            "median_by_year": {yy: round(float(v), 3) for yy, v in x.groupby(m["_y"]).median().items()},
            "min_max_by_year": {yy: [round(float(g.min()), 3), round(float(g.max()), 3)] for yy, g in x.groupby(m["_y"]) if g.notna().any()},
            "typical_monthly_move_history": round(float(hist.diff().abs().median()), 4),
            "typical_monthly_move_forecast_window": round(float(fut.diff().abs().median()), 4) if fut.notna().sum() > 2 else None,
            "blank_in_forecast_window": int((fut.isna()).sum()),
            "biggest_single_month_jumps": {m.loc[i, "_ym"]: round(float(x.diff()[i]), 3) for i in x.diff().abs().sort_values(ascending=False).index[:4] if pd.notna(x.diff()[i])},
        }
    out["indicators"] = ind
    return out


def sec_master(ms):
    x = ms.copy()
    x["_sku"] = norm_sku(x["SKU_ID"])
    x["_launch"] = x["Launch_Date"].map(to_month)
    x["_eol"] = x["EOL_Date"].map(to_month)
    rep = x["Replaces_SKU"].astype(str).str.strip()
    st = x["Lifecycle_Status"].astype(str).str.strip()
    has_eol = x["_eol"].notna()
    out = {
        "distinct_skus": int(x["_sku"].nunique()),
        "duplicate_sku_rows": x[x["_sku"].duplicated(keep=False)][list(ms.columns)].to_dict("records")[:6],
        "raw_sku_pattern_fail": top(x.loc[~x["SKU_ID"].astype(str).str.match(r"^[A-Z]{3}-\d{3}$"), "SKU_ID"], 10),
        "launch_date_formats": fmt_report(ms, "Launch_Date"),
        "eol_date_formats": fmt_report(ms, "EOL_Date"),
        "by_family": top(x["Product_Family"], 12),
        "by_business_unit": top(x["Business_Unit"], 12),
        "family_to_business_unit_pairs": top(x["Product_Family"] + " -> " + x["Business_Unit"], 15),
        "by_powertrain": top(x["Powertrain_Application"], 8),
        "by_status": top(st, 8),
        "by_size_class": top(x["Size_Class"], 12),
        "powertrain_by_family": {f: top(g["Powertrain_Application"], 5) for f, g in x.groupby("Product_Family")},
        "launch_by_year": dict(sorted(top(x["_launch"].str[:4], 40).items())),
        "eol_by_year": dict(sorted(top(x.loc[has_eol, "_eol"].str[:4], 40).items())),
        "status_vs_eol": top(st + " | eol " + np.where(has_eol, np.where(x["_eol"] <= HIST_END, "past", "future"), "none"), 12),
        "status_vs_launch": top(st + " | launch " + np.where(x["_launch"].isna(), "none", np.where(x["_launch"] <= HIST_END, "past", "future")), 12),
        "eol_in_forecast_window": int((has_eol & (x["_eol"] >= FC_START) & (x["_eol"] <= FC_END)).sum()),
        "launch_in_forecast_window": int((x["_launch"] >= FC_START).sum()),
        "launch_in_last_24_months_of_history": int(((x["_launch"] > "2024-10") & (x["_launch"] <= HIST_END)).sum()),
        "eol_before_launch": int((has_eol & (x["_eol"] < x["_launch"])).sum()),
        "replaces_filled": int((rep != "").sum()),
    }
    r = x[rep != ""].copy()
    if len(r):
        r["_pred"] = norm_sku(r["Replaces_SKU"])
        pred = x.drop_duplicates("_sku").set_index("_sku")
        r["_pred_eol"] = r["_pred"].map(pred["_eol"])
        r["_pred_status"] = r["_pred"].map(pred["Lifecycle_Status"])
        gap = r["_launch"].map(ym_to_mi) - r["_pred_eol"].map(ym_to_mi)
        out["replacements"] = {
            "predecessor_missing_from_master": int((~r["_pred"].isin(pred.index)).sum()),
            "predecessor_status": top(r["_pred_status"], 8),
            "predecessor_has_no_eol": int(r["_pred_eol"].isna().sum()),
            "successor_launch_minus_predecessor_eol_months": top(gap.dropna().astype(int), 12),
            "same_family_prefix": int((r["_sku"].str[:3] == r["_pred"].str[:3]).sum()),
            "successor_launch_by_year": dict(sorted(top(r["_launch"].str[:4], 20).items())),
            "successor_status": top(r["Lifecycle_Status"], 8),
            "predecessors_replaced_more_than_once": int((r["_pred"].value_counts() > 1).sum()),
            "examples": r[list(ms.columns)].head(5).to_dict("records"),
        }
    return out


def sec_events(ev):
    e = ev.copy()
    e["_s"] = e["Start_Date"].map(to_month)
    e["_e"] = e["End_Date"].map(to_month)
    return {
        "start_date_formats": fmt_report(ev, "Start_Date"),
        "end_date_formats": fmt_report(ev, "End_Date"),
        "by_type": top(e["Event_Type"], 20),
        "by_scope_type": top(e["Scope_Type"], 10),
        "scope_values": top(e["Scope_Value"], 40),
        "events_starting_in_forecast_window": int((e["_s"] >= FC_START).sum()),
        "events_overlapping_forecast_window": int(((e["_s"] <= FC_END) & (e["_e"].fillna("9999-12") >= FC_START)).sum()),
        "open_ended": int((ev["End_Date"].astype(str).str.strip() == "").sum()),
        "duplicate_event_ids": top(e.loc[e["Event_ID"].duplicated(keep=False), "Event_ID"], 10),
        "all_events": ev.to_dict("records"),
    }


def sec_stockouts(so, k):
    s = add_month(so.copy())
    s["_sku"] = norm_sku(s["SKU_ID"])
    s["_reg"] = norm_label(s["Region"])
    for c in ("Requested_Units", "Carried_In_Units", "Shipped_Units", "Backordered_Units", "Lost_Units", "Fill_Rate_Pct", "Stockout_Days"):
        s["_" + c] = num(s[c])
    req, car, shp, bo, lost = (s["_Requested_Units"], s["_Carried_In_Units"], s["_Shipped_Units"], s["_Backordered_Units"], s["_Lost_Units"])
    key = s.groupby(["_mi", "_sku", "_reg"]).size()
    ident = (req + car - shp - bo - lost)
    fill = 100 * shp / (req + car)
    out = {
        "date_formats": fmt_report(so, "Date"),
        "date_range": [s["_ym"].min(), s["_ym"].max()],
        "keys_with_more_than_one_row": int((key > 1).sum()),
        "rows_by_year": dict(sorted(top(s["_ym"].str[:4], 12).items())),
        "rows_by_reason": top(s["Reason"], 15),
        "rows_by_family_prefix": top(s["_sku"].str[:3], 10),
        "rows_by_region": top(s["Region"], 10),
        "reason_by_year": {y: top(g["Reason"], 6) for y, g in s.groupby(s["_ym"].str[:4])},
        "electrical_rows_2021_03_to_2022_09": int(((s["_sku"].str[:3] == "ELA") & (s["_ym"] >= "2021-03") & (s["_ym"] <= "2022-09")).sum()),
        "rows_with_zero_requested": int((req == 0).sum()),
        "rows_with_zero_requested_and_zero_carried": int(((req == 0) & (car == 0)).sum()),
        "identity_lost_equals_req_plus_carried_minus_shipped_minus_backordered_fails": int((ident.abs() > 0.5).sum()),
        "identity_error_values": top(ident[ident.abs() > 0.5].round().astype(int), 10),
        "fill_rate_differs_from_shipped_over_available_by_5pts": int(((fill - s["_Fill_Rate_Pct"]).abs() > 5).sum()),
        "shipped_exceeds_requested_plus_carried": int((shp > req + car).sum()),
        "share_of_requested_lost": round(float(lost.sum() / req.sum()), 4),
        "share_of_requested_backordered": round(float(bo.sum() / req.sum()), 4),
        "blank_cells": {c: int((so[c].astype(str).str.strip() == "").sum()) for c in so.columns if (so[c].astype(str).str.strip() == "").any()},
    }
    idx = s.set_index(["_sku", "_reg", "_mi"])
    nxt = pd.MultiIndex.from_arrays([s["_sku"], s["_reg"], s["_mi"] + 1])
    listed_next = nxt.isin(idx.index)
    car_next = pd.Series(idx["_Carried_In_Units"].groupby(level=[0, 1, 2]).first().reindex(nxt).to_numpy(), index=s.index)
    hasbo = bo > 0
    out["backorder_chain"] = {
        "rows_with_backorder": int(hasbo.sum()),
        "next_month_also_listed": int((hasbo & listed_next).sum()),
        "of_which_carried_in_equals_backordered": int((hasbo & listed_next & (car_next == bo)).sum()),
        "next_month_not_listed": int((hasbo & ~listed_next).sum()),
        "carried_in_positive_but_previous_month_not_listed": int(((car > 0) & ~pd.MultiIndex.from_arrays([s["_sku"], s["_reg"], s["_mi"] - 1]).isin(idx.index)).sum()),
    }
    if k is not None:
        tr = k.set_index(["_sku", "_reg", "_mi"])["_u"]
        tr = tr[~tr.index.duplicated()]
        cur = pd.MultiIndex.from_arrays([s["_sku"], s["_reg"], s["_mi"]])
        u = pd.Series(tr.reindex(cur).to_numpy(), index=s.index)
        found = u.notna()
        d = (u - shp)[found]
        out["versus_train"] = {
            "stockout_rows_with_a_train_row": int(found.sum()),
            "stockout_rows_without_a_train_row_or_blank_units": int((~found).sum()),
            "train_units_equal_shipped": int((d == 0).sum()),
            "train_units_equal_requested": int(((u == req) & found & (req != shp)).sum()),
            "train_units_equal_requested_plus_carried": int(((u == req + car) & found & (req + car != shp)).sum()),
            "train_units_minus_shipped (top non-zero)": top(d[d != 0].round().astype(int), 15),
            "ratio_train_units_over_shipped (top, non-equal)": top((u / shp)[found & (d != 0) & (shp > 0)].map(lambda v: float(f"{v:.3g}")), 12),
        }
        un = pd.Series(tr.reindex(nxt).to_numpy(), index=s.index)
        med = k[k["_u"] > 0].groupby(["_sku", "_reg"])["_u"].median()
        mnext = pd.Series(med.reindex(pd.MultiIndex.from_arrays([s["_sku"], s["_reg"]])).to_numpy(), index=s.index)
        m = hasbo & ~listed_next & un.notna() & (un > 0)
        out["month_after_unlisted"] = {
            "cases_with_positive_train_units_next_month": int(m.sum()),
            "median_of_next_month_units_over_series_median": round(float((un / mnext)[m].median()), 3) if m.any() else None,
            "median_of_(next_month_units_minus_backordered)_over_series_median": round(float(((un - bo) / mnext)[m].median()), 3) if m.any() else None,
            "cases_where_next_month_units_below_backordered": int((m & (un < bo)).sum()),
            "cases_where_next_month_train_units_are_zero": int((hasbo & ~listed_next & (un == 0)).sum()),
        }
    return out


# ---------------------------------------------------------------- main
def jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (pd.Timestamp,)):
        return str(o)
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)


def clean_keys(o):
    if isinstance(o, dict):
        return {str(k): clean_keys(v) for k, v in o.items()}
    if isinstance(o, list):
        return [clean_keys(v) for v in o]
    if isinstance(o, float) and (np.isnan(o) or np.isinf(o)):
        return None
    return o


def run(data_dir: Path, out_dir: Path) -> dict:
    rep: dict = {"files": {}}
    dfs = {}
    for key in FILES:
        p = locate(data_dir, key)
        if p is None:
            rep["files"][key] = {"ERROR": f"not found in {data_dir}"}
            continue
        try:
            dfs[key] = read_csv(p)
            rep["files"][key] = {"path": p.name, "bytes": p.stat().st_size, **basic(dfs[key])}
        except Exception as e:
            rep["files"][key] = {"ERROR": f"{type(e).__name__}: {e}"}

    def section(group, name, fn, *args):
        try:
            rep.setdefault(group, {})[name] = fn(*args)
        except Exception as e:
            rep.setdefault(group, {})[name] = {"ERROR": f"{type(e).__name__}: {e}", "where": traceback.format_exc(limit=2).splitlines()[-3:]}
        print(f"  done {group}.{name}", flush=True)

    test_t = None
    if "test" in dfs:
        try:
            test_t = prep_sales(dfs["test"], with_values=False)
            section("test", "structure", sec_test, dfs["test"], test_t)
            section("test", "labels", label_values, dfs["test"], ["Product_Family", "Business_Unit", "Sales_Channel", "Region", "Customer_Name"])
        except Exception as e:
            rep["test"] = {"ERROR": f"{type(e).__name__}: {e}"}

    k = None
    if "train" in dfs:
        t = prep_sales(dfs["train"], with_values=True)
        section("train", "record_id", sec_record_id, t)
        section("train", "dates", sec_dates, t)
        section("train", "labels", label_values, dfs["train"], ["Product_Family", "Business_Unit", "Sales_Channel", "Region", "Customer_Name"])
        section("train", "sku", sec_sku, t)
        section("train", "values", sec_values, t)
        section("train", "units_x_price_vs_revenue", sec_reconcile, t)
        section("train", "price_rule", sec_price, t)
        section("train", "load_timestamp", sec_load, t)
        d = dedupe_record_id(t)
        section("train", "date_sku_region_key", sec_keys, d)
        k = one_per_key(d)
        section("train", "grid_and_missing_rows", sec_grid, k, test_t)
        section("train", "record_id_gaps", sec_idgaps, k)
        section("train", "zeros_and_order_cycles", sec_cycles, k)
        section("train", "customers", sec_customers, k, test_t)
        if "master" in dfs:
            section("train", "lifecycle_vs_master", sec_lifecycle, k, test_t, dfs["master"])
        section("train", "outliers", sec_outliers, k)
        section("train", "totals", sec_totals, k)

    if "macro" in dfs:
        section("macro", "checks", sec_macro, dfs["macro"])
    if "master" in dfs:
        section("master", "checks", sec_master, dfs["master"])
    if "events" in dfs:
        section("events", "checks", sec_events, dfs["events"])
    if "stockouts" in dfs:
        section("stockouts", "checks", sec_stockouts, dfs["stockouts"], k)
    if "sample" in dfs:
        section("sample", "head", lambda s: s.head(5).to_dict("records"), dfs["sample"])

    out_dir.mkdir(parents=True, exist_ok=True)
    rep = clean_keys(json.loads(json.dumps(rep, default=jsonable)))
    (out_dir / "profile.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    return rep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/raw", help="folder holding the 7 CSV files")
    ap.add_argument("--out", default="outputs", help="folder for profile.json")
    a = ap.parse_args()
    data_dir, out_dir = Path(a.data), Path(a.out)
    if not data_dir.is_dir():
        sys.exit(f"Data folder not found: {data_dir.resolve()}")
    print(f"Profiling {data_dir.resolve()}")
    rep = run(data_dir, out_dir)
    errors = [f"{g}.{n}" for g, v in rep.items() if isinstance(v, dict) for n, s in v.items() if isinstance(s, dict) and "ERROR" in s]
    print(f"\nWrote {(out_dir / 'profile.json').resolve()}")
    for key, v in rep["files"].items():
        print(f"  {key:10s} {v.get('rows', v.get('ERROR'))}")
    if errors:
        print("Sections that failed (the rest is still valid): " + ", ".join(errors))


if __name__ == "__main__":
    main()
