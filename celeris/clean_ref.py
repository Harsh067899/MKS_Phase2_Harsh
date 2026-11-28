"""Stage 2, reference files: macro indicators and the events calendar."""
from __future__ import annotations

import calendar
import re

import numpy as np
import pandas as pd

from . import config as C
from . import normalize as N


def clean_macro(mac: pd.DataFrame):
    notes = []
    cols = [c for c in mac.columns if c not in ("Date", "Year", "Month")]
    m = pd.DataFrame({"_mi": N.month_index(mac["Date"])[0]})
    for c in cols:
        m[c] = N.to_number(mac[c]).to_numpy()
    m = m.sort_values("_mi", kind="stable").reset_index(drop=True)

    def note(col, mi, issue, raw, clean, grade, why):
        notes.append({"file": "macro_indicators.csv", "field": col, "month": N.mi_to_ym(mi), "issue": issue,
                      "raw": None if pd.isna(raw) else float(raw), "clean": None if pd.isna(clean) else float(clean), "grade": grade, "evidence": why})

    # duplicate months: keep the row that sits closest to its neighbours
    scale = m[cols].std()
    drop = []
    for mi, g in m[m["_mi"].duplicated(keep=False)].groupby("_mi"):
        nb = m[(m["_mi"].isin([mi - 1, mi + 1]))][cols].mean()
        score = ((g[cols] - nb).abs() / scale).sum(axis=1) + g[cols].isna().sum(axis=1) * 10
        for i in g.index.difference([score.idxmin()]):
            drop.append(i)
            notes.append({"file": "macro_indicators.csv", "field": "row", "month": N.mi_to_ym(mi), "issue": "duplicate_month_dropped",
                          "raw": None, "clean": None, "grade": "Inferred", "evidence": "Two rows for one month; kept the one nearer the months either side"})
    m = m.drop(index=drop).reset_index(drop=True)

    for col, year, factor, limit in C.MACRO_YEAR_SCALE:
        yr = m["_mi"] // 12 == year
        if col in m and m.loc[yr, col].abs().max() < limit:
            for i in m.index[yr]:
                note(col, m.at[i, "_mi"], "unit_scale_year", m.at[i, col], m.at[i, col] * factor, "Confirmed",
                     f"All {year} values are fractions while later years are percentages; x{factor:g} joins the series smoothly")
            m.loc[yr, col] *= factor

    for col in cols:  # single-month decimal shifts
        x = m[col]
        for i in x.index[x.notna()]:
            nb = x.iloc[max(0, i - 3): i + 4].drop(index=i).dropna()
            if len(nb) < 4:
                continue
            med = nb.median()
            dev = max((nb - med).abs().median(), 0.01 * abs(med), 1e-9)
            if abs(x[i] - med) <= 10 * dev:
                continue
            for k in C.SCALE_FACTORS:
                if abs(x[i] * k - med) <= 3 * dev:
                    note(col, m.at[i, "_mi"], "decimal_shift", x[i], x[i] * k, "Inferred", "Value is a power of ten away from the months either side")
                    m.at[i, col] = x[i] * k
                    break

    for col in cols:
        gaps = m.index[m[col].isna()]
        filled = m[col].interpolate(limit_direction="both")
        for i in gaps:
            note(col, m.at[i, "_mi"], "blank_interpolated", np.nan, filled[i], "Inferred", "Blank cell; straight line between the months either side")
        m[col] = filled.round(4)

    out = m.assign(Date=m["_mi"].map(N.mi_to_ym)).drop(columns="_mi")
    return out[["Date"] + cols], notes


def clean_events(ev: pd.DataFrame):
    def day(v, last):
        v = str(v).strip()
        if not v:
            return pd.NaT
        if re.match(r"^\d{4}-\d{1,2}-\d{1,2}$", v):
            return pd.Timestamp(v)
        mi, _ = N.parse_month(v)
        if mi is None:
            return pd.to_datetime(v, errors="coerce")
        y, mo = mi // 12, mi % 12 + 1
        return pd.Timestamp(y, mo, calendar.monthrange(y, mo)[1] if last else 1)

    e = ev.copy()
    e["Start_Day"] = e["Start_Date"].map(lambda v: day(v, False))
    e["End_Day"] = e["End_Date"].map(lambda v: day(v, True))
    e["Open_Ended"] = e["End_Day"].isna()
    e["Pct"] = pd.to_numeric(e["Description"].str.extract(r"(\d+(?:\.\d+)?)\s*%")[0], errors="coerce")
    e["Known_In_Advance"] = e["Event_Type"].isin(["Holiday", "Price Change"]) | (e["Start_Day"] > pd.Period(C.HIST_END, "M").end_time)
    rows = []
    for r in e.itertuples():
        end = r.End_Day if pd.notna(r.End_Day) else pd.Period(C.FC_END, "M").end_time.normalize()
        for p in pd.period_range(r.Start_Day, end, freq="M"):
            a, b = max(r.Start_Day, p.start_time), min(end, p.end_time.normalize())
            rows.append({"Event_ID": r.Event_ID, "Date": str(p), "Days": (b - a).days + 1, "Share_Of_Month": round(((b - a).days + 1) / p.days_in_month, 4)})
    return e, pd.DataFrame(rows)
