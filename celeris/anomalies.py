"""Stage 4: the anomaly register. One row per flagged point: what it is, why we think so, what was done.

Errors come from the cleaning log. Supply limits come from the ledger. Demand events are found by comparing
each order month with the series' own rolling median, then explained from the events calendar where possible."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from . import normalize as N
from .ledger import detect_cycle

COLS = ["Date", "SKU_ID", "Region", "Type", "Subtype", "Reason", "Action", "Grade", "Before", "After"]
VALUE_FIELDS = ("Units_Sold", "Unit_Price_USD", "Revenue_USD")
ACTION = {"Proven": "Fixed", "Confirmed": "Fixed", "Inferred": "Estimated", "Unknown": "Left unknown"}


def _rows(df, **kw) -> pd.DataFrame:
    out = pd.DataFrame({"Date": df["Date"].to_numpy(), "SKU_ID": df["SKU_ID"].to_numpy(), "Region": df["Region"].to_numpy()})
    for c in COLS[3:]:
        v = kw.get(c, "")
        out[c] = v.to_numpy() if isinstance(v, pd.Series) else v
    return out


def build_register(ledger: pd.DataFrame, issues: pd.DataFrame, events: pd.DataFrame, event_months: pd.DataFrame, master: pd.DataFrame, checks: dict):
    L = ledger.copy()
    parts = []

    # 1 errors that changed a value
    if len(issues):
        keep = issues[issues["field"].isin(VALUE_FIELDS) | issues["issue"].isin(["date_year_typo", "region_blank_recovered"])]
        e = keep.merge(L[["Record_ID", "Date", "SKU_ID", "Region"]], on="Record_ID")
        parts.append(_rows(e, Type="Data error", Subtype=e["issue"], Reason=e["evidence"], Action=e["grade"].map(ACTION), Grade=e["grade"], Before=e["raw"], After=e["clean"]))
    lost = L[L["Row_Status"] == "lost_row"]
    migr = (lost["Region"] == "Latin America") & lost["Date"].between("2023-03", "2023-05")
    parts.append(_rows(lost, Type="Data error", Subtype="lost_row", Grade="Confirmed", Action="Estimated for display, not used for training", After=lost["Demand"],
                       Reason=pd.Series(np.where(migr, "Record_ID gap during the Latin America ERP migration (EV-033)", "Record_ID gap: the transaction is missing from the extract"), index=lost.index)))

    # 2 supply limits
    s = L[L["Demand_Source"] == "stockouts_file"]
    parts.append(_rows(s, Type="Supply limit", Subtype=s["Stockout_Reason"], Grade="Confirmed", Action="Demand set to requested units", Before=s["Shipments"], After=s["Demand"],
                       Reason="Listed in inventory_stockouts.csv: shipped " + s["Shipments"].astype("Int64").astype(str) + " of " + s["Requested_Units"].astype("Int64").astype(str) + " requested"))
    s = L[L["Demand_Source"] == "unlisted_shortage_estimate"]
    parts.append(_rows(s, Type="Supply limit", Subtype="Semiconductor allocation (not listed)", Grade="Inferred", Action="Demand estimated from the month's fill rate", Before=s["Shipments"], After=s["Demand"],
                       Reason="Event EV-019 covers the family and month; shipments sit at the constrained level"))
    s = L[L["Demand_Source"] == "backorder_removed"]
    parts.append(_rows(s, Type="Supply limit", Subtype="Backorder shipped late", Grade="Confirmed", Action="Last month's backorder removed from this month's demand", Before=s["Shipments"], After=s["Demand"],
                       Reason="Previous month lists " + s["Backorder_In"].astype("Int64").astype(str) + " backordered units"))
    s = L[L["Demand_Source"] == "backorder_unclear"]
    parts.append(_rows(s, Type="Supply limit", Subtype="Backorder larger than shipments", Grade="Unknown", Action="Left as shipped", Before=s["Shipments"], After=s["Demand"],
                       Reason="Previous month's backorder exceeds this month's shipments"))

    # 3 unusual order months against the series' own rolling median
    use = L[L["Train_Use"]]
    W = use.pivot(index=["SKU_ID", "Region"], columns="_mi", values="Demand")
    pos = W.where(W > 0)
    usual = pos.T.rolling(13, center=True, min_periods=5).median().T
    ratio = (pos / usual).stack().rename("ratio").reset_index()
    f = ratio[(ratio["ratio"] >= C.ANOMALY["spike"]) | (ratio["ratio"] <= C.ANOMALY["dip"])].merge(
        L[["SKU_ID", "Region", "_mi", "Date", "Demand", "Customer_Name", "Sales_Channel", "Demand_Source"]], on=["SKU_ID", "Region", "_mi"])
    f = f[f["Demand_Source"].isin(["shipments", "backorder_removed"])].rename(columns={"_mi": "mi"}).reset_index(drop=True)
    em = event_months.assign(mi=event_months["Date"].map(N.ym_to_mi)).merge(events, on="Event_ID")
    def lookup(mask, key):
        return {(*key(r), r.mi): f"{r.Description} ({r.Event_ID})" for r in em[mask].itertuples()}
    disr = lookup((em["Event_Type"] == "Disruption") & (em["Scope_Type"] == "Region"), lambda r: (r.Scope_Value,))
    hol = lookup((em["Event_Type"] == "Holiday") & (em["Scope_Type"] == "Region"), lambda r: (r.Scope_Value,))
    cust = lookup((em["Scope_Type"] == "Customer") & ~em["Open_Ended"], lambda r: tuple(p.strip() for p in str(r.Scope_Value).split("|")))
    chan = lookup(em["Scope_Type"] == "Channel", lambda r: (r.Scope_Value,))
    ann = [int(r.Start_Day.year) + 1 for r in events[events["Event_Type"] == "Announcement"].itertuples()]
    pre = {y * 12 - 1: y for y in ann} | {y * 12 - 2: y for y in ann}
    post = {y * 12: y for y in ann} | {y * 12 + 1: y for y in ann}
    sub, why, act, grade = [], [], [], []
    for r in f.itertuples():
        up, mi = r.ratio >= C.ANOMALY["spike"], r.mi
        times = f"{r.ratio:.1f} times the series' usual order"
        if not up and (r.Region, mi) in disr:
            x = ("Disruption", disr[(r.Region, mi)], "Kept as real demand; before the model's training window", "Confirmed")
        elif (r.Customer_Name, r.Region, mi) in cust:
            x = ("Customer event", cust[(r.Customer_Name, r.Region, mi)], "Kept; customer-event feature in the model", "Confirmed")
        elif not up and (r.Sales_Channel, mi) in chan:
            x = ("Logistics disruption", chan[(r.Sales_Channel, mi)], "Kept as real demand", "Confirmed")
        elif up and mi in pre:
            x = ("Early buying before price rise", f"{times}, in the two months before the announced {pre[mi]} price rise", "Kept; price-rise features in the model", "Confirmed")
        elif not up and mi in post:
            x = ("Payback after early buying", f"{times}, in the two months after the announced {post[mi]} price rise", "Kept; price-rise features in the model", "Confirmed")
        elif not up and (r.Region, mi) in hol:
            x = ("Holiday", hol[(r.Region, mi)], "Kept; holiday feature in the model", "Confirmed")
        elif up:
            x = ("One-off order", f"{times}; units agree with revenue, so it is not a unit error", "Kept as real demand", "Inferred")
        else:
            x = ("Unexplained low month", f"{times}; no stockout listed and no calendar event", "Kept, flagged for review", "Unknown")
        sub.append(x[0]), why.append(x[1]), act.append(x[2]), grade.append(x[3])
    ev_rows = _rows(f, Type="Demand event", Subtype=pd.Series(sub), Reason=pd.Series(why), Action=pd.Series(act), Grade=pd.Series(grade), After=f["Demand"])
    ev_rows.loc[ev_rows["Subtype"] == "Unexplained low month", "Type"] = "Unexplained"
    parts.append(ev_rows)

    # 4 structural changes
    Ls = L.sort_values(["SKU_ID", "Region", "_mi"])
    same = (Ls["SKU_ID"] == Ls["SKU_ID"].shift()) & (Ls["Region"] == Ls["Region"].shift())
    sw = Ls[same & (Ls["Customer_Name"] != Ls["Customer_Name"].shift())]
    prev = Ls["Customer_Name"].shift()[sw.index]
    parts.append(_rows(sw, Type="Structural change", Subtype="Customer switch", Grade="Observed", Action="Kept; order size and cycle are taken from the most recent months",
                       Reason=prev + " -> " + sw["Customer_Name"]))
    ms = master.assign(SKU_ID=N.canon_sku(master["SKU_ID"])).drop_duplicates("SKU_ID").set_index("SKU_ID")
    eol = ms["EOL_Date"].map(lambda v: N.parse_month(v)[0])
    end, cyc, gone = N.ym_to_mi(C.HIST_END), [], []
    last_row = L.groupby(["SKU_ID", "Region"])["_mi"].max()
    for (sku, reg), g in use.groupby(["SKU_ID", "Region"]):
        mi, d = g["_mi"].to_numpy(), g["Demand"].to_numpy(dtype=float)
        if len(mi) >= 48:
            a, b = detect_cycle(mi[:24], d[:24]), detect_cycle(mi[-24:], d[-24:])
            if a[2] and b[2] and a[0] != b[0]:
                cyc.append((N.mi_to_ym(mi[-24]), sku, reg, f"Orders every {a[0]} month(s) in the first two years, every {b[0]} in the last two"))
        lr = int(last_row[(sku, reg)])
        if lr < end and not (pd.notna(eol.get(sku)) and lr >= eol.get(sku)):
            gone.append((N.mi_to_ym(lr + 1), sku, reg, f"No rows after {N.mi_to_ym(lr)} although the SKU has no end-of-life date by then"))
    lost, shift = [], []
    for (sku, reg), g in L.sort_values("_mi").groupby(["SKU_ID", "Region"]):
        mi, d = g["_mi"].to_numpy(), g["Demand"].to_numpy(dtype=float)
        seen = ~np.isnan(d)
        hit = np.where(seen & (d > 0))[0]
        if len(hit) >= C.LOST_ACCOUNT["min_orders"]:
            quiet = int((seen[hit[-1] + 1:]).sum())
            if quiet >= C.LOST_ACCOUNT["silent_months"] and mi[-1] >= end:
                lost.append((N.mi_to_ym(mi[hit[-1]] + 1), sku, reg, f"No order in the last {quiet} months, after {len(hit)} months with orders"))
        x = np.log(d[hit]) if len(hit) else np.array([])
        k = C.LEVEL_SHIFT["min_side"]
        if len(x) >= 2 * k:
            n = len(x)
            cs = np.cumsum(x)
            t = np.arange(k, n - k + 1)
            m1, m2 = cs[t - 1] / t, (cs[-1] - cs[t - 1]) / (n - t)
            j = int(np.abs(m2 - m1).argmax())
            sd = np.sqrt((x[:t[j]].var() * t[j] + x[t[j]:].var() * (n - t[j])) / n) + 1e-9
            z = abs(m2[j] - m1[j]) / (sd * np.sqrt(1 / t[j] + 1 / (n - t[j])))
            r = float(np.exp(m2[j] - m1[j]))
            if (r >= C.LEVEL_SHIFT["ratio"] or r <= 1 / C.LEVEL_SHIFT["ratio"]) and z >= C.LEVEL_SHIFT["strength"]:
                shift.append((N.mi_to_ym(mi[hit[t[j]]]), sku, reg, f"Usual order size moved from about {np.exp(m1[j]):,.0f} to about {np.exp(m2[j]):,.0f} units ({r:.2f} times)"))
    for rows, name, action in ((lost, "Lost account (customer stopped ordering)", "Flagged for the account manager; the forecast rule for silent series is decided by the backtest"),
                               (shift, "Level shift in order size", "Kept; order size is taken from the most recent months")):
        d = pd.DataFrame(rows, columns=["Date", "SKU_ID", "Region", "Reason"])
        parts.append(_rows(d, Type="Structural change", Subtype=name, Reason=d["Reason"], Action=action, Grade="Inferred"))
    for rows, name, action in ((cyc, "Ordering cycle change", "Kept; the cycle is read from the last 24 months"), (gone, "Series ended (lost account)", "Kept; the series is not in test.csv, so nothing is forecast")):
        d = pd.DataFrame(rows, columns=["Date", "SKU_ID", "Region", "Reason"])
        parts.append(_rows(d, Type="Structural change", Subtype=name, Reason=d["Reason"], Action=action, Grade="Inferred"))
    for r in em[(em["Scope_Type"] == "Customer") & em["Open_Ended"]].drop_duplicates("Event_ID").itertuples():
        c, rg = (p.strip() for p in str(r.Scope_Value).split("|"))
        hit = L[(L["Customer_Name"] == c) & (L["Region"] == rg) & (L["_mi"] == r.mi)]
        parts.append(_rows(hit, Type="Structural change", Subtype="Permanent level change", Reason=f"{r.Description} ({r.Event_ID})", Grade="Confirmed",
                           Action="Kept; order size is taken from the months after the change"))

    # 5 master data against transactions
    m = [(v[0], k, "", "Master data conflict", "Sales before launch date", f"First sale {v[0]}, sku_master launch {v[1]}", "Transactions used", "Confirmed", v[1], v[0])
         for k, v in checks.get("skus_selling_before_master_launch", {}).items()]
    m += [("", r["_sku"], "", "Master data conflict", "Wrong business unit", f"sku_master says {r['Business_Unit']}; every other SKU in {r['Product_Family']} and the transactions say otherwise",
           "Family's business unit used", "Proven", r["Business_Unit"], "") for r in checks.get("master_rows_with_wrong_business_unit", [])]
    parts.append(pd.DataFrame(m, columns=COLS))

    reg = pd.concat([p for p in parts if len(p)], ignore_index=True)[COLS]
    summary = {"rows": int(len(reg)), "by_type": reg["Type"].value_counts().to_dict(),
               "by_subtype": {t: g["Subtype"].value_counts().head(12).to_dict() for t, g in reg.groupby("Type")},
               "by_action": reg["Action"].value_counts().head(12).to_dict(), "order_months_checked": int(pos.notna().sum().sum()),
               "thresholds": C.ANOMALY}
    return reg, summary
