"""Synthetic Celeris-shaped data with the error families found in profiling, plus the planted truth."""
from pathlib import Path

import numpy as np
import pandas as pd

CUST = ["Vantara Auto", "Helios Auto Parts", "Orion Driveline", "Quantum Drive Systems", "Atlas Mideast Components"]
REG = {"North America": ["NA", "N. America", "NORTH AMERICA", "North America "], "Europe": ["EU", "europe", "Europe "],
       "Asia Pacific": ["APAC", "Asia-Pacific"], "India": ["INDIA", "India "], "Latin America": ["LATAM", "LatAm", "Latin-America"],
       "Middle East & Africa": ["MEA", "ME&A", "Middle East and Africa"]}
CHAN = {"Direct OEM": ["OEM Direct", "Direct-OEM", "DIRECT OEM"], "Tier-1 Distributor": ["T1 Distributor", "Tier 1 Distributor"],
        "Aftermarket": ["After-market", "AfterMarket"], "Export": ["EXPORT", "Export "]}
FAMS = {"BSS": ("Brake & Safety Systems", "Safety & Compliance"), "ELA": ("Electrical Assemblies", "Electronics & Controls"), "HYD": ("Hydraulic Systems", "Fluid Control Group")}
RISE = {2019: 0, 2020: .02, 2021: .025, 2022: .05, 2023: .09, 2024: .045, 2025: .037, 2026: .037}
COLS = "Record_ID Date Year Month Product_Family Business_Unit SKU_ID SKU_Description Customer_Name Sales_Channel Region Units_Sold Unit_Price_USD Revenue_USD Load_Timestamp".split()


def make(out: Path, n_sku: int = 14, seed: int = 3):
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)
    months = pd.period_range("2019-01", "2026-10", freq="M")
    rows, truth, master, test, stock = [], [], [], [], []
    rid, levels = 0, {}
    for pre, (fam, bu) in FAMS.items():
        for i in range(1, n_sku + 1):
            sku = f"{pre}-{i:03d}"
            launch = "2024-07" if i == 6 else "2027-03" if i == 13 else "2014-05" if i % 7 else "2021-04"
            eol = "2024-09" if i == 5 else "2027-05" if i == 4 else ""
            status = "Discontinued" if i == 5 else "EOL Announced" if i == 4 else "Planned Launch" if i == 13 else "Active"
            master.append([sku, fam, bu, f"Standard 25 mm Part {i}", "Standard 25", "Universal", launch, eol, f"{pre}-005" if i == 6 else f"{pre}-004" if i == 13 else "", status])
            price = {2019: round(rng.uniform(200, 1500), 2)}
            for y in range(2020, 2027):
                price[y] = round(price[y - 1] * (1 + RISE[y] + rng.uniform(-.004, .004)), 2)
            for reg in list(REG)[: 4 + i % 3]:
                cyc, lvl, pend = [1, 1, 1, 2, 3][i % 5], rng.uniform(15, 140), 0
                if i == 5:
                    levels[(pre, reg)] = lvl
                if i == 6:
                    cyc, lvl = 1, levels.get((pre, reg), lvl)                  # the successor inherits its predecessor's stream
                phase, cust, chan = rng.integers(0, cyc), CUST[4] if reg.startswith("Middle") else CUST[i % 4], list(CHAN)[i % 4]
                for k, m in enumerate(months):
                    ym = str(m)
                    if ym < launch or (eol and ym > eol) or (reg.startswith("Middle") and ym < "2022-01"):
                        continue
                    rid += 1
                    u = int(max(1, rng.normal(lvl, lvl * .12))) if k % cyc == phase else 0
                    if i in (5, 6) and "2024-07" <= ym <= "2024-09":               # hand-over months: one stream, shared
                        share = {"2024-07": 0.3, "2024-08": 0.6, "2024-09": 0.9}[ym]
                        u = int(u * (share if i == 6 else 1 - share))
                    if i == 8 and reg == "North America" and ym >= "2024-01":
                        u = 0                                                       # a customer who stops ordering
                    fam_tag = "none"
                    if u and rng.random() < .004:
                        u, fam_tag = u * 6, "bulk_order"
                    p = round(price[m.year] * (1.06 if "2022-07" <= ym <= "2022-12" else 1), 2)
                    demand, short = u, False
                    shortage = pre == "ELA" and "2021-03" <= ym <= "2022-09"
                    if u and rng.random() < (.5 if shortage else .03):  # listed stockout: train shows what shipped
                        shp, bo, short = int(u * .6), int(u * .15), True
                        stock.append([ym, sku, reg, u, pend, shp, bo, u + pend - shp - bo, round(100 * shp / (u + pend), 1), 12, "Semiconductor allocation" if shortage else "Logistics delay"])
                        u, pend = shp, bo
                    elif u and shortage:                                # stockout the file does not list
                        u, pend, short = int(u * .6) + pend, 0, True
                    else:
                        u, pend = u + pend, 0                           # last month's backorder ships now
                    if rng.random() < .006:                           # transaction never migrated
                        truth.append([ym, sku, reg, u, "lost_row", rid, demand])
                        continue
                    rec = dict(zip(COLS, [f"CEL-{rid:07d}", ym, m.year, m.month, fam, bu, sku, f"Standard 25 mm Part {i}", cust, chan, reg,
                                          str(u), p if u else 0.0, round(u * p, 2), f"{(m + 1).year}-{(m + 1).month:02d}-01 01:{k % 60:02d}:00"]))
                    r = rng.random()
                    if u and fam_tag == "none":
                        if r < .012: rec["Units_Sold"], fam_tag = "", "blank_units"
                        elif r < .016: rec["Units_Sold"], rec["Revenue_USD"], fam_tag = "", "", "blank_units_and_revenue"
                        elif r < .020: rec["Units_Sold"], rec["Revenue_USD"], fam_tag = str(-u), -rec["Revenue_USD"], "sign"
                        elif r < .024: rec["Units_Sold"], fam_tag = (f"{u * 100:,}" if rng.random() < .5 else str(u * 100)), "x100"
                        elif r < .027: rec["Units_Sold"], fam_tag = str(u * 10), "x10"
                        elif r < .045: rec["Units_Sold"], fam_tag = str(round(u + rng.choice([-1, 1]) * rng.uniform(.05, .45), 2)), "noise"
                        elif r < .049: rec["Unit_Price_USD"], rec["Revenue_USD"], fam_tag = round(p * 100, 2), round(u * p * 100, 2), "price_x100_rev_follows"
                        elif r < .052: rec["Unit_Price_USD"], fam_tag = round(p * 10, 2), "price_x10"
                        elif r < .056: rec["Unit_Price_USD"], rec["Revenue_USD"], fam_tag = round(p * .89, 2), round(u * round(p * .89, 2), 2), "price_089"
                        elif r < .064: rec["Units_Sold"], rec["Unit_Price_USD"], rec["Revenue_USD"], fam_tag = str(int(u / 10 + .5)), round(p * 10, 2), round(int(u / 10 + .5) * round(p * 10, 2), 2), "pack"
                        elif r < .072: rec["Revenue_USD"], fam_tag = round(u * p * 10, 2), "revenue_x10"
                        elif r < .076: rec["Unit_Price_USD"], rec["Revenue_USD"], fam_tag = 0.0, 0.0, "price_lost"
                        elif r < .079: rec["Revenue_USD"], fam_tag = round(u * p * 1.02, 2), "revenue_off"
                    else:
                        if r < .02: rec["Units_Sold"], fam_tag = "", "blank_zero"
                        elif r < .03: rec["Units_Sold"], fam_tag = "-", "dash"
                    lab = rng.random()
                    if lab < .010: rec["Region"] = rng.choice(REG[reg])
                    elif lab < .013: rec["Region"] = ""
                    elif lab < .020: rec["SKU_ID"] = rng.choice([sku.lower(), sku.replace("-", ""), sku.replace("-", "_"), " " + sku, f"{pre}-{i}"])
                    elif lab < .026: rec["Sales_Channel"] = rng.choice(CHAN[chan])
                    elif lab < .034: rec["Customer_Name"] = rng.choice([cust + " Inc.", cust.upper(), cust.replace(" ", "  ", 1), cust[:3] + cust[4:], cust.replace(" ", "", 1)])
                    elif lab < .050: rec["Date"] = rng.choice([f"{m.year}/{m.month:02d}", f"{m.month:02d}/{m.year}", f"{m.month:02d}-{m.year}", m.strftime("%b %Y"), m.strftime("%b-%Y"), f"{ym}-01"])
                    elif lab < .052: rec["Month"] = m.month % 12 + 1
                    elif lab < .053 and m.year == 2026: rec["Date"] = f"2062-{m.month:02d}"
                    elif lab < .058: rec["Product_Family"] = ""
                    elif lab < .062: rec["SKU_Description"] = ""
                    rows.append(rec)
                    truth.append([ym, sku, reg, u, fam_tag + ("|blank_region" if rec["Region"] == "" else "") + ("|short" if short else ""), rid, demand])
                    if rng.random() < .012: rows.append(dict(rec))                        # same row loaded twice
                    elif rng.random() < .004:                                              # earlier load, different quantity
                        old = dict(rec); old["Units_Sold"] = str(u + 7); old["Revenue_USD"] = round((u + 7) * p, 2) if u else 0.0
                        old["Load_Timestamp"] = rec["Load_Timestamp"]; rec["Load_Timestamp"] = rec["Load_Timestamp"][:8] + "11" + rec["Load_Timestamp"][10:]
                        rows.append(old)
                if eol != "2024-09":
                    for m in pd.period_range(max("2026-11", launch), "2028-05", freq="M"):
                        test.append([str(m), m.year, m.month, fam, bu, sku, f"Standard 25 mm Part {i}", cust, chan, reg])
    pd.DataFrame(rows)[COLS].sample(frac=1, random_state=1).to_csv(out / "train.csv", index=False)
    pd.DataFrame(test, columns=COLS[1:11]).to_csv(out / "test.csv", index=False)
    pd.DataFrame(master, columns="SKU_ID Product_Family Business_Unit SKU_Description Size_Class Powertrain_Application Launch_Date EOL_Date Replaces_SKU Lifecycle_Status".split()).to_csv(out / "sku_master.csv", index=False)
    pd.DataFrame(stock, columns="Date SKU_ID Region Requested_Units Carried_In_Units Shipped_Units Backordered_Units Lost_Units Fill_Rate_Pct Stockout_Days Reason".split()).to_csv(out / "inventory_stockouts.csv", index=False)
    pd.DataFrame(truth, columns=["Date", "SKU_ID", "Region", "true_units", "planted", "id", "true_demand"]).to_csv(out / "truth.csv", index=False)
    allm = pd.period_range("2019-01", "2028-05", freq="M")
    pmi = (50 + np.cumsum(rng.normal(0, .5, len(allm)))).round(1)
    auto = np.round(3 + np.cumsum(rng.normal(0, .6, len(allm))), 1)
    mac = pd.DataFrame({"Date": allm.astype(str), "Year": allm.year, "Month": allm.month, "ISM_Manufacturing_PMI": pmi, "Auto_Production_YoY_Pct": auto}).astype(object)
    mac_truth = mac.copy()
    mac.loc[allm.year == 2019, "Auto_Production_YoY_Pct"] = [round(v / 100, 3) for v in auto[allm.year == 2019]]
    mac.loc[52, "ISM_Manufacturing_PMI"] = round(pmi[52] / 10, 2)
    mac.loc[30, "ISM_Manufacturing_PMI"] = ""
    extra = mac.iloc[[41]].copy(); extra["ISM_Manufacturing_PMI"] = pmi[41] + 9
    pd.concat([mac.iloc[:42], extra, mac.iloc[42:]]).to_csv(out / "macro_indicators.csv", index=False)
    mac_truth.to_csv(out / "macro_truth.csv", index=False)
    pd.DataFrame([["EV-001", "2019-01", "2019-01", "Global", "All", "Price Change", "Annual list-price increase of about 2.0% effective 1 January"],
                  ["EV-008", "2020-01-25", "2020-02-03", "Region", "Asia Pacific", "Holiday", "Lunar New Year holiday period"],
                  ["EV-052", "2025-09", "", "Customer", "Helios Auto Parts | India", "Customer Event", "Permanent capacity increase"],
                  ["EV-062", "2027-07", "2027-08", "Customer", "Orion Driveline | North America", "Customer Event", "Planned retooling shutdown"]],
                 columns="Event_ID Start_Date End_Date Scope_Type Scope_Value Event_Type Description".split()).to_csv(out / "events_calendar.csv", index=False)


if __name__ == "__main__":
    make(Path("tests/fixture"))
