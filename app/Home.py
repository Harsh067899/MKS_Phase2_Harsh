"""Celeris Demand Control Tower. One app, shared filters, reading only the files the pipeline wrote.

    streamlit run app/Home.py            (outputs folder: ./outputs, or set CELERIS_OUT)
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

OUT = Path(os.environ.get("CELERIS_OUT", "outputs"))
FC_START = pd.Timestamp("2026-11-01")
NAVY, ORANGE, GREY, TEAL, VIOLET = "#1f4e79", "#e8590c", "#9aa5b1", "#0f9d8a", "#7c3aed"
px.defaults.color_discrete_sequence = [NAVY, ORANGE, TEAL, VIOLET, "#d4a017", "#2563eb", "#be3144"]
st.set_page_config(page_title="Celeris Demand Control Tower", page_icon="🧭", layout="wide")
st.markdown("""<style>
@keyframes rise{from{opacity:0;transform:translateY(14px)}to{opacity:1;transform:none}}
@keyframes drift{0%{background-position:0% 50%}50%{background-position:100% 50%}100%{background-position:0% 50%}}
@keyframes glow{0%,100%{box-shadow:0 0 0 0 rgba(232,89,12,.35)}50%{box-shadow:0 0 0 9px rgba(232,89,12,0)}}
.stApp{background:radial-gradient(1200px 600px at 100% -10%,rgba(232,89,12,.10),transparent 60%),radial-gradient(1000px 600px at -10% 0%,rgba(37,99,235,.10),transparent 55%),#f4f7fc}
.block-container{padding-top:1.4rem;max-width:1500px}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#dfe9f7 0%,#eef3fb 45%,#fde7d6 100%);border-right:1px solid rgba(31,78,121,.15)}
h1,h2,h3{letter-spacing:-.01em}
h2{background:linear-gradient(90deg,#1f4e79,#7c3aed 55%,#e8590c);-webkit-background-clip:text;background-clip:text;color:transparent;display:inline-block}
[data-testid="stMetric"]{background:#fff;border:1px solid rgba(31,78,121,.12);border-top:4px solid #1f4e79;border-radius:14px;padding:14px 16px;box-shadow:0 6px 18px rgba(20,33,61,.06);animation:rise .55s ease both;transition:transform .18s ease,box-shadow .18s ease}
[data-testid="stMetric"]:hover{transform:translateY(-3px);box-shadow:0 12px 26px rgba(20,33,61,.12)}
[data-testid="stHorizontalBlock"]>div:nth-child(2) [data-testid="stMetric"]{border-top-color:#e8590c;animation-delay:.06s}
[data-testid="stHorizontalBlock"]>div:nth-child(3) [data-testid="stMetric"]{border-top-color:#0f9d8a;animation-delay:.12s}
[data-testid="stHorizontalBlock"]>div:nth-child(4) [data-testid="stMetric"]{border-top-color:#7c3aed;animation-delay:.18s}
[data-testid="stHorizontalBlock"]>div:nth-child(5) [data-testid="stMetric"]{border-top-color:#d4a017;animation-delay:.24s}
[data-testid="stMetricValue"]{font-size:1.55rem;font-weight:700}
[data-testid="stPlotlyChart"],[data-testid="stDataFrame"]{background:#fff;border-radius:14px;padding:6px;box-shadow:0 6px 18px rgba(20,33,61,.05);animation:rise .6s ease both}
.stTabs [data-baseweb="tab"]{border-radius:999px;padding:6px 16px;margin-right:6px;background:rgba(31,78,121,.07);transition:all .18s ease}
.stTabs [aria-selected="true"]{background:linear-gradient(90deg,#1f4e79,#7c3aed);color:#fff !important}
.stTabs [aria-selected="true"] p{color:#fff !important}
.stTabs [data-baseweb="tab-highlight"],.stTabs [data-baseweb="tab-border"]{display:none}
.hero{background:linear-gradient(115deg,#0f2742,#1f4e79,#7c3aed,#e8590c);background-size:260% 260%;animation:drift 14s ease infinite,rise .6s ease both;color:#fff;border-radius:20px;padding:28px 32px;margin-bottom:16px;box-shadow:0 14px 34px rgba(31,78,121,.28)}
.hero h1{color:#fff;margin:0;font-size:2.1rem}.hero p{margin:.45rem 0 0;opacity:.94;font-size:1.03rem;max-width:64rem}
.card{border:1px solid rgba(31,78,121,.12);border-left:5px solid #7c3aed;border-radius:14px;padding:15px 17px;margin-bottom:12px;background:#fff;box-shadow:0 6px 18px rgba(20,33,61,.05);animation:rise .6s ease both;transition:transform .18s ease,box-shadow .18s ease}
.card:hover{transform:translateY(-3px);box-shadow:0 12px 26px rgba(20,33,61,.12)}
.card .n{font-size:1.45rem;font-weight:800;line-height:1.25;background:linear-gradient(90deg,#e8590c,#d4a017);-webkit-background-clip:text;background-clip:text;color:transparent}
.card .t{font-weight:650;margin-bottom:2px;color:#14213d}.card .d{opacity:.8;font-size:.9rem;margin-top:4px}.card .e{opacity:.5;font-size:.76rem;margin-top:6px}
.step{border-left:4px solid #e8590c;padding:8px 0 8px 14px;margin:0 0 12px;background:linear-gradient(90deg,rgba(232,89,12,.07),transparent 70%);border-radius:0 10px 10px 0;animation:rise .6s ease both}
.step b{color:#1f4e79}
.who{background:linear-gradient(90deg,rgba(124,58,237,.10),rgba(232,89,12,.08));border-radius:12px;padding:10px 14px;margin-bottom:12px;font-size:.93rem;animation:rise .5s ease both}
.say{background:#fff;border-radius:16px;padding:18px 20px;border:1px solid rgba(31,78,121,.12);box-shadow:0 8px 22px rgba(20,33,61,.07);font-size:1.02rem;line-height:1.6;animation:rise .6s ease both}
.say .big{font-size:2rem;font-weight:800;background:linear-gradient(90deg,#1f4e79,#7c3aed);-webkit-background-clip:text;background-clip:text;color:transparent}
.pill{display:inline-block;border-radius:999px;padding:2px 10px;margin:2px 4px 2px 0;font-size:.85rem;font-weight:600}
.up{background:rgba(15,157,138,.14);color:#0b7a6b}.down{background:rgba(190,49,68,.12);color:#a3283a}.dot{display:inline-block;width:10px;height:10px;border-radius:50%;background:#e8590c;margin-right:8px;animation:glow 1.8s infinite}
</style>""", unsafe_allow_html=True)


def _read_table(stem: str, keep_default_na: bool = True, low_memory: bool = True) -> pd.DataFrame:
    pq = OUT / f"{stem}.parquet"
    if pq.exists():
        df = pd.read_parquet(pq)
        if not keep_default_na:
            obj = df.select_dtypes(include=["object", "string"]).columns
            if len(obj):
                df[obj] = df[obj].fillna("")
        return df
    return pd.read_csv(OUT / f"{stem}.csv", keep_default_na=keep_default_na, low_memory=low_memory)


@st.cache_data(show_spinner="Loading pipeline outputs")
def load():
    d = {}
    L = _read_table("demand_ledger", low_memory=False)
    L["Month"] = pd.to_datetime(L["Date"] + "-01")
    L["Demand_Revenue"] = L["Demand"] * L["List_Price_USD"]
    F = _read_table("forecast")
    F["Month"] = pd.to_datetime(F["Date"] + "-01")
    ev = _read_table("clean_events")
    rise = ev[(ev["Event_Type"] == "Price Change") & ev["Description"].str.contains("Annual", case=False)].assign(y=lambda x: pd.to_datetime(x["Start_Day"]).dt.year).set_index("y")["Pct"]
    last_price = L[L["List_Price_USD"] > 0].sort_values("Month").groupby("SKU_ID")["List_Price_USD"].last()
    f27 = 1 + rise.get(2027, 0) / 100
    F["Price"] = F["SKU_ID"].map(last_price) * F["Month"].dt.year.map({2026: 1.0, 2027: f27, 2028: f27 * (1 + rise.get(2028, 0) / 100)})
    F["Revenue"] = F["P50"] * F["Price"]
    d["ledger"], d["forecast"] = L, F
    d["register"] = _read_table("anomaly_register", keep_default_na=False)
    d["profile"] = _read_table("series_profile")
    d["master"] = _read_table("sku_master", keep_default_na=False)
    d["issues"] = _read_table("issues", keep_default_na=False)
    d["report"] = json.loads((OUT / "run_report.json").read_text(encoding="utf-8"))
    d["dq"] = json.loads((OUT / "dq_report.json").read_text(encoding="utf-8"))
    d["insights"] = json.loads((OUT / "insights.json").read_text(encoding="utf-8")) if (OUT / "insights.json").exists() else {"findings": [], "value_at_stake": {}}
    d["leadlag"] = _read_table("lead_lag") if ((OUT / "lead_lag.parquet").exists() or (OUT / "lead_lag.csv").exists()) else pd.DataFrame()
    d["features"] = _read_table("forecast_features") if ((OUT / "forecast_features.parquet").exists() or (OUT / "forecast_features.csv").exists()) else pd.DataFrame()
    return d


@st.cache_resource
def booster():
    import lightgbm as lgb
    return lgb.Booster(model_file=str(OUT / "model_p50.txt"))


if not (OUT / "run_report.json").exists():
    st.error(f"No pipeline outputs in {OUT.resolve()}. Run:  python run.py --data <raw folder> --out {OUT}")
    st.stop()
D = load()
L, F, REG, REP, INS = D["ledger"], D["forecast"], D["register"], D["report"], D["insights"]
BT = REP.get("model", {}).get("backtest")
ORIGINS = [k for k in BT if k[:2] == "20"] if BT else []

# ------------------------------------------------------------------ navigation and shared filters
st.sidebar.markdown("### 🧭 Celeris Control Tower")
SECTION = st.sidebar.radio("Go to", ["Start here", "Executive overview", "What happened", "What will happen", "Why this forecast", "Decisions", "Download"])
st.sidebar.markdown("---")
st.sidebar.markdown("**Filters** (apply everywhere)")
fam = st.sidebar.multiselect("Family", sorted(L["Product_Family"].dropna().unique()))
reg = st.sidebar.multiselect("Region", sorted(L["Region"].unique()))
chan = st.sidebar.multiselect("Channel", sorted(L["Sales_Channel"].dropna().unique()))
cust = st.sidebar.multiselect("Customer", sorted(L["Customer_Name"].dropna().unique()))
skus = sorted(set(L.loc[L["Product_Family"].isin(fam) if fam else slice(None), "SKU_ID"]) | set(F.loc[F["Product_Family"].isin(fam) if fam else slice(None), "SKU_ID"]))
sku = st.sidebar.selectbox("SKU", ["All"] + skus)


def pick(df):
    m = pd.Series(True, index=df.index)
    for col, sel in (("Product_Family", fam), ("Region", reg), ("Sales_Channel", chan), ("Customer_Name", cust)):
        if sel and col in df:
            m &= df[col].isin(sel)
    if sku != "All":
        m &= df["SKU_ID"] == sku
    return df[m]


Ls, Fs = pick(L), pick(F)
n_hist, n_fc = Ls.groupby(["SKU_ID", "Region"]).ngroups, Fs.groupby(["SKU_ID", "Region"]).ngroups
one = n_hist == 1 or (n_hist == 0 and n_fc == 1)
st.sidebar.caption(f"{n_hist:,} series in history · {n_fc:,} in the forecast")


def show(fig, key, height=360, **layout):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=34, b=10), legend=dict(orientation="h", y=-0.16), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", transition_duration=450, **layout)
    st.plotly_chart(fig, use_container_width=True, key=key)


def who(text):
    st.markdown(f'<div class="who">{text}</div>', unsafe_allow_html=True)


def total_error():
    """Largest error on monthly totals seen in the backtests; the shared part of the range when series are added up."""
    return max((BT[o]["monthly_totals_wape"]["model_median"] for o in ORIGINS), default=0.10) if BT else 0.10


def with_range(fc, by):
    """P10, P50 and P90 for any selection. One series: the model's own range. Several series: each series' range
    combined as if they miss independently, plus the shared error seen on totals in the backtests."""
    shared = 0.0 if fc.groupby(["SKU_ID", "Region"]).ngroups <= 1 else total_error()
    g = fc.assign(_up=(fc["P90"] - fc["P50_raw"]).clip(lower=0) ** 2, _dn=(fc["P50_raw"] - fc["P10"]).clip(lower=0) ** 2)
    g = g.groupby(by).agg(P50=("P50", "sum"), _up=("_up", "sum"), _dn=("_dn", "sum"), Revenue=("Revenue", "sum")) if by else g.assign(_k=0).groupby("_k").agg(P50=("P50", "sum"), _up=("_up", "sum"), _dn=("_dn", "sum"), Revenue=("Revenue", "sum"))
    g["P90"] = g["P50"] + np.sqrt(g["_up"] + (shared * g["P50"]) ** 2)
    g["P10"] = (g["P50"] - np.sqrt(g["_dn"] + (shared * g["P50"]) ** 2)).clip(lower=0)
    return g


RANGE_NOTE = ("P50 is the forecast; P10 and P90 are the low and high ends of the likely range. For one SKU-region they are the model's own. "
              "For totals, each series' range is combined as if series miss independently, plus the largest error on monthly totals seen in the backtests.")


def timeline(hist, fc, value="units", band=True):
    h = hist.groupby("Month").agg(Demand=("Demand", "sum"), Shipments=("Shipments", "sum"), Revenue=("Demand_Revenue", "sum"))
    f = with_range(fc, "Month") if len(fc) else pd.DataFrame(columns=["P50", "P10", "P90", "Revenue"])
    fig = go.Figure()
    if value == "units":
        fig.add_scatter(x=h.index, y=h["Shipments"], name="Shipments (recorded)", line=dict(color=GREY, width=1))
        fig.add_scatter(x=h.index, y=h["Demand"], name="Demand (rebuilt)", line=dict(color=NAVY, width=2.4), fill="tozeroy", fillcolor="rgba(37,99,235,0.08)")
        if band and len(f):
            fig.add_scatter(x=list(f.index) + list(f.index[::-1]), y=list(f["P90"]) + list(f["P10"][::-1]), fill="toself", fillcolor="rgba(232,89,12,0.20)", line=dict(width=0), name="Likely range (P10 to P90)", hoverinfo="skip")
            fig.add_scatter(x=f.index, y=f["P90"], name="P90 (high)", line=dict(color=ORANGE, width=1, dash="dot"))
            fig.add_scatter(x=f.index, y=f["P10"], name="P10 (low)", line=dict(color=ORANGE, width=1, dash="dot"))
        fig.add_scatter(x=f.index, y=f["P50"], name="Forecast (P50)", line=dict(color=ORANGE, width=2.4, dash="dash"))
    else:
        fig.add_scatter(x=h.index, y=h["Revenue"], name="Demand × list price", line=dict(color=NAVY, width=2.2))
        fig.add_scatter(x=f.index, y=f["Revenue"], name="Forecast × planned list price", line=dict(color=ORANGE, width=2.4, dash="dash"))
    fig.add_vrect(x0=FC_START, x1=FC_START + pd.DateOffset(months=19), fillcolor="rgba(214,96,26,0.05)", line_width=0)
    fig.add_vline(x=FC_START, line_dash="dot", line_color="#555")
    fig.add_annotation(x=FC_START, y=1.07, yref="paper", text="forecast starts", showarrow=False, font=dict(size=11))
    fig.update_layout(yaxis_title="Units" if value == "units" else "USD", hovermode="x unified")
    return fig


def avg_table(key):
    rows = {}
    for o in ORIGINS:
        src = BT[o]["methods"]["model_median"]["by_horizon"] if key == "horizon" else BT[o].get(key, {})
        for name, v in src.items():
            if v:
                rows.setdefault(name, []).append(v)
    return pd.DataFrame({n: {"WAPE": np.mean([x["wape"] for x in v]), "Bias": np.mean([x["bias"] for x in v])} for n, v in rows.items()}).T


def card(col, f):
    col.markdown(f'<div class="card"><div class="t">{f["title"]}</div><div class="n">{f["value"].replace(" 1 months", " 1 month").replace("_", " ")}</div><div class="d">{f["detail"]}</div><div class="e">Source: {f["evidence"]}</div></div>', unsafe_allow_html=True)


# ================================================================== START HERE
if SECTION == "Start here":
    ck = REP["clean"]["checks"]
    st.markdown('<div class="hero"><h1>Celeris Demand Control Tower</h1><p>Celeris knew what it shipped, not what customers wanted. This tool rebuilds demand from a messy ERP extract, '
                'forecasts the next 19 months for every SKU and region, and shows planners where to look, how far to trust each number, and what it means in units and dollars.</p></div>', unsafe_allow_html=True)
    c = st.columns(4)
    c[0].metric("Forecast, Nov 2026 to May 2028", f"{F['P50'].sum():,.0f} units")
    c[1].metric("Forecast revenue at planned prices", f"${F['Revenue'].sum() / 1e6:,.0f}M")
    c[2].metric("Cleaning vs independent answer key", f"{ck['answer_key_units_equal_shipped'] / max(ck['answer_key_stockout_rows_matched'], 1):.1%}")
    if BT:
        c[3].metric("Model error vs best benchmark", f"{BT['average_wape']['model_median']:.3f}", f"{BT['average_wape']['model_median'] / min(BT['average_wape']['cycle_baseline'], BT['average_wape']['seasonal_naive']) - 1:+.1%} WAPE", delta_color="inverse")
    left, right = st.columns([5, 4])
    with left:
        st.subheader("The story in six steps")
        led = REP["ledger"]
        steps = [("1 · The problem", "Sales history records shipments. In stockout months that is less than customers asked for, and the extract also carries duplicates, unit errors and lost rows."),
                 ("2 · Clean with evidence", f"{ck['rows_in']:,} raw rows became {ck['rows_out']:,}, one per Date-SKU-Region. Every fix is logged with a grade; {ck['rows_by_grade'].get('Unknown', 0):,} values we could not prove are left missing."),
                 ("3 · Rebuild demand", f"{led['listed_stockout_months']:,} listed stockout months take requested units; {led.get('unlisted_shortage_months_estimated', 0):,} unlisted shortage months are estimated; {led['backorder_removed_from_next_month']:,} late backorders are not counted twice."),
                 ("4 · Forecast and check", (f"A cycle baseline plus one model across all series, tested 19 months ahead from {len(ORIGINS)} past dates without seeing the future. WAPE {BT['average_wape']['model_median']:.3f} against {BT['average_wape']['cycle_baseline']:.3f} for the baseline." if BT else "A cycle-aware baseline, backtested 19 months ahead.")),
                 ("5 · Explain", "Open <b>Why this forecast</b>: pick any SKU, region and month and see, in words and in a chart, what the model started from and what pushed the number up or down."),
                 ("6 · Decide", "A worklist of forecasts that need attention, a cover planner that prices the safety margin, and a what-if view that re-runs the model live.")]
        for t, d in steps:
            st.markdown(f'<div class="step"><b>{t}</b><br>{d}</div>', unsafe_allow_html=True)
        show(timeline(L, F, "units"), "story_timeline", 330)
    with right:
        st.subheader("What we did differently")
        diff = [f for f in INS["findings"] if any(k in f["title"] for k in ("answer key", "Record_ID", "Shipments understate", "benchmarks"))]
        for f in diff:
            card(st, f)
        st.markdown('<div class="card"><div class="t">Every number can be traced</div><div class="n">grade + receipt</div><div class="d">Each correction carries an evidence grade. Each forecast carries a receipt whose parts add up to it exactly. See Data health and Forecast & accuracy.</div></div>', unsafe_allow_html=True)
    st.subheader("Key findings")
    rest = [f for f in INS["findings"] if f not in diff]
    cols = st.columns(3)
    for i, f in enumerate(rest):
        card(cols[i % 3], f)
    st.caption("All figures on this page are read from run_report.json and insights.json, written by the last pipeline run.")

# ================================================================== EXECUTIVE OVERVIEW
elif SECTION == "Executive overview":
    st.header("Executive overview")
    who("<b>For managers.</b> Units and revenue from history into the forecast on one timeline, the mix, and the headline for the next 19 months. Use the filters on the left to narrow it.")
    prev = Ls[Ls["Month"] > Ls["Month"].max() - pd.DateOffset(months=19)]["Demand"].sum() if len(Ls) else 0
    tot = Fs["P50"].sum()
    c = st.columns(4)
    c[0].metric("Forecast, next 19 months (units)", f"{tot:,.0f}", f"{(tot / prev - 1):+.1%} vs the last 19 months" if prev else None)
    c[1].metric("Forecast revenue at planned list prices", f"${Fs['Revenue'].sum() / 1e6:,.1f}M")
    c[2].metric("Demand, last 12 months (units)", f"{Ls[Ls['Month'] > Ls['Month'].max() - pd.DateOffset(months=12)]['Demand'].sum():,.0f}" if len(Ls) else "0")
    c[3].metric("Series forecast", f"{n_fc:,}")
    show(timeline(Ls, Fs, "units"), "exec_units")
    show(timeline(Ls, Fs, "revenue"), "exec_rev", 300)
    st.caption(RANGE_NOTE + " Forecast revenue uses the 2026 list price with the calendar's planned rises for 2027 and 2028. That is an assumption, not a price forecast.")
    cols = st.columns(3)
    for col, by in zip(cols, ("Product_Family", "Region", "Sales_Channel")):
        h = Ls[Ls["Month"] > Ls["Month"].max() - pd.DateOffset(months=12)].groupby(by)["Demand"].sum().rename("Last 12 months") if len(Ls) else pd.Series(dtype=float, name="Last 12 months")
        f = Fs[Fs["Month"] < FC_START + pd.DateOffset(months=12)].groupby(by)["P50"].sum().rename("Next 12 months")
        mix = pd.concat([h, f], axis=1).fillna(0).reset_index().melt(by, var_name="Period", value_name="Units")
        with col:
            show(px.bar(mix, x="Units", y=by, color="Period", barmode="group", orientation="h", title=f"Mix by {by.replace('_', ' ').lower()}"), f"mix_{by}", 320, yaxis_title=None)

# ================================================================== WHAT HAPPENED (training-data dashboard)
elif SECTION == "What happened":
    st.header("What happened · cleaned history, Jan 2019 to Oct 2026")
    t = st.tabs(["Data health", "Demand explorer", "Anomaly monitor", "Stockouts & lost sales", "Demand drivers"])
    with t[0]:
        who("<b>For anyone who has to trust the numbers.</b> What was wrong in the extract, how many rows it touched, and the proof behind each fix.")
        ck = REP["clean"]["checks"]
        c = st.columns(5)
        c[0].metric("Raw rows", f"{ck['rows_in']:,}")
        c[1].metric("Clean rows", f"{ck['rows_out']:,}", f"{ck['lost_rows_added']:,} lost rows located")
        c[2].metric("One row per Date-SKU-Region", "Yes" if ck["key_unique"] else "No")
        c[3].metric("Quarantined", f"{ck['quarantined']:,}")
        c[4].metric("Match with Shipped_Units", f"{ck['answer_key_units_equal_shipped'] / max(ck['answer_key_stockout_rows_matched'], 1):.2%}", "before that file is used", delta_color="off")
        iss = pd.DataFrame(D["dq"]["issues_by_type"]).rename(columns={"file": "File", "field": "Field", "issue": "Issue", "grade": "Grade", "rows": "Rows", "evidence": "Evidence"})
        mac = pd.DataFrame(D["dq"].get("macro_fixes", []))
        if len(mac):
            iss = pd.concat([iss, mac.groupby(["file", "field", "issue", "grade", "evidence"]).size().rename("Rows").reset_index().rename(columns={"file": "File", "field": "Field", "issue": "Issue", "grade": "Grade", "evidence": "Evidence"})], ignore_index=True)
        a, b = st.columns([3, 2])
        a.subheader("Issues by type and file")
        a.dataframe(iss.sort_values("Rows", ascending=False)[["File", "Field", "Issue", "Grade", "Rows", "Evidence"]], use_container_width=True, hide_index=True, height=400)
        with b:
            st.subheader("Rows by evidence grade")
            g = pd.Series(ck["rows_by_grade"]).rename("Rows").rename_axis("Grade").reset_index()
            show(px.bar(g, x="Grade", y="Rows", log_y=True, text="Rows"), "grades", 250)
            st.caption("Proven: a business rule settles it. Confirmed: a second field or file agrees. Inferred: statistical judgement. Unknown: left missing.")
            st.dataframe(pd.DataFrame(REP["ledger"]["units_by_year"]).T.rename(columns={"shipments": "Clean shipments", "demand": "Rebuilt demand"}).style.format("{:,.0f}"), use_container_width=True, height=240)
        ba = REP["clean"]["checks"].get("before_after")
        if ba:
            st.subheader("Before and after cleaning")
            t_ba = pd.DataFrame(ba, index=["Raw extract", "After cleaning"]).T
            st.dataframe(t_ba.style.format("{:,.0f}"), use_container_width=True)
            st.caption("Raw figures are read straight from train.csv with no fixes. The largest single quantity and the total fall because unit errors of 10 and 100 times are corrected; totals also exclude duplicate rows.")
        st.subheader("Data detective: see the fix on real rows")
        I = D["issues"]
        if len(I):
            kind = st.selectbox("Error type", list(I["issue"].value_counts().index))
            ex = I[I["issue"] == kind]
            st.markdown(f"**{len(ex):,} rows** · grade **{ex['grade'].iloc[0]}** · {ex['evidence'].iloc[0]}")
            keys = L[["Record_ID", "Date", "SKU_ID", "Region"]].drop_duplicates("Record_ID")
            st.dataframe(ex.head(200).merge(keys, how="left", on="Record_ID")[["Record_ID", "csv_line", "Date", "SKU_ID", "Region", "field", "raw", "clean"]]
                         .rename(columns={"csv_line": "Line in train.csv", "field": "Field", "raw": "Raw value", "clean": "Clean value"}), use_container_width=True, hide_index=True, height=260)
    with t[1]:
        who("<b>For planners.</b> Drill from family to SKU to region to customer with the filters. See seasonality, months with no order and where the product is in its life.")
        if len(Ls) == 0:
            st.info("No history for this selection.")
        else:
            level = "Product_Family" if not fam and sku == "All" else "SKU_ID" if sku == "All" else "Region" if not one else "Customer_Name"
            st.subheader({"Product_Family": "By family", "SKU_ID": "By SKU", "Region": "By region", "Customer_Name": "By customer"}[level])
            tb = Ls.groupby(level).agg(Demand=("Demand", "sum"), Shipments=("Shipments", "sum"), Months=("Date", "nunique"), Zero_months=("Demand", lambda s: int((s == 0).sum())), First=("Date", "min"), Last=("Date", "max")).sort_values("Demand", ascending=False)
            st.dataframe(tb.style.format({"Demand": "{:,.0f}", "Shipments": "{:,.0f}"}), use_container_width=True, height=250)
            a, b = st.columns([3, 2])
            with a:
                show(timeline(Ls, Fs.iloc[0:0], "units", band=False), "explorer_line")
            with b:
                sea = Ls.assign(m=Ls["Month"].dt.month).groupby("m")["Demand"].mean()
                show(px.bar(x=sea.index, y=sea / sea.mean(), labels={"x": "Calendar month", "y": "Index (1 = average)"}, title="Seasonality"), "explorer_season")
            mm = D["master"][D["master"]["SKU_ID"].isin(Ls["SKU_ID"].unique())]
            st.markdown("**Lifecycle of the SKUs in this selection:** " + " · ".join(f"{k}: {v}" for k, v in mm["Lifecycle_Status"].value_counts().items())
                        + f" · launched since 2024: {int((mm['Launch_Date'] >= '2024-01').sum())} · with an end-of-life date: {int((mm['EOL_Date'] != '').sum())}")
            moving = mm[(mm["Lifecycle_Status"] != "Active") | (mm["Launch_Date"] >= "2024-01") | (mm["Replaces_SKU"] != "")]
            if len(moving) and not one:
                st.dataframe(moving[["SKU_ID", "SKU_Description", "Lifecycle_Status", "Launch_Date", "EOL_Date", "Replaces_SKU"]].sort_values("Launch_Date", ascending=False).head(60), use_container_width=True, hide_index=True, height=210)
            c = st.columns(4)
            c[0].metric("Months with no order", f"{(Ls['Demand'] == 0).mean():.1%}")
            if one:
                k = Ls.iloc[0]
                p = D["profile"][(D["profile"]["SKU_ID"] == k["SKU_ID"]) & (D["profile"]["Region"] == k["Region"])]
                m = D["master"][D["master"]["SKU_ID"] == k["SKU_ID"]]
                if len(p):
                    c[1].metric("Ordering cycle", f"every {int(p['Period'].iloc[0])} month(s)" if p["Regular"].iloc[0] else "irregular")
                    c[2].metric("Demand type", str(p["Demand_Class"].iloc[0]))
                if len(m):
                    c[3].metric("Lifecycle", m["Lifecycle_Status"].iloc[0], f"launched {m['Launch_Date'].iloc[0]}" + (f", EOL {m['EOL_Date'].iloc[0]}" if m["EOL_Date"].iloc[0] else ""), delta_color="off")
    with t[2]:
        who("<b>For planners and analysts.</b> Every flagged point with its type, the reason, and what was done. Errors are fixed; real events are kept and explained.")
        R = pick(REG.merge(L[["SKU_ID", "Region", "Product_Family", "Sales_Channel", "Customer_Name"]].drop_duplicates(["SKU_ID", "Region"]), how="left", on=["SKU_ID", "Region"]))
        types = st.multiselect("Type", sorted(REG["Type"].unique()), default=[x for x in sorted(REG["Type"].unique()) if x != "Data error"])
        R = R[R["Type"].isin(types)]
        c = st.columns(max(len(types), 1))
        for col, x in zip(c, types):
            col.metric(x, f"{int((R['Type'] == x).sum()):,}")
        h = Ls.groupby("Month")["Demand"].sum()
        fig = go.Figure().add_scatter(x=h.index, y=h, name="Demand", line=dict(color=NAVY))
        dated = R[R["Date"] != ""].assign(Month=lambda x: pd.to_datetime(x["Date"] + "-01"))
        if one and len(dated):
            pts = dated.merge(h.rename("y").reset_index(), on="Month")
            for x, g in pts.groupby("Type"):
                fig.add_scatter(x=g["Month"], y=g["y"], mode="markers", name=x, marker=dict(size=11, symbol="diamond", line=dict(width=1, color="#fff")), text=g["Subtype"] + ": " + g["Reason"], hovertemplate="%{x|%b %Y}<br>%{text}<extra></extra>")
        elif len(dated):
            cnt = dated.groupby(["Month", "Type"]).size().rename("n").reset_index()
            for x, g in cnt.groupby("Type"):
                fig.add_bar(x=g["Month"], y=g["n"], name=f"{x} (count)", yaxis="y2", opacity=0.55)
            fig.update_layout(yaxis2=dict(overlaying="y", side="right", title="Flagged points", showgrid=False), barmode="stack")
        show(fig, "anomaly_chart", 380)
        if not one:
            st.caption("Select one SKU and region to see each flagged point on its own series.")
        st.dataframe(R[["Date", "SKU_ID", "Region", "Type", "Subtype", "Reason", "Action", "Grade", "Before", "After"]].head(2000), use_container_width=True, hide_index=True, height=340)
    with t[3]:
        who("<b>For supply chain and finance.</b> What stockouts cost. Lost units were never shipped; delayed units shipped a month late. The two are kept apart.")
        s = Ls[Ls["Demand_Source"].isin(["stockouts_file", "unlisted_shortage_estimate"])].copy()
        s["Lost (listed)"], s["Delayed (listed)"] = s["Lost_Units"].fillna(0), s["Backordered_Units"].fillna(0)
        s["Unmet (estimate, unlisted)"] = (s["Demand"] - s["Shipments"]).where(s["Demand_Source"] == "unlisted_shortage_estimate", 0)
        c = st.columns(4)
        c[0].metric("Lost units (listed)", f"{s['Lost (listed)'].sum():,.0f}")
        c[1].metric("Lost sales at list price", f"${(s['Lost (listed)'] * s['List_Price_USD']).sum() / 1e6:,.1f}M")
        c[2].metric("Delayed units, shipped next month", f"{s['Delayed (listed)'].sum():,.0f}")
        c[3].metric("Unmet demand, unlisted months", f"{s['Unmet (estimate, unlisted)'].sum():,.0f}", "estimate", delta_color="off")
        y = s.assign(Year=s["Month"].dt.year).groupby("Year")[["Lost (listed)", "Delayed (listed)", "Unmet (estimate, unlisted)"]].sum().reset_index().melt("Year", var_name="Kind", value_name="Units")
        a, b = st.columns(2)
        with a:
            show(px.bar(y, x="Year", y="Units", color="Kind", title="Units by year"), "lost_year", 340)
        with b:
            by = s[s["Demand_Source"] == "stockouts_file"].groupby("Stockout_Reason")["Lost (listed)"].sum().sort_values().reset_index()
            show(px.bar(by, x="Lost (listed)", y="Stockout_Reason", orientation="h", title="Lost units by reason", labels={"Lost (listed)": "Lost units", "Stockout_Reason": ""}), "lost_reason", 340)
        st.caption("Lost and delayed units are as recorded in inventory_stockouts.csv. The unlisted figure is estimated from each month's fill rate and cannot be split into lost and delayed.")
    with t[4]:
        who("<b>For analysts.</b> Which economic indicator moves ahead of which family, and by how many months. A link counts only if it holds in both halves of the history.")
        ll = D["leadlag"]
        if len(ll) == 0:
            st.info("Run the pipeline again to produce lead_lag.csv.")
        else:
            z = ll.pivot(index="Product_Family", columns="Indicator", values="Correlation")
            lagt = ll.pivot(index="Product_Family", columns="Indicator", values="Lag_Months").reindex_like(z)
            stab = ll.pivot(index="Product_Family", columns="Indicator", values="Stable").reindex_like(z)
            text = [[f"{z.iat[i, j]:+.2f}<br>lag {int(lagt.iat[i, j])}{' ✓' if stab.iat[i, j] else ''}" for j in range(z.shape[1])] for i in range(z.shape[0])]
            fig = go.Figure(go.Heatmap(z=z.to_numpy(), x=[c.replace("_", " ") for c in z.columns], y=list(z.index), text=text, texttemplate="%{text}", colorscale="RdBu", zmid=0, zmin=-1, zmax=1, colorbar=dict(title="Correlation")))
            show(fig, "leadlag", 470)
            st.caption(f"Each cell: strongest correlation between the family's year-on-year demand growth and the indicator 0 to 12 months earlier, with that lag. ✓ marks the {int(ll['Stable'].sum())} of {len(ll)} pairs "
                       "that keep the same sign and at least 0.4 in both halves of the history. Middle East & Africa is left out because it opened in 2022. With this many pairs tested, some pass by chance: treat ticks as leads to check.")
            st.dataframe(ll.sort_values("Correlation", key=abs, ascending=False), use_container_width=True, hide_index=True, height=260)

# ================================================================== WHAT WILL HAPPEN (prediction dashboard)
elif SECTION == "What will happen":
    st.header("What will happen · forecast, Nov 2026 to May 2028")
    t = st.tabs(["Forecast & accuracy", "Lifecycle"])
    with t[0]:
        who("<b>For planners.</b> The forecast continuing the history, how accurate this method has been when replayed on the past, and a receipt for any single number.")
        if len(Fs):
            tot = with_range(Fs, None).iloc[0]
            c = st.columns(3)
            c[0].metric("P10 · low end, 19 months", f"{tot['P10']:,.0f} units")
            c[1].metric("P50 · forecast, 19 months", f"{tot['P50']:,.0f} units")
            c[2].metric("P90 · high end, 19 months", f"{tot['P90']:,.0f} units")
        show(timeline(Ls, Fs, "units"), "fc_timeline")
        st.caption(RANGE_NOTE)
        if BT:
            st.subheader("Replayed on the past: 19 months ahead from " + ", ".join(ORIGINS))
            a, b = st.columns([3, 2])
            comp = pd.DataFrame({"WAPE": BT["average_wape"], "Bias": BT["average_bias"]}).rename(index={"cycle_baseline": "Cycle baseline", "seasonal_naive": "Seasonal naive", "model_median": "Trained model (used)", "model_mean": "Trained model, mean variant", "croston_sba": "Croston-SBA", "tsb": "TSB"})
            with a:
                show(px.bar(comp.reset_index(), x="WAPE", y="index", orientation="h", text_auto=".3f", title="Error by method (lower is better)", labels={"index": ""}), "methods", 260)
            rc = BT["range_calibration"]
            b.metric("P10 to P90 holds", f"{rc['coverage_after'][rc['checked_on']]:.0%} of actual values", f"target 80% · {rc['coverage_before'][rc['checked_on']]:.0%} before widening ×{rc['widening_factor']}", delta_color="off")
            tw = [BT[o]["monthly_totals_wape"]["model_median"] for o in ORIGINS]
            b.metric("Error on monthly totals", f"{min(tw):.0%} to {max(tw):.0%}", "single rows are noisier than totals", delta_color="off")
            st.caption("WAPE is total error divided by total demand. Truth is the rebuilt demand. Each replay is trained only on months up to its origin; a test alters the later months and confirms the forecasts do not change.")
            if "irregular_series_only" in BT[ORIGINS[0]]:
                irr = avg_table("irregular_series_only").rename(index={"model_median": "Trained model", "cycle_baseline": "Cycle baseline", "croston_sba": "Croston-SBA", "tsb": "TSB"})
                h = REP["model"]["forecast"].get("hierarchy", {})
                i1, i2 = st.columns(2)
                i1.markdown("**Irregular buyers only (intermittent and lumpy series)**")
                i1.dataframe(irr.style.format("{:.3f}"), use_container_width=True)
                if h:
                    i2.markdown("**Forecasts add up across the hierarchy**")
                    i2.dataframe(pd.DataFrame({"Units, 19 months": {"Sum of 7 families": sum(h["by_family"].values()), "Sum of 6 regions": sum(h["by_region"].values()), "Sum of all rows": h["total"]}}).style.format("{:,.0f}"), use_container_width=True)
                    i2.caption("Every total is the sum of the same SKU-region forecasts, so family, region and company figures always agree." if h["adds_up"] else "Totals do not agree; check the run report.")
            x = st.columns(3)
            for col, key, title in zip(x, ("model_median_by_family", "model_median_by_region", "horizon"), ("By family", "By region", "By months ahead")):
                col.markdown(f"**{title}**")
                col.dataframe(avg_table(key).style.format("{:.3f}"), use_container_width=True)
        if one and len(Fs):
            st.subheader("Why this number: forecast receipt")
            month = st.selectbox("Forecast month", list(Fs["Date"]))
            r = Fs[Fs["Date"] == month].iloc[0]
            parts = ["Model offset", "Order pattern", "Demand history", "Macro", "Events", "Lifecycle", "Customer and channel", "Product and region", "Other"]
            vals = [float(r[p]) for p in parts]
            fig = go.Figure(go.Waterfall(x=parts + ["Forecast (P50)"], y=vals + [0], measure=["relative"] * len(parts) + ["total"], connector=dict(line=dict(color="#bbb")),
                                         increasing=dict(marker=dict(color=NAVY)), decreasing=dict(marker=dict(color="#b0413e")), totals=dict(marker=dict(color=ORANGE)), text=[f"{v:+,.1f}" for v in vals] + [f"{sum(vals):,.1f}"]))
            show(fig, "receipt", 340, yaxis_title="Units")
            st.caption(f"Parts add up to {sum(vals):,.1f}; published forecast {int(r['P50'])}, range {r['P10']:,.0f} to {r['P90']:,.0f}. These are what the model used, not proven causes. Source: {r['Source']}.")
        elif len(Fs):
            st.info("For the reasoning behind any single forecast, open **Why this forecast** in the menu on the left.")
    with t[1]:
        who("<b>For production and product managers.</b> SKUs that are ending, planned, recently launched or replacing another. Nothing is forecast after an end-of-life month.")
        m = D["master"][D["master"]["SKU_ID"].isin(set(Fs["SKU_ID"]) | set(Ls["SKU_ID"]))]
        m = m.merge(Fs.groupby("SKU_ID")["P50"].sum().rename("Forecast units, 19 months"), how="left", on="SKU_ID").merge(
            L[L["Month"] > L["Month"].max() - pd.DateOffset(months=12)].groupby("SKU_ID")["Demand"].sum().rename("Demand, last 12 months"), how="left", on="SKU_ID")
        st.dataframe(m[(m["Lifecycle_Status"] != "Active") | (m["Launch_Date"] >= "2025-01") | (m["Replaces_SKU"] != "")][["SKU_ID", "SKU_Description", "Lifecycle_Status", "Powertrain_Application", "Launch_Date", "EOL_Date", "Replaces_SKU", "Demand, last 12 months", "Forecast units, 19 months"]]
                     .sort_values(["Lifecycle_Status", "Launch_Date"]), use_container_width=True, hide_index=True, height=520)

# ================================================================== WHY THIS FORECAST
elif SECTION == "Why this forecast":
    st.header("Why this forecast")
    who("<b>For anyone who asks “why this number?”</b> Pick a product, a region and a month. The model’s reasoning is shown in words, then as a chart, then feature by feature. Every part adds up to the published forecast.")
    NAMES = {"h": "Months ahead", "moy": "Calendar month", "season": "Seasonal index for this month", "on": "Order month in its cycle (1 = yes)", "rate": "Share of cycle months with an order",
             "base_norm": "Baseline pattern (season × cycle)", "Period": "Ordering cycle (months)", "Regular": "Regular cycle (1 = yes)", "cv": "Order-size variability", "zero12": "Share of zero months, last 12",
             "trend6": "Last 6 months vs the 6 before", "yoy": "Last 12 months vs the 12 before", "since_last": "Months since the last order", "last_rel": "Last order vs usual size", "History_Months": "Months of history",
             "holiday": "Holiday share of the month", "rise_this_year": "List-price rise this year (%)", "rise_next_year": "List-price rise next January (%)", "announced": "Next rise announced ahead (1 = yes)",
             "cust_event": "Customer shutdown share of the month", "age": "SKU age (months)", "to_eol": "Months to end of life (999 = none)"}
    MEAN = {"Model offset": "Where every forecast starts: the model’s average answer, scaled to this series’ usual order size.", "Order pattern": "Is this an order month in the customer’s cycle, and how does this calendar month usually run?",
            "Demand history": "Recent trend, last order size, how regular the orders have been.", "Macro": "Economic indicators three months before the delivery month, and how they have moved since today.",
            "Events": "Holidays in the region, list-price rises, planned customer shutdowns.", "Lifecycle": "How old the SKU is and how close to end of life.",
            "Customer and channel": "Who buys it and through which channel.", "Product and region": "Family, powertrain type, size class and region.", "Other": "Anything not in the groups above."}
    PARTS = list(MEAN)
    if len(Fs) == 0:
        st.info("No forecast rows for this selection. Clear a filter.")
    else:
        vol = Fs.groupby("SKU_ID")["P50"].sum().sort_values(ascending=False)
        a, b, c = st.columns(3)
        s_sku = a.selectbox("Product (SKU)", list(vol.index), index=0, key="why_sku")
        regs = sorted(Fs.loc[Fs["SKU_ID"] == s_sku, "Region"].unique())
        s_reg = b.selectbox("Region", regs, key="why_reg")
        one_s = Fs[(Fs["SKU_ID"] == s_sku) & (Fs["Region"] == s_reg)].sort_values("Date")
        s_month = c.selectbox("Forecast month", list(one_s["Date"]), index=min(4, len(one_s) - 1), key="why_month")
        r = one_s[one_s["Date"] == s_month].iloc[0]
        vals = pd.Series({p: float(r[p]) for p in PARTS})
        moves = vals.drop("Model offset").sort_values(key=abs, ascending=False)
        pills = "".join(f'<span class="pill {"up" if v >= 0 else "down"}">{k} {v:+,.1f}</span>' for k, v in moves.items() if abs(v) >= 0.05)
        prof = D["profile"][(D["profile"]["SKU_ID"] == s_sku) & (D["profile"]["Region"] == s_reg)]
        cyc = (f"orders every {int(prof['Period'].iloc[0])} month(s)" if bool(prof["Regular"].iloc[0]) else "orders irregularly") if len(prof) else "has no history of its own"
        note = " This month is after the SKU’s end of life, so the published forecast is 0." if r["Source"] == "after_eol" else " This customer has stopped ordering, and in the backtests a zero forecast beat the model for such series, so the published forecast is 0." if r["Source"] == "silent_account" else (" This series has no usable history, so its starting point is borrowed (" + str(r["Source"]).replace("_", " ") + ")." if r["Source"] != "own_history" else "")
        left, right = st.columns([5, 4])
        with left:
            st.markdown(f'<div class="say"><span class="dot"></span><b>{s_sku} · {s_reg} · {s_month}</b><br><span class="big">{int(r["P50"]):,} units</span> &nbsp; likely between {r["P10"]:,.0f} and {r["P90"]:,.0f}<br><br>'
                        f'This customer {cyc}; a usual order is about <b>{r["Level"]:,.0f}</b> units. The model starts from <b>{vals["Model offset"]:,.1f}</b> units and then adjusts:<br>{pills}<br><br>'
                        f'The biggest push is <b>{moves.index[0]}</b> ({moves.iloc[0]:+,.1f} units): {MEAN[moves.index[0]]}{note}</div>', unsafe_allow_html=True)
            fig = go.Figure(go.Waterfall(x=PARTS + ["Forecast"], y=list(vals) + [0], measure=["absolute"] + ["relative"] * (len(PARTS) - 1) + ["total"], connector=dict(line=dict(color="#c7d2e3")),
                                         increasing=dict(marker=dict(color=TEAL)), decreasing=dict(marker=dict(color="#be3144")), totals=dict(marker=dict(color=ORANGE)),
                                         text=[f"{v:,.1f}" if i == 0 else f"{v:+,.1f}" for i, v in enumerate(vals)] + [f"{vals.sum():,.1f}"], textposition="outside"))
            show(fig, "why_waterfall", 380, title="From starting point to forecast (units)", yaxis_title="Units")
            st.caption(f"The parts add up to {vals.sum():,.1f}, published as {int(r['P50']):,} after rounding. These show what the model used to reach its number. They are not proof of what causes demand.")
        with right:
            hs = L[(L["SKU_ID"] == s_sku) & (L["Region"] == s_reg)]
            show(timeline(hs, one_s, "units", band=True), "why_series", 330, title="This series: history into forecast")
            stack = one_s.melt(id_vars="Month", value_vars=[p for p in PARTS if p != "Model offset"], var_name="Driver", value_name="Units")
            fig2 = px.bar(stack, x="Month", y="Units", color="Driver", title="What moves this series, month by month").add_scatter(x=[s_month + "-01"], y=[0], mode="markers", marker=dict(size=12, color=ORANGE, symbol="diamond"), name="Selected month")
            show(fig2, "why_stack", 330, barmode="relative")
        X = D["features"]
        if len(X) and (OUT / "model_p50.txt").exists():
            st.subheader("Feature by feature: what the model looked at for this month")
            row = X[(X["Key_SKU_ID"] == s_sku) & (X["Key_Region"] == s_reg) & (X["Key_Date"] == s_month)]
            if len(row):
                bst = booster()
                feats = bst.feature_name()
                contrib = bst.predict(row[feats], pred_contrib=True)[0][:-1] * float(row["Key_Level"].iloc[0]) * (float(r["Rule_Factor"]) if "Rule_Factor" in r and r["Rule_Factor"] > 0 else 1.0)
                mrow = D["master"][D["master"]["SKU_ID"] == s_sku]
                label = {"Product_Family": r["Product_Family"], "Region": s_reg, "Sales_Channel": r["Sales_Channel"], "Customer_Name": r["Customer_Name"],
                         "Powertrain_Application": mrow["Powertrain_Application"].iloc[0] if len(mrow) else "", "Size_Class": mrow["Size_Class"].iloc[0] if len(mrow) else ""}

                def nice(f):
                    if f.startswith("m3_"):
                        return f[3:].replace("_", " ") + ", 3 months before"
                    if f.startswith("d_"):
                        return f[2:].replace("_", " ") + ", change since Oct 2026"
                    return NAMES.get(f, f.replace("_", " "))
                tb = pd.DataFrame({"What the model looked at": [nice(f) for f in feats], "Value for this row": [label[f] if f in label else f"{float(row[f].iloc[0]):,.2f}" for f in feats], "Effect (units)": contrib})
                tb = tb.reindex(tb["Effect (units)"].abs().sort_values(ascending=False).index).head(12)
                x1, x2 = st.columns([3, 2])
                with x1:
                    fig3 = px.bar(tb.iloc[::-1], x="Effect (units)", y="What the model looked at", orientation="h", color=tb.iloc[::-1]["Effect (units)"] >= 0, color_discrete_map={True: TEAL, False: "#be3144"})
                    show(fig3, "why_features", 420, showlegend=False, title="Twelve strongest pushes", yaxis_title=None)
                x2.dataframe(tb.style.format({"Effect (units)": "{:+,.2f}"}), use_container_width=True, hide_index=True, height=420)
        st.subheader("What each part means")
        st.dataframe(pd.DataFrame({"Part": PARTS, "In plain words": [MEAN[p] for p in PARTS], "This forecast (units)": [vals[p] for p in PARTS]}).style.format({"This forecast (units)": "{:+,.1f}"}), use_container_width=True, hide_index=True)
        m = REP.get("model", {}).get("forecast")
        if m:
            st.subheader("How the model thinks overall")
            y1, y2 = st.columns(2)
            with y1:
                g = pd.Series(m["share_of_movement_by_group"]).sort_values().rename("Share").reset_index()
                show(px.bar(g, x="Share", y="index", orientation="h", color="index", title="What moves forecasts, all 58,219 rows", labels={"index": ""}).update_xaxes(tickformat=".0%"), "why_global", 330, showlegend=False)
            with y2:
                st.markdown("""
- **Two layers.** A baseline carries each series’ usual order size, ordering cycle and seasonality. One LightGBM model, trained across all series, learns how far to move from that baseline.
- **Mostly behaviour.** Over half of all movement comes from the order pattern: whether a month is an order month, and the season. The economy explains about a tenth.
- **Checked on the past.** The same method was replayed from three earlier dates, 19 months ahead each time, without seeing what came next. It beat both simple benchmarks every time.
- **Honest limits.** Single SKU-months are noisy. Totals by month are off by 5 to 10 percent in the replays.""")

# ================================================================== DECISIONS
elif SECTION == "Decisions":
    st.header("Decisions")
    t = st.tabs(["Planner worklist", "Cover planner", "What-if"])
    with t[0]:
        who("<b>For demand planners.</b> The forecasts that need a human decision, ranked by units at risk. Everything else is on track.")
        fw = Fs.assign(dn=(Fs["P50_raw"] - Fs["P10"]).clip(lower=0) ** 2, up=(Fs["P90"] - Fs["P50_raw"]).clip(lower=0) ** 2)
        g = fw.groupby(["SKU_ID", "Region"]).agg(Units=("P50", "sum"), dn=("dn", "sum"), up=("up", "sum"), Zero_after_EOL=("Source", lambda s: int((s == "after_eol").sum())), Silent=("Source", lambda s: bool((s == "silent_account").any())),
                                                 Borrowed=("Source", lambda s: s.isin(["predecessor_same_region", "predecessor_other_region", "family_region_median"]).any())).reset_index()
        g["Low"], g["High"] = (g["Units"] - np.sqrt(g["dn"])).clip(lower=0), g["Units"] + np.sqrt(g["up"])
        g = g.merge(D["profile"][["SKU_ID", "Region", "History_Months", "Demand_Class", "since_last"]], how="left", on=["SKU_ID", "Region"])
        XF = D["features"]
        shut = set(zip(XF.loc[XF["cust_event"] > 0, "Key_SKU_ID"], XF.loc[XF["cust_event"] > 0, "Key_Region"])) if len(XF) and "cust_event" in XF else set()
        width = ((g["High"] - g["Low"]) / g["Units"].clip(lower=1)).clip(upper=2)
        big = g["Units"] >= g["Units"].median()
        why = pd.Series("", index=g.index)
        why += (g["Zero_after_EOL"] > 0).map({True: "Reaches end of life in the window. ", False: ""})
        why += (g["Silent"] | (g["since_last"].fillna(0) >= 6)).map({True: "Customer has stopped ordering. ", False: ""})
        why += g["Borrowed"].map({True: "No usable history: forecast borrowed from a predecessor or its family. ", False: ""})
        why += ((g["History_Months"].fillna(99) < 12) & ~g["Borrowed"]).map({True: "Under 12 months of history. ", False: ""})
        why += pd.Series([k in shut for k in zip(g["SKU_ID"], g["Region"])], index=g.index).map({True: "Customer shutdown planned in the window. ", False: ""})
        why += (big & (width > width[big].quantile(0.9))).map({True: "Wide range for a high-volume series. ", False: ""})
        g["Why"], g["Priority"] = why, g["Units"] * (1 + width) * (why != "").map({True: 2, False: 1})
        g["Action"] = g["Why"].map(lambda w: "Plan run-down with the successor" if "end of life" in w else "Ask the account manager whether the account is lost" if "stopped ordering" in w else "Confirm volume with sales" if "borrowed" in w or "Under 12" in w
                                   else "Check timing with the account manager" if "shutdown" in w else "Review cover level" if w else "None")
        c = st.columns(3)
        c[0].metric("Need a decision", f"{int((g['Why'] != '').sum()):,}")
        c[1].metric("On track", f"{int((g['Why'] == '').sum()):,}")
        c[2].metric("Units in flagged forecasts", f"{g.loc[g['Why'] != '', 'Units'].sum():,.0f}")
        st.dataframe(g[g["Why"] != ""].sort_values("Priority", ascending=False).head(300)[["SKU_ID", "Region", "Units", "Low", "High", "Why", "Action", "Priority"]]
                     .style.format({"Units": "{:,.0f}", "Low": "{:,.0f}", "High": "{:,.0f}", "Priority": "{:,.0f}"}), use_container_width=True, hide_index=True, height=480)
        st.caption("Low and High are the range for the 19-month total, assuming months miss independently of each other; real ranges are somewhat wider. "
                   "Priority = forecast units × (1 + range width) × 2 if any flag applies. Irregular ordering alone is not a flag: the forecast already follows each series' ordering cycle.")
    with t[1]:
        who("<b>For procurement.</b> Planning to the middle forecast means running short about half the time. Move the slider towards P90 to hold a safety buffer, and see what that buffer is worth.")
        s = st.slider("Cover level: 0 = plan to P50, 100 = cover to P90", 0, 100, 50, 5)
        fp = Fs.assign(Gap=(Fs["P90"] - Fs["P50_raw"]).clip(lower=0))
        fp["Extra_Units"] = fp["Gap"] * s / 100
        fp["Extra_Value"], fp["Full_Value"] = fp["Extra_Units"] * fp["Price"].fillna(0), fp["Gap"] * fp["Price"].fillna(0)
        per = fp.groupby(["SKU_ID", "Region", "Product_Family"]).agg(Plan=("P50", "mean"), Buffer_Units=("Extra_Units", "mean"), Buffer_Value=("Extra_Value", "mean"), Full_Value=("Full_Value", "mean")).reset_index()
        c = st.columns(4)
        c[0].metric("Planned units, average month", f"{per['Plan'].sum():,.0f}")
        c[1].metric("Safety buffer to hold (units)", f"{per['Buffer_Units'].sum():,.0f}", f"{per['Buffer_Units'].sum() / max(per['Plan'].sum(), 1):.0%} of a month's plan", delta_color="off")
        c[2].metric("Value of that buffer", f"${per['Buffer_Value'].sum() / 1e6:,.1f}M")
        c[3].metric("Buffer at full P90 cover", f"${per['Full_Value'].sum() / 1e6:,.1f}M")
        a, b = st.columns(2)
        with a:
            byf = per.groupby("Product_Family")[["Buffer_Value"]].sum().sort_values("Buffer_Value").reset_index()
            show(px.bar(byf, x="Buffer_Value", y="Product_Family", orientation="h", title="Buffer value by family (USD)", labels={"Buffer_Value": "USD", "Product_Family": ""}), "cover_family", 340)
        with b:
            bym = fp.groupby("Month")[["P50", "Extra_Units"]].sum().reset_index()
            fig = go.Figure().add_bar(x=bym["Month"], y=bym["P50"], name="Plan (P50)", marker_color=NAVY).add_bar(x=bym["Month"], y=bym["Extra_Units"], name="Demand the buffer absorbs", marker_color=ORANGE)
            show(fig, "cover_month", 340, barmode="stack", title="Demand to be ready for, by month")
        st.dataframe(per.sort_values("Buffer_Value", ascending=False).head(100)[["SKU_ID", "Region", "Plan", "Buffer_Units", "Buffer_Value"]].rename(columns={"Plan": "Plan per month", "Buffer_Units": "Buffer units", "Buffer_Value": "Buffer value"})
                     .style.format({"Plan per month": "{:,.0f}", "Buffer units": "{:,.0f}", "Buffer value": "${:,.0f}"}), use_container_width=True, hide_index=True, height=300)
        st.caption("The buffer is a standing stock sized for one month of demand uncertainty, taken as the average month in the window. It is held and topped up, not bought again every month. "
                   "Demand-side only: the data has no stock on hand, lead times or order minimums, and a longer lead time needs a larger buffer. It is set SKU by SKU, which is more cautious than pooling.")
    with t[2]:
        who("<b>For finance and planning.</b> Change the economic outlook and the saved model re-forecasts every row live. This shows how the model responds, not a proven effect.")
        X = D["features"]
        if len(X) == 0 or not (OUT / "model_p50.txt").exists():
            st.info("Run the pipeline again to save the model and its features.")
        else:
            rng = REP.get("model", {}).get("macro_range", {})
            knobs = {"ISM_Manufacturing_PMI": ("PMI (points)", -5.0, 5.0, 0.5), "Auto_Production_YoY_Pct": ("Auto production growth (points)", -10.0, 10.0, 1.0),
                     "EV_Adoption_Index": ("EV adoption index (points)", -10.0, 10.0, 1.0), "Vehicle_Inventory_Days": ("Dealer inventory (days)", -15.0, 15.0, 1.0)}
            cols, shift = st.columns(len(knobs)), {}
            for col, (ind, (label, lo, hi, step)) in zip(cols, knobs.items()):
                if "m3_" + ind in X.columns:
                    shift[ind] = col.slider(label, lo, hi, 0.0, step)
            keys = X[["Key_SKU_ID", "Key_Region", "Key_Date"]].set_axis(["SKU_ID", "Region", "Date"], axis=1)
            base = pick(F).merge(keys.assign(_row=np.arange(len(X))), on=["SKU_ID", "Region", "Date"])
            b = booster()
            Xs = X.iloc[base["_row"]][b.feature_name()].copy()
            out_of_range = []
            for ind, v in shift.items():
                if v:
                    Xs["m3_" + ind] += v
                    Xs["d_" + ind] += v
                    if ind in rng and (Xs["m3_" + ind].min() < rng[ind][0] or Xs["m3_" + ind].max() > rng[ind][1]):
                        out_of_range.append(ind.replace("_", " "))
            moved = any(shift.values())
            lvl = X["Key_Level"].to_numpy()[base["_row"]]
            factor = base["Rule_Factor"].to_numpy() if "Rule_Factor" in base else 1.0
            delta = (np.clip(b.predict(Xs), 0, None) - np.clip(b.predict(X.iloc[base["_row"]][b.feature_name()]), 0, None)) * lvl * factor if moved else np.zeros(len(base))
            new = np.clip(base["P50_raw"].to_numpy() + delta, 0, None)
            new = np.where(base["Source"].isin(["after_eol", "silent_account"]), 0.0, new)
            base = base.assign(Scenario=new, Delta=new - base["P50_raw"], Delta_Value=(new - base["P50_raw"]) * base["Price"].fillna(0))
            c = st.columns(4)
            c[0].metric("Base forecast (units)", f"{base['P50_raw'].sum():,.0f}")
            c[1].metric("Scenario forecast (units)", f"{base['Scenario'].sum():,.0f}", f"{base['Delta'].sum() / max(base['P50_raw'].sum(), 1):+.2%}")
            c[2].metric("Change in units", f"{base['Delta'].sum():+,.0f}")
            c[3].metric("Change in revenue", f"${base['Delta_Value'].sum() / 1e6:+,.2f}M")
            if out_of_range:
                st.warning("Outside anything in the history, so the model is guessing: " + ", ".join(out_of_range) + ".")
            a, bb = st.columns(2)
            with a:
                byf = base.groupby("Product_Family")[["P50_raw", "Delta"]].sum()
                byf["Change"] = byf["Delta"] / byf["P50_raw"].clip(lower=1)
                show(px.bar(byf.sort_values("Change").reset_index(), x="Change", y="Product_Family", orientation="h", title="Change by family", labels={"Change": "Change vs base", "Product_Family": ""}).update_xaxes(tickformat="+.1%", range=None if moved else [-0.01, 0.01]), "whatif_family", 340)
                if not moved:
                    st.caption("Move a slider to see which families respond.")
            with bb:
                bym = base.groupby("Month")[["P50_raw", "Scenario"]].sum()
                fig = go.Figure().add_scatter(x=bym.index, y=bym["P50_raw"], name="Base", line=dict(color=NAVY)).add_scatter(x=bym.index, y=bym["Scenario"], name="Scenario", line=dict(color=ORANGE, dash="dash"))
                show(fig, "whatif_month", 340, title="Monthly forecast", yaxis_title="Units")
            st.caption("The shift is applied to the indicator in every forecast month. The model was trained on history, where macro explains a small share of demand, so small moves here are expected. Scenarios are model responses, not causal estimates.")

# ================================================================== DOWNLOAD
else:
    st.header("Download")
    who("Every file here was written by the pipeline. Nothing in this app is typed in by hand.")
    for name in ("submission.csv", "forecast.csv", "anomaly_register.csv", "issues.csv", "series_profile.csv", "lead_lag.csv", "method_note.md", "dq_report.json", "run_report.json", "insights.json", "model_p50.txt"):
        p = OUT / name
        if p.exists():
            st.download_button(f"Download {name}  ({p.stat().st_size / 1e6:,.2f} MB)", p.read_bytes(), file_name=name, key=name)