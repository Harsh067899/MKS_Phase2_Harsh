"""The trained model: no view of the future, receipts that add up, a valid submission."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_fixture import make  # noqa: E402

pytest.importorskip("lightgbm")
from celeris import config as C  # noqa: E402
from celeris import model as M  # noqa: E402
from celeris import normalize as N  # noqa: E402
from celeris.clean import clean_sales  # noqa: E402
from celeris.clean_ref import clean_events, clean_macro  # noqa: E402
from celeris.forecast import to_wide  # noqa: E402
from celeris.ledger import build_ledger  # noqa: E402


@pytest.fixture(scope="session")
def m(tmp_path_factory):
    d = tmp_path_factory.mktemp("model")
    make(d)
    raw = {k: N.read_text_csv(d / f) for k, f in C.FILES.items() if (d / f).exists()}
    clean, *_ = clean_sales(raw["train"], raw["master"], raw["test"], raw["stockouts"])
    ledger, _ = build_ledger(clean, raw["stockouts"])
    macro, _ = clean_macro(raw["macro"])
    ev, em = clean_events(raw["events"])
    D, meta = to_wide(ledger)
    D.iloc[3, :-2] = np.nan            # a series with two months of history has no usable order size
    ctx = M.make_context(ledger, raw["master"], macro, ev, em, raw["test"])
    sub, fc, profile, rep, art = M.run_model(ledger, D, meta, raw["master"], macro, ev, em, raw["test"])
    return {"raw": raw, "D": D, "meta": meta, "ctx": ctx, "sub": sub, "fc": fc, "rep": rep, "art": art, "dir": d}


def test_features_do_not_change_when_the_future_is_altered(m):
    o = N.ym_to_mi("2025-03")
    D2 = m["D"].copy()
    D2.loc[:, [c for c in D2.columns if c > o]] *= 5.5
    for a, b in zip(M.build(m["D"], m["meta"], m["ctx"], [o])[:1], M.build(D2, m["meta"], m["ctx"], [o])[:1]):
        pd.testing.assert_frame_equal(a, b)


def test_training_never_uses_a_month_after_the_cut_off(m):
    X, info = M.build(m["D"], m["meta"], m["ctx"], [N.ym_to_mi("2024-03"), N.ym_to_mi("2024-09")])
    cut = N.ym_to_mi("2024-09")
    _, n = M.train(X, info, cut)
    assert n == int(((info["_mi"] <= cut) & info["y"].notna() & (info["Level"] > 0)).sum()) < len(info)


def test_receipt_adds_up_to_the_forecast(m):
    assert m["rep"]["forecast"]["receipt_max_gap_units"] < 1e-6
    fc = m["fc"][~m["fc"]["Source"].isin(["after_eol", "silent_account"])]
    parts = fc[list(M.GROUPS) + ["Other", "Model offset"]].sum(axis=1)
    assert (np.maximum(parts, 0) - fc["P50_raw"]).abs().max() < 1e-6
    assert (fc["P10"] <= fc["P50_raw"] + 1e-9).all() and (fc["P50_raw"] <= fc["P90"] + 1e-9).all()


def test_submission_is_valid_and_model_is_checked_against_baselines(m):
    sub, test = m["sub"], m["raw"]["test"]
    assert (sub[["Date", "SKU_ID", "Region"]].to_numpy() == test[["Date", "SKU_ID", "Region"]].to_numpy()).all()
    assert (sub["Units_Sold_Forecast"] >= 0).all() and sub["Units_Sold_Forecast"].dtype.kind == "i"
    assert m["rep"]["forecast"]["rows_by_source"].get("family_region_median", 0) > 0 and m["fc"]["P50_raw"].notna().all()
    bt = m["rep"]["backtest"]
    assert set(bt["average_wape"]) == {"cycle_baseline", "seasonal_naive", "croston_sba", "tsb", "model_median", "model_mean"}
    assert bt["average_wape"]["model_median"] < bt["average_wape"]["cycle_baseline"]
    assert 0.6 < bt["2025-03"]["p10_p90_coverage"] < 0.95


def test_saved_model_reproduces_the_forecast(m):
    import lightgbm as lgb
    path = m["dir"] / "model_p50.txt"
    m["art"]["booster"].save_model(str(path))
    b, X = lgb.Booster(model_file=str(path)), m["art"]["features"]
    again = np.clip(b.predict(X[b.feature_name()]), 0, None) * X["Key_Level"].to_numpy()
    keys = X[["Key_SKU_ID", "Key_Region", "Key_Date"]].set_axis(["SKU_ID", "Region", "Date"], axis=1).assign(again=again)
    fc = m["fc"].merge(keys, on=["SKU_ID", "Region", "Date"])
    assert len(fc) > 0 and (fc["again"] * fc["Rule_Factor"] - fc["P50_raw"]).abs().max() < 1e-6      # zero after EOL and for silent accounts, shared in hand-over months


def test_benchmarks_overlap_split_silent_rule_and_hierarchy(m):
    rep, fc = m["rep"], m["fc"]
    bt = rep["backtest"]
    assert {"croston_sba", "tsb"} <= set(bt["average_wape"]) and "irregular_series_only" in bt["2025-03"]
    ov = rep["forecast"]["launch_overlap"]
    assert ov["applied"] and ov["units_after"] < ov["units_before"] and 0.6 < ov["combined_demand_in_overlap_vs_before"] < 1.4
    assert rep["forecast"]["hierarchy"]["adds_up"]
    rule, quiet = bt["silent_account_rule"]["forecast_zero"], fc[fc["Source"] == "silent_account"]
    assert rule and len(quiet) > 0 and (quiet["P50"] == 0).all()
    assert rep["forecast"]["silent_accounts"]["forecast_zero_applied"]
