"""Ledger and first forecast, checked against the fixture's known demand."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_fixture import make  # noqa: E402

from celeris import normalize as N  # noqa: E402
from celeris.clean import clean_sales  # noqa: E402
from celeris.forecast import make_submission, quick_backtest, to_wide  # noqa: E402
from celeris.ledger import build_ledger, detect_cycle  # noqa: E402

KEY = ["Date", "SKU_ID", "Region"]


@pytest.fixture(scope="session")
def run(tmp_path_factory):
    d = tmp_path_factory.mktemp("pipeline")
    make(d)
    raw = {k: N.read_text_csv(d / f"{k}.csv") for k in ("train", "sku_master", "test", "inventory_stockouts")}
    clean, *_ = clean_sales(raw["train"], raw["sku_master"], raw["test"], raw["inventory_stockouts"])
    ledger, rep = build_ledger(clean, raw["inventory_stockouts"])
    truth = pd.read_csv(d / "truth.csv", keep_default_na=False)
    return {"raw": raw, "ledger": ledger, "rep": rep, "j": truth.merge(ledger, on=KEY)}


def test_cycle_detection():
    mi = np.arange(100, 124)
    assert detect_cycle(mi, np.where(mi % 3 == 1, 40.0, 0.0))[:3] == (3, 1, True)
    assert detect_cycle(mi, np.where(mi % 2 == 0, 40.0, 0.0))[:3] == (2, 0, True)
    assert detect_cycle(mi, np.full(24, 40.0))[:3] == (1, 0, True)
    d = np.where(mi % 3 == 1, 40.0, 0.0); d[[4, 10]] = np.nan
    assert detect_cycle(mi, d)[:3] == (3, 1, True)
    assert detect_cycle(mi, np.array([40.0, 0, 0, 40, 40, 0] * 4))[2] is False


def test_listed_stockout_months_take_requested_units(run):
    j = run["j"]
    listed = j[j["Demand_Source"] == "stockouts_file"]
    assert len(listed) > 100 and (listed["Demand"] == listed["true_demand"]).all()
    assert (listed["Shipments"] <= listed["Demand"] + listed["Carried_In_Units"]).all()


def test_backorder_is_not_counted_twice(run):
    j = run["j"]
    rows = j[(j["Demand_Source"] == "backorder_removed") & j["planted"].eq("none")]
    assert len(rows) > 10 and (rows["Demand"] == rows["true_demand"]).all()


def test_demand_is_closer_to_truth_than_shipments(run):
    j = run["j"][run["j"]["Train_Use"]]
    err = lambda col: (j[col] - j["true_demand"]).abs().sum() / j["true_demand"].sum()
    assert err("Demand") < 0.5 * err("Shipments")
    assert abs(j["Demand"].sum() / j["true_demand"].sum() - 1) < 0.02
    assert run["rep"]["shortage_window"]["unlisted_months_treated_as_constrained"] is True
    h = run["rep"]["hide_and_recover"]
    assert h["wape_using_shipments_over_fill_rate"] < h["wape_using_shipments_as_demand"]


def test_missing_rows_are_estimated_but_never_trained_on(run):
    L = run["ledger"]
    est = L[L["Demand_Source"] == "estimated_missing_row"]
    assert len(est) > 0 and not est["Train_Use"].any() and (est["Demand_Grade"] == "Inferred").all()


def test_backtest_and_submission(run):
    D, meta = to_wide(run["ledger"])
    bt = quick_backtest(D, meta)["methods"]
    assert bt["cycle_seasonal"]["all"]["wape"] < bt["flat_12_month_mean"]["all"]["wape"]
    assert bt["cycle_seasonal"]["all"]["wape"] < 0.25
    sub, params, checks = make_submission(run["ledger"], run["raw"]["test"], run["raw"]["sku_master"], "cycle_seasonal")
    test = run["raw"]["test"]
    assert list(sub.columns) == ["Date", "SKU_ID", "Region", "Units_Sold_Forecast"]
    assert (sub[KEY].to_numpy() == test[KEY].to_numpy()).all()
    assert sub["Units_Sold_Forecast"].dtype.kind == "i" and (sub["Units_Sold_Forecast"] >= 0).all()
    assert all(checks[k] for k in ("rows_equal_test", "no_blanks", "non_negative_integers", "keys_unique"))
    assert 0.8 < checks["total_units_19_months"] / (checks["last_12_months_of_demand"] * 19 / 12) < 1.2
