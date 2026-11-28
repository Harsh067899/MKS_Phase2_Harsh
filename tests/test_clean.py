"""The cleaner is run on data where the truth is known, one assertion per error family."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_fixture import make  # noqa: E402

from celeris import normalize as N  # noqa: E402
from celeris.clean import clean_sales  # noqa: E402
from celeris.clean_ref import clean_events, clean_macro  # noqa: E402

KEY = ["Date", "SKU_ID", "Region"]


@pytest.fixture(scope="session")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("celeris")
    make(d)
    raw = {k: N.read_text_csv(d / f) for k, f in {"train": "train.csv", "master": "sku_master.csv", "test": "test.csv",
                                                  "stock": "inventory_stockouts.csv", "macro": "macro_indicators.csv", "events": "events_calendar.csv"}.items()}
    clean, log, quarantine, checks = clean_sales(raw["train"], raw["master"], raw["test"], raw["stock"])
    truth = pd.read_csv(d / "truth.csv", keep_default_na=False)
    j = truth.merge(clean, how="left", on=KEY)
    return {"raw": raw, "clean": clean, "log": log, "quarantine": quarantine, "checks": checks, "j": j, "dir": d}


def planted(data, tag):
    return data["j"][data["j"]["planted"].str.split("|").str[0] == tag]


def test_one_row_per_key_and_clean_labels(data):
    c = data["clean"]
    assert not c.duplicated(KEY).any()
    assert set(c["Region"]) <= {"North America", "Europe", "Asia Pacific", "India", "Latin America", "Middle East & Africa"}
    assert set(c["Sales_Channel"]) <= {"Direct OEM", "Tier-1 Distributor", "Aftermarket", "Export"}
    assert set(c["Customer_Name"]) <= set(data["raw"]["test"]["Customer_Name"])
    assert c["SKU_ID"].isin(data["raw"]["master"]["SKU_ID"]).all()
    assert c["Date"].between("2019-01", "2026-10").all()
    assert len(data["quarantine"]) == 0


def test_every_true_row_is_present(data):
    assert data["j"]["Row_Status"].notna().all()


@pytest.mark.parametrize("tag", ["none", "blank_units", "sign", "x100", "x10", "noise", "price_x100_rev_follows",
                                 "price_x10", "price_089", "price_lost", "revenue_off", "revenue_x10", "blank_zero", "dash"])
def test_units_recovered(data, tag):
    rows = planted(data, tag)
    assert len(rows) > 0, f"fixture has no '{tag}' rows"
    wrong = rows[rows["Units_Sold"] != rows["true_units"]]
    assert wrong.empty, wrong[KEY + ["true_units", "Units_Sold", "Units_Raw", "Fixes"]].head().to_string()


def test_pack_of_ten_rows_are_estimates_unless_the_stockouts_file_has_them(data):
    rows = planted(data, "pack")
    assert len(rows) > 0
    listed = rows["Fixes"].str.contains("units_from_stockouts_file")
    assert (rows.loc[listed, "Units_Sold"] == rows.loc[listed, "true_units"]).all()
    rest = rows[~listed & (rows["true_units"] >= 5)]
    assert ((rest["Units_Sold"] - rest["true_units"]).abs() <= 5).all()
    assert (rest["Grade"] == "Inferred").all()


def test_low_shipment_month_with_ten_times_revenue_keeps_its_units(data):
    rows = data["j"][data["j"]["planted"].str.contains("revenue_x10") & data["j"]["planted"].str.contains("short")]
    assert len(rows) > 0 and (rows["Units_Sold"] == rows["true_units"]).all()


def test_real_bulk_orders_are_kept(data):
    rows = planted(data, "bulk_order")
    assert len(rows) > 0 and (rows["Units_Sold"] == rows["true_units"]).all()
    assert not rows["Fixes"].str.contains("units_scale_error").any()


def test_unrecoverable_blanks_stay_missing_unless_stockouts_file_has_them(data):
    rows = planted(data, "blank_units_and_revenue")
    assert len(rows) > 0
    filled = rows["Fixes"].str.contains("units_from_stockouts_file")
    assert rows.loc[~filled, "Units_Sold"].isna().all()
    assert (rows.loc[filled, "Units_Sold"] == rows.loc[filled, "true_units"]).all()


def test_blank_regions_are_recovered(data):
    rows = data["j"][data["j"]["planted"].str.contains("blank_region")]
    assert len(rows) > 0 and rows["Fixes"].str.contains("region_blank_recovered").all()


def test_lost_rows_are_found_from_record_id_gaps(data):
    rows = planted(data, "lost_row")
    found = rows["Row_Status"] == "lost_row"
    assert found.mean() > 0.95, f"only {found.mean():.1%} of lost rows located"
    extra = data["clean"][data["clean"]["Row_Status"] == "lost_row"].merge(rows[KEY], how="left", on=KEY, indicator=True)
    assert (extra["_merge"] == "both").all(), "a row was marked lost that was never deleted"


def test_latest_load_wins_and_duplicates_go(data):
    counts = {c["issue"]: c["rows"] for c in data["log"].counts}
    assert counts["exact_duplicate_row"] > 0 and counts["superseded_by_later_load"] > 0
    assert data["checks"]["key_unique"]


def test_year_typo_fixed_and_date_agrees_with_load_month(data):
    counts = {c["issue"]: c["rows"] for c in data["log"].counts}
    assert counts["date_year_typo"] > 0
    assert data["checks"]["date_matches_load_month_share"] == 1.0


def test_stockouts_answer_key(data):
    c = data["checks"]
    assert c["answer_key_units_equal_shipped"] >= 0.97 * c["answer_key_stockout_rows_matched"] > 0   # pack-of-ten rounding is the only loss
    assert set("".join(c["answer_key_mismatches_by_fix"]).split(";")) <= {"units_pack_of_ten", "price_decimal_shift", "", "sku_format", "region_label",
        "channel_label", "customer_label", "customer_typo", "date_format", "family_blank_filled", "description_blank_filled", "month_column_mismatch", "region_blank_recovered"}


def test_revenue_equals_units_times_list_price(data):
    c = data["clean"].dropna(subset=["Units_Sold", "List_Price_USD"])
    assert ((c["Revenue_USD"] - c["Units_Sold"] * c["List_Price_USD"]).abs() <= 0.011).all()


def test_macro(data):
    out, notes = clean_macro(data["raw"]["macro"])
    truth = pd.read_csv(data["dir"] / "macro_truth.csv")
    assert len(out) == len(truth) and not out["Date"].duplicated().any()
    assert (out["Auto_Production_YoY_Pct"] - truth["Auto_Production_YoY_Pct"]).abs().max() < 0.06
    assert abs(out.at[52, "ISM_Manufacturing_PMI"] - truth.at[52, "ISM_Manufacturing_PMI"]) < 0.06
    assert abs(out.at[41, "ISM_Manufacturing_PMI"] - truth.at[41, "ISM_Manufacturing_PMI"]) < 1e-9
    assert out.notna().all().all()
    assert {n["issue"] for n in notes} == {"duplicate_month_dropped", "unit_scale_year", "decimal_shift", "blank_interpolated"}


def test_events(data):
    ev, months = clean_events(data["raw"]["events"])
    lny = months[months["Event_ID"] == "EV-008"].set_index("Date")["Days"].to_dict()
    assert lny == {"2020-01": 7, "2020-02": 3}
    assert bool(ev.set_index("Event_ID").at["EV-052", "Open_Ended"])
    assert bool(ev.set_index("Event_ID").at["EV-062", "Known_In_Advance"])
    assert ev.set_index("Event_ID").at["EV-001", "Pct"] == 2.0
