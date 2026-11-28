"""The dashboard is run headlessly on real pipeline outputs: all series, then one series."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("streamlit")
pytest.importorskip("lightgbm")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from make_fixture import make  # noqa: E402


@pytest.fixture(scope="session")
def out(tmp_path_factory):
    d = tmp_path_factory.mktemp("app")
    make(d / "raw")
    subprocess.run([sys.executable, str(ROOT / "run.py"), "--data", str(d / "raw"), "--out", str(d / "out")], check=True, cwd=ROOT, capture_output=True)
    return d / "out"


def test_register_separates_errors_supply_limits_and_events(out):
    reg = pd.read_csv(out / "anomaly_register.csv", keep_default_na=False)
    assert {"Data error", "Supply limit", "Demand event"} <= set(reg["Type"])
    assert (reg["Reason"] != "").all() and (reg["Action"] != "").all()
    truth = pd.read_csv(out.parent / "raw" / "truth.csv", keep_default_na=False)
    bulk = truth[truth["planted"].str.startswith("bulk_order")].merge(reg[reg["Subtype"] == "One-off order"], on=["Date", "SKU_ID", "Region"])
    assert len(bulk) >= 0.6 * (truth["planted"].str.startswith("bulk_order")).sum()          # planted bulk orders are found
    assert not (reg[reg["Type"] == "Demand event"]["Action"].str.contains("Fixed")).any()    # and never "fixed"
    rep = json.loads((out / "run_report.json").read_text())
    rc = rep["model"]["backtest"]["range_calibration"]
    assert rc["coverage_after"][rc["set_on"]] >= 0.80


SECTIONS = ["Start here", "Executive overview", "What happened", "What will happen", "Decisions", "Download"]


def test_dashboard_every_section_runs_for_all_series_and_for_one(out):
    from streamlit.testing.v1 import AppTest
    os.environ["CELERIS_OUT"] = str(out)
    at = AppTest.from_file(str(ROOT / "app" / "Home.py"), default_timeout=300).run()
    for s in SECTIONS:
        at.sidebar.radio[0].set_value(s).run()
        assert not at.exception, (s, [str(e.value)[:300] for e in at.exception])
    total = pd.read_csv(out / "submission.csv")["Units_Sold_Forecast"].sum()
    at.sidebar.radio[0].set_value("Executive overview").run()
    assert at.metric[0].value == f"{total:,.0f}"                                             # headline equals the submission file
    at.sidebar.multiselect[1].set_value(["Europe"])
    at.sidebar.selectbox[0].set_value(at.sidebar.selectbox[0].options[1]).run()
    for s in SECTIONS:
        at.sidebar.radio[0].set_value(s).run()
        assert not at.exception, (s, [str(e.value)[:300] for e in at.exception])
    at.sidebar.radio[0].set_value("What happened").run()
    assert any(m.label == "Ordering cycle" for m in at.metric)


def test_what_if_with_no_shift_equals_the_forecast_and_moves_when_shifted(out):
    from streamlit.testing.v1 import AppTest
    os.environ["CELERIS_OUT"] = str(out)
    at = AppTest.from_file(str(ROOT / "app" / "Home.py"), default_timeout=300).run()
    at.sidebar.radio[0].set_value("Decisions").run()
    m = {x.label: x.value for x in at.metric}
    assert m["Base forecast (units)"] == m["Scenario forecast (units)"] and m["Change in units"] in ("+0", "-0")
    pmi = [s for s in at.slider if s.label.startswith("PMI")][0]
    pmi.set_value(-3.0).run()
    assert not at.exception
    m = {x.label: x.value for x in at.metric}
    assert m["Change in units"] not in ("+0", "-0")
