#!/usr/bin/env python3
"""One command for the pipeline.   python run.py --data data/raw --out outputs
Stages so far: clean, demand ledger, first forecast and submission."""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from celeris import config as C
from celeris import normalize as N
from celeris.clean import clean_sales
from celeris.anomalies import build_register
from celeris.clean_ref import clean_events, clean_macro
from celeris.forecast import make_submission, quick_backtest, to_wide
from celeris.insights import build_insights, method_note
from celeris.ledger import build_ledger


def save(df: pd.DataFrame, path: Path):
    df.to_csv(path.with_suffix(".csv"), index=False)
    try:
        df.to_parquet(path.with_suffix(".parquet"), index=False)
    except Exception:
        pass  # parquet is optional; the CSV is always written


def stage_clean(data: Path, out: Path) -> dict:
    raw = {k: N.read_text_csv(data / f) for k, f in C.FILES.items() if (data / f).exists()}
    missing = [f for k, f in C.FILES.items() if k not in raw and k != "sample"]
    if missing:
        sys.exit(f"Missing files in {data.resolve()}: {missing}")
    clean, log, quarantine, checks = clean_sales(raw["train"], raw["master"], raw["test"], raw["stockouts"])
    macro, macro_notes = clean_macro(raw["macro"])
    events, event_months = clean_events(raw["events"])
    save(clean, out / "clean_sales"), save(log.issues(), out / "issues"), save(macro, out / "clean_macro")
    save(events, out / "clean_events"), save(event_months, out / "event_months")
    quarantine.to_csv(out / "quarantine.csv", index=False)
    report = {
        "stage": "clean",
        "issues_by_type": [c for c in log.counts if c["rows"]],
        "issues_checked_and_not_found": [c["issue"] for c in log.counts if not c["rows"]],
        "macro_fixes": macro_notes,
        "checks": checks,
        "events": {"rows": len(events), "known_in_advance": int(events["Known_In_Advance"].sum()), "open_ended": events.loc[events["Open_Ended"], "Event_ID"].tolist()},
    }
    (out / "dq_report.json").write_text(json.dumps(report, indent=1, default=str, ensure_ascii=False), encoding="utf-8")

    ledger, ledger_report = build_ledger(clean, raw["stockouts"])
    save(ledger.drop(columns=["_mi"]), out / "demand_ledger")
    register, anomaly_summary = build_register(ledger, log.issues(), events, event_months, raw["master"], checks)
    save(register, out / "anomaly_register")
    raw["master"].to_csv(out / "sku_master.csv", index=False)
    D, meta = to_wide(ledger)
    backtest = quick_backtest(D, meta)
    chosen = min(backtest["methods"], key=lambda k: backtest["methods"][k]["all"]["wape"])
    sub, params, sub_checks = make_submission(ledger, raw["test"], raw["master"], chosen)
    sub.to_csv(out / "submission.csv", index=False)
    save(params, out / "forecast_params")
    report["checks"] = {k: v for k, v in checks.items() if not k.endswith("examples")}
    run_report = {"clean": {"issues": {c["issue"]: c["rows"] for c in log.counts if c["rows"]}, "checks": report["checks"]},
                  "ledger": ledger_report, "anomalies": anomaly_summary, "backtest": backtest, "chosen_method": chosen, "submission": sub_checks}
    run_report["submission_from"] = "baseline: " + chosen
    try:
        import lightgbm  # noqa: F401
    except ImportError:
        print("LightGBM is not installed, so the trained model was skipped.  pip install lightgbm")
        run_report["model"] = {"skipped": "lightgbm not installed"}
    else:
        from celeris.model import run_model
        print("training the model (several minutes on the full data)", flush=True)
        m_sub, fc, profile, m_rep, art = run_model(ledger, D, meta, raw["master"], macro, events, event_months, raw["test"])
        art["booster"].save_model(str(out / "model_p50.txt"))            # the trained model, reloaded by the dashboard's what-if view
        save(art["features"], out / "forecast_features")
        profile.attrs = {}
        fc[["Product_Family", "Sales_Channel", "Customer_Name"]] = raw["test"][["Product_Family", "Sales_Channel", "Customer_Name"]].to_numpy()
        save(fc, out / "forecast"), save(profile, out / "series_profile")
        run_report["model"] = m_rep
        f = m_rep["forecast"]
        if m_rep["model_beats_cycle_baseline"] and f["rows_equal_test"] and f["all_rows_matched"] and f["non_negative_integers"] and f["keys_unique"]:
            sub.to_csv(out / "submission_baseline.csv", index=False)
            m_sub.to_csv(out / "submission.csv", index=False)
            run_report["submission_from"] = "model: " + m_rep["best_method_by_average_wape"]
    try:                                                        # the profile of the raw files, as part of the same run
        import importlib.util
        spec = importlib.util.spec_from_file_location("celeris_profile", Path(__file__).resolve().parent / "scripts" / "profile.py")
        prof = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(prof)
        prof.run(data, out)
    except Exception as e:                                      # profiling must never stop the pipeline
        print(f"profile skipped: {type(e).__name__}: {e}")
    insights, ll = build_insights(ledger, log.issues(), macro, raw["master"], run_report)
    save(ll, out / "lead_lag")
    run_report["insights"] = insights
    (out / "insights.json").write_text(json.dumps(insights, indent=1, default=str, ensure_ascii=False), encoding="utf-8")
    (out / "method_note.md").write_text(method_note(insights, run_report), encoding="utf-8")
    (out / "run_report.json").write_text(json.dumps(run_report, indent=1, default=str, ensure_ascii=False), encoding="utf-8")
    return run_report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data_pos", nargs="?", help="Path to raw data directory (same as --data)")
    ap.add_argument("--data", default=None)
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()
    data_dir = a.data or a.data_pos or "data/raw"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rep = stage_clean(Path(data_dir), out)
    c = rep["clean"]["checks"]
    print(f"clean: {c['rows_in']:,} raw rows -> {c['rows_out']:,} clean rows, {c['series']:,} series, key unique: {c['key_unique']}")
    print(f"answer key: {c['answer_key_units_equal_shipped']:,} of {c['answer_key_stockout_rows_matched']:,} stockout rows equal Shipped_Units before using the file")
    print("backtest WAPE / bias, 19 months from " + rep["backtest"]["origin"] + ":")
    for k, v in rep["backtest"]["methods"].items():
        print(f"  {k:28s} {v['all']['wape']:.3f} / {v['all']['bias']:+.3f}")
    s = rep["submission"]
    print(f"submission: {s['rows']:,} rows, method {rep['chosen_method']}, valid: {s['rows_equal_test'] and s['no_blanks'] and s['non_negative_integers'] and s['keys_unique']}")
    if "backtest" in rep.get("model", {}):
        b = rep["model"]["backtest"]
        print("rolling backtest, average WAPE / bias over " + ", ".join(k for k in b if k[:2] == "20") + ":")
        for k in b["average_wape"]:
            print(f"  {k:28s} {b['average_wape'][k]:.3f} / {b['average_bias'][k]:+.3f}")
    print(f"submission.csv written from {rep['submission_from']}")
    print(f"send back: {(out / 'run_report.json').resolve()}")


if __name__ == "__main__":
    main()
