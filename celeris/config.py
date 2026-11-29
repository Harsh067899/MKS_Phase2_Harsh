"""Settings and reference values. Everything a reviewer may want to question lives here."""
HIST_START, HIST_END = "2019-01", "2026-10"
FC_START, FC_END = "2026-11", "2028-05"

FILES = {
    "train": "train.csv", "test": "test.csv", "macro": "macro_indicators.csv", "master": "sku_master.csv",
    "events": "events_calendar.csv", "stockouts": "inventory_stockouts.csv", "sample": "sample_submission.csv",
}

REGIONS = {  # canonical -> spellings seen in the extract (compared after lower-casing, trimming, "-" -> " ")
    "North America": ["north america", "n. america", "na"],
    "Europe": ["europe", "eu"],
    "Asia Pacific": ["asia pacific", "apac"],
    "India": ["india"],
    "Latin America": ["latin america", "latam"],
    "Middle East & Africa": ["middle east & africa", "middle east and africa", "mea", "me&a"],
}
CHANNELS = {
    "Direct OEM": ["direct oem", "oem direct"],
    "Tier-1 Distributor": ["tier 1 distributor", "t1 distributor"],
    "Aftermarket": ["aftermarket", "after market"],
    "Export": ["export"],
}
REGION_OPENED = {"Middle East & Africa": "2022-01"}          # events calendar EV-024
SURCHARGE = {"start": "2022-07", "end": "2022-12", "factor": 1.06}  # events calendar EV-027
SCALE_FACTORS = (100.0, 10.0, 0.1, 0.01)                     # unit and decimal-shift errors seen in profiling
MACRO_YEAR_SCALE = [  # (column, year, factor, condition: max |value| in that year must be below this)
    ("Auto_Production_YoY_Pct", 2019, 100.0, 0.2),
]
GRADES = ["Observed", "Proven", "Confirmed", "Inferred", "Unknown"]  # worst grade wins per row
SHORTAGE = {"family": "Electrical Assemblies", "start": "2021-03", "end": "2022-09"}  # events calendar EV-019
CYCLE_MIN_ACCURACY = 0.85      # share of the last 24 months a 1, 2 or 3-month pattern must explain
BACKTEST_ORIGIN = "2025-03"    # first quick check: 19 months ahead, ending at the last month of history
MODEL = {"first_origin": "2021-06", "origin_step": 3, "eval_origins": ["2024-03", "2024-09", "2025-03"]}  # each eval: 19 months ahead, trained only on months up to the origin
ANOMALY = {"spike": 2.5, "dip": 0.4}   # an order month this many times its series' rolling median is flagged
LOST_ACCOUNT = {"silent_months": 6, "min_orders": 12}   # no order for this long, after at least this many order months
LEVEL_SHIFT = {"min_side": 12, "ratio": 1.5, "strength": 4.0}   # order-size change between two stretches of a series
