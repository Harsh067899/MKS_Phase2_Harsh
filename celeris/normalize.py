"""Pure text-to-canonical helpers. No file access."""
from __future__ import annotations

import difflib
import re

import numpy as np
import pandas as pd

from . import config as C

MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
_DATE = [
    ("YYYY-MM", re.compile(r"^(\d{4})-(\d{1,2})$"), (1, 2)),
    ("YYYY-MM-DD", re.compile(r"^(\d{4})-(\d{1,2})-\d{1,2}$"), (1, 2)),
    ("YYYY/MM", re.compile(r"^(\d{4})/(\d{1,2})$"), (1, 2)),
    ("MM/YYYY", re.compile(r"^(\d{1,2})/(\d{4})$"), (2, 1)),
    ("MM-YYYY", re.compile(r"^(\d{1,2})-(\d{4})$"), (2, 1)),
    ("Mon YYYY", re.compile(r"^([A-Za-z]{3,9})[- ](\d{4})$"), (2, 1)),
]


def ym_to_mi(ym: str) -> int:
    return int(ym[:4]) * 12 + int(ym[5:7]) - 1


def mi_to_ym(mi) -> str:
    mi = int(mi)
    return f"{mi // 12:04d}-{mi % 12 + 1:02d}"


def parse_month(v: str):
    """Return (month index, format name) or (None, 'unknown')."""
    v = str(v).strip()
    for name, pat, (yi, mi) in _DATE:
        m = pat.match(v)
        if m:
            y = int(m.group(yi))
            mo = m.group(mi)
            mo = MONTHS.get(mo[:3].lower()) if not mo.isdigit() else int(mo)
            if mo and 1 <= mo <= 12:
                return y * 12 + mo - 1, name
    return None, "unknown"


def month_index(s: pd.Series):
    u = {v: parse_month(v) for v in s.unique()}
    mi = s.map(lambda v: u[v][0])
    return pd.to_numeric(mi, errors="coerce"), s.map(lambda v: u[v][1])


def canon_sku(s: pd.Series) -> pd.Series:
    x = s.astype(str).str.strip().str.upper()
    parts = x.str.extract(r"^([A-Z]{3})[\s_\-]*(\d{1,3})$")
    out = parts[0] + "-" + parts[1].str.zfill(3)
    return out.where(parts[0].notna(), None)


def _key(v: str) -> str:
    return re.sub(r"\s+", " ", str(v).strip().casefold().replace("-", " "))


def _lookup(table: dict) -> dict:
    return {_key(a): canon for canon, alts in table.items() for a in [canon, *alts]}


_REGION, _CHANNEL = _lookup(C.REGIONS), _lookup(C.CHANNELS)


def canon_region(s: pd.Series) -> pd.Series:
    return s.map({v: _REGION.get(_key(v)) for v in s.unique()})


def canon_channel(s: pd.Series) -> pd.Series:
    return s.map({v: _CHANNEL.get(_key(v)) for v in s.unique()})


def _squeeze(v: str) -> str:
    v = re.sub(r"\binc\.?$", "", str(v).strip().casefold()).strip()
    return re.sub(r"[^a-z0-9&]", "", v)


def canon_customer(s: pd.Series, canon: list[str]):
    """Return (canonical name or None, how: exact | format | typo | none)."""
    sq = {_squeeze(c): c for c in canon}
    res = {}
    for v in s.unique():
        if v in canon:
            res[v] = (v, "exact")
        elif _squeeze(v) in sq:
            res[v] = (sq[_squeeze(v)], "format")
        else:
            hit = difflib.get_close_matches(_squeeze(v), list(sq), n=2, cutoff=0.82)
            ok = len(hit) == 1 or (len(hit) == 2 and difflib.SequenceMatcher(None, _squeeze(v), hit[0]).ratio()
                                   - difflib.SequenceMatcher(None, _squeeze(v), hit[1]).ratio() > 0.1)
            res[v] = (sq[hit[0]], "typo") if hit and ok else (None, "none")
    return s.map(lambda v: res[v][0]), s.map(lambda v: res[v][1])


def to_number(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.strip().str.replace(",", "", regex=False), errors="coerce")


def parse_ts(s: pd.Series) -> pd.Series:
    if int(pd.__version__.split(".")[0]) >= 2:
        return pd.to_datetime(s, errors="coerce", format="mixed")
    return pd.to_datetime(s, errors="coerce")


def read_text_csv(path) -> pd.DataFrame:
    """Everything as text. keep_default_na=False matters: the region code 'NA' must not become missing."""
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding=enc)
            df.columns = [str(c).strip() for c in df.columns]
            return df
        except UnicodeDecodeError:
            continue
    raise ValueError(f"cannot decode {path}")
