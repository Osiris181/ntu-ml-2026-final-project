"""Extend the TAIEX OHLC series past the frozen 11/27 cache and compute bear/bull gate alerts.

    .venv/bin/python -m members.jianxuan.shadow.taiex fetch     # download new months, log UTC time + SHA-256
    .venv/bin/python -m members.jianxuan.shadow.taiex check     # verify against the frozen Phase B inputs

The frozen Phase B inputs (results/jianxuan_stage11_ema_inputs, results/jianxuan_stage11_ema) are read only.
New monthly JSON responses are stored once per download under results/jianxuan_shadow/taiex_monthly/.
"""
import argparse
import csv
from datetime import date, datetime, timezone
import hashlib
import json
import time
from urllib.request import urlopen

import numpy as np
import pandas as pd

from members.jianxuan.stage11.ema.features import geometry
from members.jianxuan.stage11.ema.fetch_taiex import BASE, validate
from members.jianxuan.stage11.common import ROOT

FROZEN = ROOT / "results/jianxuan_stage11_ema_inputs/taiex.csv"
FROZEN_INDEX = ROOT / "results/jianxuan_stage11_ema/index_features.csv"
OUT = ROOT / "results/jianxuan_shadow"
MONTHLY = OUT / "taiex_monthly"
MANIFEST = OUT / "taiex_manifest.csv"
BARS = OUT / "taiex.csv"
FIRST_NEW_MONTH = (2026, 11)          # re-fetch November: the frozen cache stops on 11/27
SHIFT = 0.0005


def months(until):
    y, m = FIRST_NEW_MONTH
    while (y, m) <= (until.year, until.month):
        yield y, m
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def fetch():
    MONTHLY.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    new = []
    for y, m in months(now.date()):
        url = f"{BASE}?date={y}{m:02d}01&response=json"
        for attempt in range(3):
            try:
                with urlopen(url, timeout=20) as response:
                    body = response.read()
                break
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(1 + attempt)
        rows = validate_open(body, y, m)
        stamp = datetime.now(timezone.utc)
        digest = hashlib.sha256(body).hexdigest()
        (MONTHLY / f"{y}{m:02d}_{stamp:%Y%m%dT%H%M%SZ}.json").write_bytes(body)
        record = dict(month=f"{y}{m:02d}", url=url, sha256=digest, retrieved_utc=stamp.isoformat(),
                      rows=len(rows), last_session=rows[-1][0])
        write_row(MANIFEST, record)
        new.extend(rows)
        time.sleep(.2)
    frozen = pd.read_csv(FROZEN, parse_dates=["date"])
    fresh = pd.DataFrame(new, columns=["date", "open", "high", "low", "close"]).assign(date=lambda f: pd.to_datetime(f.date))
    overlap = frozen.merge(fresh, on="date", suffixes=("", "_new"))
    for k in ("open", "high", "low", "close"):
        if not np.array_equal(overlap[k].to_numpy(), overlap[k + "_new"].to_numpy()):
            raise ValueError(f"TWSE revised {k} inside the frozen window; inspect before use")
    bars = pd.concat([frozen, fresh[fresh.date > frozen.date.max()]]).sort_values("date")
    if not bars.date.is_unique:
        raise ValueError("Duplicate sessions")
    bars.to_csv(BARS, index=False, date_format="%Y-%m-%d")
    print(f"{len(overlap)} overlapping sessions identical; bars {bars.date.min():%Y-%m-%d}..{bars.date.max():%Y-%m-%d}")


def validate_open(body, year, month):
    """fetch_taiex.validate, without its fixed 11/27 end date."""
    import members.jianxuan.stage11.ema.fetch_taiex as frozen
    saved = frozen.END
    try:
        frozen.END = date(2100, 1, 1)
        return validate(body, year, month)
    finally:
        frozen.END = saved


def write_row(path, record):
    exists = path.exists()
    with path.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(record))
        if not exists:
            writer.writeheader()
        writer.writerow(record)


def load_bars(path=None):
    path = path or (BARS if BARS.exists() else FROZEN)
    bars = pd.read_csv(path, parse_dates=["date"]).set_index("date").sort_index()
    if not bars.index.is_unique or not (bars[["open", "high", "low", "close"]] > 0).all().all():
        raise ValueError("Invalid TAIEX bars")
    return bars


def bar_fields(bars):
    """Per-session index fields; identical to Phase B plus the pre-registered mirror `support`."""
    g = geometry(bars).filter(regex="^taiex_")
    ema = bars.close.ewm(span=21, adjust=False, min_periods=21).mean()
    slope = g.taiex_ema21_slope
    support = (slope > 0) & (bars.low <= ema * 1.005) & (bars.close > bars.open) & (bars.close > ema)
    g["taiex_ema21_support"] = support.astype(float).where(slope.notna())
    g["drift"] = (bars.close / bars.open - 1).rolling(5).mean()
    return g


def course_sessions(bars=None):
    """Trading sessions: course dates with real prices plus TWSE index sessions.

    -1 placeholder rows are not sessions by themselves (9/25 and 9/28 were typhoon closures), but a
    placeholder date that TWSE confirms with an index bar is (for example 12/01 before the course update).
    """
    days = set()
    for folder in ("data/market", "data_new/market"):
        for f in sorted((ROOT / folder).glob("*.csv")):
            d = pd.read_csv(f, usecols=["date", "etl:adj_open"])
            days |= set(d.date[d["etl:adj_open"] > 0])
    bars = load_bars() if bars is None else bars
    return pd.DatetimeIndex(sorted(pd.to_datetime(list(days)).union(bars.index)))


def alerts(dates, bars=None):
    """bear / bull flag for each prediction date from the latest TAIEX session strictly before it.

    A date whose latest bar is older than the previous course session is stale: flags become NaN.
    """
    bars = load_bars() if bars is None else bars
    fields = bar_fields(bars)
    dates = pd.DatetimeIndex(pd.to_datetime(dates)).unique().sort_values()
    table = pd.merge_asof(pd.DataFrame({"date": dates}), fields.rename_axis("source_date").reset_index(),
                          left_on="date", right_on="source_date", direction="backward", allow_exact_matches=False)
    sessions = course_sessions(bars)
    previous = pd.Series([sessions[sessions < d].max() if (sessions < d).any() else pd.NaT for d in dates])
    table["stale"] = table.source_date.isna() | table.source_date.lt(previous)
    below = table.taiex_below_ema21
    table["bear"] = (below.eq(1) & ((table.taiex_ema21_slope.lt(0) & table.taiex_ema21_rejection.eq(1))
                                    | table.drift.lt(0))).astype(float)
    table["bull"] = (below.eq(0) & ((table.taiex_ema21_slope.gt(0) & table.taiex_ema21_support.eq(1))
                                    | table.drift.gt(0))).astype(float)
    table.loc[table.stale, ["bear", "bull"]] = np.nan
    return table.set_index("date")


def check():
    """The extended series must reproduce the frozen Phase B index features and bear gate exactly."""
    frozen = pd.read_csv(FROZEN_INDEX, parse_dates=["date", "source_date"]).set_index("date")
    mine = alerts(frozen.index)
    cols = ["taiex_below_ema21", "taiex_distance", "taiex_ema21_slope", "taiex_ema21_rejection"]
    both = frozen[cols].join(mine[cols].add_suffix("_new"))
    for c in cols:
        a, b = both[c].to_numpy(), both[c + "_new"].to_numpy()
        if not np.allclose(a, b, equal_nan=True, rtol=0, atol=1e-12):
            raise ValueError(f"{c} differs from the frozen index features")
    # remote_b.gate_alert needs torch; compare with the alert it baked into the returned Phase B scores.
    parts = sorted((ROOT / "results/jianxuan_stage11_v1/scores").glob("*.pkl"))
    saved = pd.concat(pd.read_pickle(p) for p in parts)
    saved["date"] = pd.to_datetime(saved.date)
    ref = (saved.rf - saved.gate_shrink).groupby(saved.date).mean().round(9).eq(SHIFT)
    ours = mine.reindex(ref.index).bear if ref.index.isin(mine.index).all() else alerts(ref.index).bear
    if not ours.eq(1).equals(ref):
        raise ValueError("bear alert differs from the Phase B gate_shrink scores")
    print(f"index features identical on {len(both)} dates; bear alert identical on {len(ref)} Phase B dates "
          f"({len(parts)} score files)")
    tail = alerts(pd.date_range("2026-11-16", datetime.now().date(), freq="B"))
    print(tail[["source_date", "taiex_below_ema21", "taiex_ema21_slope", "drift", "bear", "bull", "stale"]].to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["fetch", "check"])
    {"fetch": fetch, "check": check}[p.parse_args().action]()
