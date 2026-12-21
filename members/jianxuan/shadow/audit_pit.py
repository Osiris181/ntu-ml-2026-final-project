"""Point-in-time audit: perturb every raw input dated T and require features dated T to stay identical.

    .venv/bin/python -m members.jianxuan.shadow.audit_pit

For each builder, stock prices/volumes/institutional/technical fields, the global row and every FinMind row
dated T are scaled (x1.37 + 0.11, prices stay positive). Features on T must not move (no same-day use);
features on the next session must move (the perturbation reaches the pipeline, so the test is not vacuous).
Writes results/jianxuan_shadow/pit_audit.csv. Reads copies only; data_finmind/ is not modified.
"""
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from members.jianxuan.daily.daily_retrain import features_t1
from members.jianxuan.shadow.taiex import alerts, load_bars
from members.jianxuan.stage7.live_period import load_inputs
from members.jianxuan.stage8.s8_a_retail_flows import retail_features
from members.jianxuan.stage8.s8_b_twse_groups import twse_features
from members.jianxuan.stage8.s8_c_wyckoff import wyckoff_features
from members.jianxuan.stage9.common9 import futures_features, vol_features
from members.jianxuan.stage11.common import ROOT
from shared.data_loader import KEYS
from shared.features import build_f0_dataset

OUT = ROOT / "results/jianxuan_shadow/pit_audit.csv"
DATES = ["2026-06-15", "2026-11-25"]          # inside Phase 1, and the latest fully covered FinMind week
HISTORY_START = "2025-01-01"


def scale(frame, mask, skip):
    f = frame.copy()
    cols = [c for c in f.columns if c not in skip and pd.api.types.is_numeric_dtype(f[c])]
    f[cols] = f[cols].astype(float)
    f.loc[mask, cols] = f.loc[mask, cols] * 1.37 + 0.11
    return f


def finmind_copy(src, dest, day):
    for path in src.glob("*.csv"):
        f = pd.read_csv(path, dtype={"stock_id": str, "contract_date": str}, low_memory=False)
        if "date" in f:
            f = f[f.date >= HISTORY_START]
            f = scale(f, f.date.eq(day), {"stock_id", "date", "revenue_year", "revenue_month", "contract_date"})
        f.to_csv(dest / path.name, index=False)


def compare(base, moved, day, nxt, name):
    key = base.set_index(KEYS).sort_index()
    alt = moved.set_index(KEYS).sort_index().reindex(key.index)
    cols = [c for c in key.columns if pd.api.types.is_numeric_dtype(key[c])]
    rows = []
    for c in cols:
        a, b = key[c], alt[c]
        same = (a == b) | (a.isna() & b.isna()) | np.isclose(a, b, rtol=0, atol=1e-12, equal_nan=True)
        on_t = int((~same[key.index.get_level_values("date") == day]).sum())
        on_next = int((~same[key.index.get_level_values("date") == nxt]).sum())
        rows.append(dict(builder=name, feature=c, test_date=day.date(), changed_on_T=on_t, changed_on_next=on_next))
    return rows


def main():
    market, glob, _ = load_inputs(ROOT / "data", ROOT / "data_new")
    market = market[market.date >= HISTORY_START].reset_index(drop=True)
    glob = glob[glob.date >= HISTORY_START].reset_index(drop=True)
    rows = []
    for d in DATES:
        day = pd.Timestamp(d)
        nxt = market.date[market.date > day].min()
        m2 = scale(market, market.date.eq(day), set(KEYS))
        g2 = scale(glob, glob.date.eq(day), {"date"})
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            fa, fb = Path(a), Path(b)
            finmind_copy(ROOT / "data_finmind", fa, "__none__")
            finmind_copy(ROOT / "data_finmind", fb, d)
            builders = {
                "shared F0 (t-1, institutional t-2, strict-prior global)": lambda m, g, f: build_f0_dataset(m, g),
                "daily features_t1 (institutional t-1)": lambda m, g, f: features_t1(m, g),
                "retail margin/day-trade": lambda m, g, f: retail_features(m, f),
                "SBL/PER/dividend/no-sell flag": lambda m, g, f: twse_features(m, f),
                "Wyckoff": lambda m, g, f: wyckoff_features(m),
                "stock futures": lambda m, g, f: futures_features(m, None, f),
                "vol/gap": lambda m, g, f: vol_features(m, features_t1(m, g)),
            }
            for name, build in builders.items():
                try:
                    rows += compare(build(market, glob, fa), build(m2, g2, fb), day, nxt, name)
                except Exception as error:                     # report, do not hide
                    rows.append(dict(builder=name, feature=f"ERROR {type(error).__name__}: {error}", test_date=day.date()))
        bars = load_bars()
        b2 = bars.copy()
        b2.loc[day, ["open", "high", "low", "close"]] *= 1.37
        probe = pd.DatetimeIndex([day, nxt])
        x, y = alerts(probe, bars), alerts(probe, b2)
        for c in ["taiex_below_ema21", "taiex_ema21_slope", "drift", "bear", "bull"]:
            same = np.isclose(x[c], y[c], equal_nan=True)
            rows.append(dict(builder="TAIEX gate", feature=c, test_date=day.date(),
                             changed_on_T=int(not same[0]), changed_on_next=int(not same[1])))
    audit = pd.DataFrame(rows)
    audit.to_csv(OUT, index=False)
    summary = audit.groupby(["builder", "test_date"]).agg(
        features=("feature", "size"), leaking=("changed_on_T", lambda s: int((s > 0).sum())),
        reached_next=("changed_on_next", lambda s: int((s > 0).sum())))
    print(summary.to_string())
    bad = audit[audit.changed_on_T.fillna(0) > 0]
    print("features that move on T:" if len(bad) else "no feature moves on T", bad.to_string() if len(bad) else "")
    errors = audit[audit.feature.astype(str).str.startswith("ERROR")]
    if len(errors):
        print(errors.to_string())


if __name__ == "__main__":
    main()
