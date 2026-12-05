"""Phase 2 daily file for retail α RF: gate_shrink (recommended) or natural, one prediction date per run.

Merges the one-off scripts used on 12/02, 12/03 (gate_shrink) and 12/04 (natural), which lived only in /tmp
(`gate1202_*.py`, `gate1203_*.py`, `rf1204_*.py`). Model, features, gate and checks are unchanged; only the
dates, directories and template became arguments.

Run from the repository root, after the course data in data_new/ contains the training end date:

    .venv/bin/python -m members.jianxuan.shadow.daily.gate_shrink_daily fetch   --day 2026-12-08
    .venv/bin/python -m members.jianxuan.shadow.daily.gate_shrink_daily gate    --day 2026-12-08
    .venv/bin/python -m members.jianxuan.shadow.daily.gate_shrink_daily predict --day 2026-12-08 \\
        --prev-inputs results/jianxuan_daily/2026-12-05/inputs --template path/to/sample_submission.csv

- train end = the last session before --day in data_new/ (override with --train-end).
- fetch: TWSE TAIEX monthly OHLC (month of train end and the month before) and FinMind margin / day-trade rows
  for the train end date, cached as raw JSON in <out>/inputs/raw (existing files are kept).
- gate: bear = below_ema21 & ((ema21_slope < 0 & rejection) | drift5 < 0) on TAIEX up to train end
  (shadow/PREREG.md). gate_shrink: 1 if α > 0.0005·bear, plus the three highest α; natural: 1 if α > 0.
- predict: appends the new margin / day-trade rows to --prev-inputs (whose last date must be the session before
  train end), retrains 5 seeds of RandomForestRegressor on all history to train end, writes
  Phase2_<day>_<rule>.csv in template order, scores.csv and gate.json (or run.json) to <out>.

Writes only under results/ (gitignored). Never writes submissions/.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import json
import time
from datetime import date
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import pandas as pd

from members.jianxuan.stage10.check_submission import read_session_csv
from members.jianxuan.stage11 import daily_sbl_wyckoff_1201 as daily
from members.jianxuan.stage11.ema import fetch_taiex
from members.jianxuan.stage11.ema.features import geometry

ROOT = Path(__file__).resolve().parents[4]
SHIFT = 0.0005
FLOOR = 3
TAIEX_URL = "https://www.twse.com.tw/rwd/zh/TAIEX/MI_5MINS_HIST?date={}01&response=json"
FINMIND = "https://api.finmindtrade.com/api/v4/data?"
DATASETS = [("margin", "TaiwanStockMarginPurchaseShortSale"), ("daytrade", "TaiwanStockDayTrading")]


def sessions():
    market, _, _ = daily.load_inputs(ROOT / "data", ROOT / "data_new")
    return sorted(pd.to_datetime(market.date.unique()))


def resolve(args):
    day = pd.Timestamp(args.day)
    days = sessions()
    end = pd.Timestamp(args.train_end) if args.train_end else max(d for d in days if d < day)
    if end not in days or end >= day:
        raise SystemExit(f"train end {end.date()} is not a session before {day.date()} in data/ + data_new/")
    out = Path(args.out) if args.out else ROOT / f"results/jianxuan_daily/{day:%Y-%m-%d}"
    return day, end, days, out


def months(end):
    first = end.replace(day=1)
    return [(first - pd.DateOffset(months=1)).strftime("%Y%m"), first.strftime("%Y%m")]


def fetch_json(path, url):
    if path.exists():
        return
    for attempt in range(3):
        try:
            raw = urlopen(url, timeout=25).read()
            body = json.loads(raw)
            assert body.get("stat") == "OK" or body.get("status") == 200, str(body)[:200]
            path.write_bytes(raw)
            return
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2)


def fetch(args):
    _, end, _, out = resolve(args)
    raw = out / "inputs/raw"
    raw.mkdir(parents=True, exist_ok=True)
    for month in months(end):
        fetch_json(raw / f"{month}.json", TAIEX_URL.format(month))
    ids = json.loads((ROOT / "data/info.json").read_text())["Top100@Y"]
    day = f"{end:%Y-%m-%d}"
    for i, sid in enumerate(ids):
        for name, dataset in DATASETS:
            fetch_json(raw / f"{name}_{sid}.json",
                       FINMIND + urlencode(dict(dataset=dataset, data_id=sid, start_date=day, end_date=day)))
        if i % 20 == 19:
            print(i + 1, flush=True)
    print(f"raw inputs for train end {day} in {raw}")


def gate(end, raw, history):
    fetch_taiex.END = end.date()
    rows = []
    for month in months(end):
        rows += fetch_taiex.validate((raw / f"{month}.json").read_bytes(), int(month[:4]), int(month[4:]))
    hist = pd.read_csv(history)
    extra = pd.DataFrame(rows, columns=hist.columns)
    bars = pd.concat([hist, extra[extra.date > hist.date.max()]]).set_index("date").sort_index()
    assert bars.index.is_unique and bars.index[-1] == f"{end:%Y-%m-%d}", bars.index[-3:]
    f = geometry(bars).iloc[-1]
    drift = (bars.close / bars.open - 1).tail(5).mean()
    assert np.isfinite([f.taiex_below_ema21, f.taiex_ema21_slope, f.taiex_ema21_rejection, drift]).all()
    alert = bool(f.taiex_below_ema21 and ((f.taiex_ema21_slope < 0 and f.taiex_ema21_rejection) or drift < 0))
    return dict(source_date=f"{end:%Y-%m-%d}", alert=alert, threshold=SHIFT if alert else 0.0,
                below=float(f.taiex_below_ema21), slope=float(f.taiex_ema21_slope),
                rejection=float(f.taiex_ema21_rejection), drift=float(drift))


def show_gate(args):
    _, end, _, out = resolve(args)
    print(json.dumps(gate(end, out / "inputs/raw", Path(args.taiex_history)), indent=2))


def predict(args):
    day, end, days, out = resolve(args)
    raw, inputs = out / "inputs/raw", out / "inputs"
    targets, ids = daily.load_metadata(ROOT / "data")
    previous = days[days.index(end) - 1]
    coverage = {}
    for name in ("margin", "daytrade"):
        old = pd.read_csv(Path(args.prev_inputs) / f"{name}.csv", dtype={"stock_id": str})
        if old.date.max() != f"{previous:%Y-%m-%d}":
            raise SystemExit(f"{args.prev_inputs}/{name}.csv ends {old.date.max()}, expected {previous.date()}; "
                             "run the missing days first")
        records = []
        for sid in ids:
            rows = json.loads((raw / f"{name}_{sid}.json").read_text())["data"]
            assert all(str(r["stock_id"]) == sid and r["date"] == f"{end:%Y-%m-%d}" for r in rows)
            records.extend(rows)
        new = pd.DataFrame(records)
        missing = sorted(set(targets) - set(new.stock_id))
        coverage[name] = dict(rows=len(new), missing_target=missing)
        assert len(new) > 0 and (name != "margin" or not missing)
        full = pd.concat([old, new[old.columns]], ignore_index=True)
        assert not full.duplicated(["stock_id", "date"]).any()
        full.to_csv(inputs / f"{name}.csv", index=False)

    meta = gate(end, raw, Path(args.taiex_history)) if args.rule == "gate_shrink" else None
    threshold = meta["threshold"] if meta else 0.0

    market, glob, targets = daily.load_inputs(ROOT / "data", ROOT / "data_new")
    market, glob = market[market.date <= end], glob[glob.date <= end]
    assert daily.check_inputs(market, glob, targets, day, False) == end
    assert set(market.loc[market.date == end, "stock_id"]) == set(ids)
    extended = daily.add_all_stock_keys(market, [f"{day:%Y-%m-%d}"], ids)
    spec = daily.SPECS["base"]
    features = daily.build_features(extended, glob, set(spec.groups), inputs)
    train = daily.join_features(market, features, daily.KEYS + [daily.OPEN, daily.CLOSE])
    test = features[(features.date == day) & features.stock_id.isin(targets)].sort_values("stock_id")
    assert list(test.stock_id) == sorted(targets)
    x, xt = daily.matrices(train, test, spec.extra())
    y, _ = daily.training_target(train, daily.BASE)
    scores = test[daily.KEYS].copy()
    seeds = list(map(str, daily.E1_SEEDS))
    for seed in daily.E1_SEEDS:
        rf = daily.RandomForestRegressor(**(daily.RF_PARAMS | {"n_jobs": args.jobs}), random_state=seed)
        scores[str(seed)] = rf.fit(x, y).predict(xt)
        print("fit", seed, flush=True)
    scores["mean_alpha"] = scores[seeds].mean(axis=1)
    assert np.isfinite(scores[seeds]).all().all()
    long = scores.mean_alpha > threshold
    if args.rule == "gate_shrink":
        long |= scores.mean_alpha.rank(ascending=False, method="first") <= FLOOR
    scores["predicted_y"] = long.astype(int)

    order = pd.read_csv(args.template, dtype=str).id
    assert set(order) == set(targets) and len(order) == 50
    label = "gate_shrink" if args.rule == "gate_shrink" else "retail_alpha_RF_natural"
    path = out / f"Phase2_{day:%Y-%m-%d}_{label}.csv"
    col = f"{day:%Y-%m-%d}"
    sub = scores.set_index("stock_id").loc[order, "predicted_y"].rename(col).rename_axis("id").reset_index()
    assert len(sub) == 50 and sub[col].isin([0, 1]).all()
    scores.to_csv(out / "scores.csv", index=False)
    sub.to_csv(path, index=False)
    print("csv rows", len(read_session_csv(path, col, "Submission")), "longs", sub[col].sum())
    if meta:
        (out / "gate.json").write_text(json.dumps(meta | dict(coverage=coverage), indent=2))
    else:
        (out / "run.json").write_text(json.dumps(dict(method="retail_alpha_rf_natural", train_end=f"{end:%Y-%m-%d}",
                                                      prediction_date=col, seeds=list(daily.E1_SEEDS), threshold=0,
                                                      coverage=coverage), indent=2))
    print(path)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("action", choices=["fetch", "gate", "predict"])
    p.add_argument("--day", required=True, help="prediction date YYYY-MM-DD")
    p.add_argument("--train-end", help="default: last session before --day in data/ + data_new/")
    p.add_argument("--out", help="default: results/jianxuan_daily/<day>")
    p.add_argument("--rule", choices=["gate_shrink", "natural"], default="gate_shrink")
    p.add_argument("--prev-inputs", help="directory with margin.csv / daytrade.csv through the session before train end")
    p.add_argument("--template", default=str(ROOT / "sample_submission.csv"), help="that session's official template")
    p.add_argument("--taiex-history", default=str(fetch_taiex.OUT / "taiex.csv"))
    p.add_argument("--jobs", type=int, default=3)
    args = p.parse_args()
    if args.action == "predict" and not args.prev_inputs:
        p.error("predict needs --prev-inputs")
    {"fetch": fetch, "gate": show_gate, "predict": predict}[args.action](args)


if __name__ == "__main__":
    main()
