"""Registered Stage 11 literature Phase A fits and score manifests."""
from pathlib import Path
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from shared.splits import E1_SEEDS
from members.jianxuan.final.model import RF_PARAMS, training_target
from members.jianxuan.stage8.s8_c_wyckoff import WYCKOFF, wyckoff_features
from members.jianxuan.stage9.common9 import FINMIND, FUTURES, futures_features
from members.jianxuan.stage11.common import BASE, CLOSE, KEYS, OPEN, OUT, ROOT, inputs, matrices, save, windows
from members.jianxuan.stage11.features_s11 import STRUCTURE, TUG, make_features

DEST = ROOT / "results/jianxuan_stage11_literature"
SEED_KEYS = [*KEYS, "seed"]


def original_predictions():
    parts = []
    for name, source in [("rf", "base"), ("wyckoff", "wyckoff"), ("futures", "futures")]:
        path = ROOT / "results/jianxuan_stage9_cv_v1/preds" / f"{source}.csv.gz"
        pred = pd.read_csv(path, parse_dates=["date"], dtype={"stock_id":str}).set_index(SEED_KEYS, verify_integrity=True)
        parts.append(pred.score.rename(name))
    return pd.concat(parts, axis=1, join="outer").reset_index()


def scores(name, columns, label, train, valid, dest=DEST, n_jobs=8):
    work = dest / "parts" / label
    work.mkdir(parents=True, exist_ok=True)
    x, xt = matrices(train, valid, columns)
    y, _ = training_target(train, BASE)
    parts = []
    for seed in E1_SEEDS:
        path = work / f"{name}_{seed}.pkl"
        if not path.exists():
            model = RandomForestRegressor(**(RF_PARAMS | {"n_jobs": n_jobs}), random_state=seed)
            score = model.fit(x, y).predict(xt)
            save(valid[KEYS].assign(seed=seed, **{name: score}), path)
        parts.append(pd.read_pickle(path))
    print(label, name, flush=True)
    return pd.concat(parts, ignore_index=True)


def main(output=DEST, n_jobs=8, finalize=True):
    market, features, targets = inputs()
    dates = pd.DatetimeIndex(sorted(market.date.unique()))
    original = original_predictions()
    full = features.merge(make_features(market), on=KEYS, validate="one_to_one")
    full = full.merge(wyckoff_features(market), on=KEYS, validate="one_to_one")
    full = full.merge(market[KEYS+[OPEN,CLOSE]], on=KEYS, validate="one_to_one").sort_values(["date","stock_id"])
    full["r"] = (full[CLOSE]-full[OPEN])/full[OPEN]
    full["alpha"] = full.r-full.groupby("date").r.transform("mean")
    full["rank_atr"] = full.groupby("date").atr_normalized.rank(pct=True)
    idx = pd.read_csv(ROOT/"results/jianxuan_stage11_ema/index_features.csv",parse_dates=["date"]).set_index("date")
    full["bear"] = full.date.map(idx.taiex_below_ema21)
    schedules = list(windows(dates))
    tasks = [(f"original_{year}",dates[dates<test.min()][-1],test) for year,_,test in schedules[:3]]
    tasks += [(f"purged_{k}" if k.isdigit() else k, end, test) for k,end,test in schedules]
    dest = output / ("scores" if finalize else "scores_A")
    dest.mkdir(parents=True, exist_ok=True)
    historic_fut = futures_features(market, features)
    for label, end, test in tasks:
        path = dest / f"{label}.pkl"
        if path.exists():
            continue
        future_data = historic_fut
        if test.max() > pd.Timestamp("2026-11-20"):
            folder = DEST / "inputs"
            if not (folder/"futures.csv").exists():
                raise FileNotFoundError("Recent futures supplement required in " + str(folder))
            future_data = futures_features(market, features, folder)
            for day in test:
                if not future_data.loc[future_data.date.eq(day), "fut_volume_ratio"].notna().any():
                    raise ValueError(f"Missing day-session futures before {day}")
        data = full.merge(future_data,on=KEYS,validate="one_to_one")
        train = data.loc[data.date<=end]
        valid = data.loc[data.date.isin(test)&data.stock_id.isin(targets)]
        if label.startswith("original_"):
            panel = original[original.date.isin(test)].copy()
        else:
            key = label.removeprefix("purged_")
            frames = []
            for seed in E1_SEEDS:
                cache = pd.read_pickle(OUT/"parts"/key/f"controls_{seed}.pkl")
                frames.append(cache.loc[cache.stock_id.isin(targets),KEYS+["rf"]].assign(seed=seed))
            panel = pd.concat(frames)
        for name, cols in [("tug",TUG),("structure",STRUCTURE),("wyckoff",WYCKOFF),("futures",FUTURES)]:
            if name not in panel:
                panel = panel.merge(scores(name,cols,label,train,valid,output,n_jobs),on=SEED_KEYS,validate="one_to_one")
        panel["multiview"] = (panel.rf + panel.wyckoff + panel.tug)/3
        panel["two_view"] = (panel.rf + panel.wyckoff)/2
        panel = panel.merge(valid[KEYS+["r","alpha","bear","rank_atr"]],on=KEYS,validate="many_to_one")
        if len(panel)!=5*len(valid) or not np.isfinite(panel.drop(columns=SEED_KEYS)).all().all():
            raise ValueError(f"Incomplete {label} scores")
        save(panel.sort_values(["date","stock_id","seed"]),path)
        print(label, "saved",flush=True)
    from members.jianxuan.stage11.literature.stats import finish
    if finalize:
        finish(output)

if __name__ == "__main__":
    main()
