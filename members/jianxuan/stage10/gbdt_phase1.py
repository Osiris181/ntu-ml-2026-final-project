"""Stage 10: GBDT families (XGBoost / LightGBM / CatBoost, regression and ranking objectives) on the
Phase 1 frozen setup, scored on CV (selection) and on Phase 1 (report).

    uv run --with lightgbm --with catboost python -m members.jianxuan.stage10.gbdt_phase1 [--specs ...]
    -> results/jianxuan_stage10_v1/{cv,phase1}/<spec>.csv.gz   (skips specs already saved)

Setup = stage8/phase1_frozen_retail.py "retail" (best Phase 1 file so far, 0.002357 seed 42 top_half):
  inputs : alpha__top_half fields (F0 minus globals/day_of_week, + candlestick/VSA + relative) + 8-A margin/day-trade (t-1)
  inst.  : t-2 (team F0 rule)
  target : intraday return minus training-date mean, clipped +-0.04 (regressors);
           within-date decile (0..9) of that alpha (rankers, one query group per date)
CV     : the 3 protocol folds x 5 seeds, 50 target stocks; Phase 1: train 2020-01-01..2025-12-31 once per seed,
         predict the 50 x 84 template keys. Phase 1 prices were already seen in earlier stages: report only.
Spec settings were fixed before running; nothing is tuned here.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from members.jianxuan.final.cv import join_features
from members.jianxuan.final.features import prediction_features, training_features
from members.jianxuan.final.model import CONFIGS, RF_PARAMS, FinalPreprocessor, training_target
from members.jianxuan.stage7.live_period import load_inputs
from members.jianxuan.stage8.s8_a_retail_flows import DAYTRADE, MARGIN, retail_features
from shared.data_loader import KEYS, load_metadata
from shared.splits import E1_SEEDS, FOLDS, split_market
from shared.submission import load_submission_template

DATA, UPDATE, FINMIND = PROJECT_ROOT / "data", PROJECT_ROOT / "data_new", PROJECT_ROOT / "data_finmind"
TEMPLATE = PROJECT_ROOT / "sample_submission.csv"
OUTPUT = PROJECT_ROOT / "results/jianxuan_stage10_v1"
RETAIL = replace(CONFIGS["alpha__top_half"], extra=CONFIGS["alpha__top_half"].extra + MARGIN + DAYTRADE)
THREADS = 8

SPECS = {
    "rf": ("rf", {}),
    # XGBoost, regression on alpha: shallow, slow, column/row subsampled
    "xgb_d4": ("xgb", dict(n_estimators=800, learning_rate=0.02, max_depth=4, min_child_weight=200, subsample=0.7,
                           colsample_bytree=0.5, reg_lambda=5.0, tree_method="hist")),
    "xgb_d6": ("xgb", dict(n_estimators=600, learning_rate=0.02, max_depth=6, min_child_weight=400, subsample=0.7,
                           colsample_bytree=0.5, reg_lambda=5.0, tree_method="hist")),
    # LightGBM / CatBoost: the Stage 9 settings, now on the Phase 1 setup
    "lgbm_a": ("lgbm", dict(n_estimators=600, learning_rate=0.02, num_leaves=31, min_child_samples=400, subsample=0.7,
                            subsample_freq=1, colsample_bytree=0.5, reg_lambda=5.0)),
    "lgbm_b": ("lgbm", dict(n_estimators=800, learning_rate=0.02, num_leaves=7, min_child_samples=1000, subsample=0.7,
                            subsample_freq=1, colsample_bytree=0.5, reg_lambda=5.0)),
    "lgbm_huber": ("lgbm", dict(objective="huber", alpha=0.02, n_estimators=600, learning_rate=0.02, num_leaves=15,
                                min_child_samples=600, subsample=0.7, subsample_freq=1, colsample_bytree=0.5,
                                reg_lambda=5.0)),
    "cat_a": ("cat", dict(iterations=800, depth=6, learning_rate=0.03, l2_leaf_reg=5.0, rsm=0.5)),
    # Ranking objectives: one query per date, aligned with top_half
    "xgb_rank": ("xgb_rank", dict(objective="rank:pairwise", n_estimators=600, learning_rate=0.03, max_depth=4,
                                  min_child_weight=50, subsample=0.7, colsample_bytree=0.5, reg_lambda=5.0,
                                  tree_method="hist")),
    "lgbm_rank": ("lgbm_rank", dict(objective="lambdarank", n_estimators=600, learning_rate=0.02, num_leaves=15,
                                    min_child_samples=400, subsample=0.7, subsample_freq=1, colsample_bytree=0.5,
                                    reg_lambda=5.0, lambdarank_truncation_level=100, label_gain=list(range(10)))),
    "cat_rank": ("cat_rank", dict(loss_function="YetiRank", iterations=800, depth=6, learning_rate=0.03,
                                  l2_leaf_reg=5.0)),
}


def decile_labels(train: pd.DataFrame, alpha: np.ndarray) -> np.ndarray:
    rank = pd.Series(alpha, index=train.index).groupby(train["date"]).rank(pct=True, method="first")
    return np.minimum((rank * 10).astype(int), 9).to_numpy()


def fit_predict(spec: str, train: pd.DataFrame, rows: pd.DataFrame, seed: int) -> np.ndarray:
    kind, params = SPECS[spec]
    train = train.sort_values(["date", "stock_id"]).reset_index(drop=True)
    alpha, _ = training_target(train, RETAIL)
    pre = FinalPreprocessor(RETAIL.extra, RETAIL.drop).fit(train)
    x, xp = pre.transform(train).to_numpy(np.float32), pre.transform(rows).to_numpy(np.float32)
    group = train.groupby("date", sort=False).size().to_numpy()
    if kind == "rf":
        return RandomForestRegressor(**RF_PARAMS, random_state=seed).fit(x, alpha).predict(xp)
    if kind == "xgb":
        from xgboost import XGBRegressor
        return XGBRegressor(**params, random_state=seed, n_jobs=THREADS).fit(x, alpha).predict(xp)
    if kind == "xgb_rank":
        from xgboost import XGBRanker
        m = XGBRanker(**params, random_state=seed, n_jobs=THREADS)
        return m.fit(x, decile_labels(train, alpha), group=group).predict(xp)
    if kind == "lgbm":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(**params, random_state=seed, n_jobs=THREADS, verbose=-1).fit(x, alpha).predict(xp)
    if kind == "lgbm_rank":
        from lightgbm import LGBMRanker
        m = LGBMRanker(**params, random_state=seed, n_jobs=THREADS, verbose=-1)
        return m.fit(x, decile_labels(train, alpha), group=group).predict(xp)
    if kind in ("cat", "cat_rank"):
        from catboost import CatBoostRanker, CatBoostRegressor, Pool
        common = dict(random_seed=seed, thread_count=THREADS, verbose=0, allow_writing_files=False)
        if kind == "cat":
            return CatBoostRegressor(**params, **common).fit(x, alpha).predict(xp)
        gid = train["date"].factorize()[0]
        m = CatBoostRanker(**params, **common).fit(Pool(x, decile_labels(train, alpha), group_id=gid))
        return m.predict(xp)
    raise ValueError(kind)


def load_all():
    target_ids, _ = load_metadata(DATA)
    market, features = training_features(DATA)
    features = features.merge(retail_features(market, FINMIND), on=KEYS, how="left", validate="one_to_one")
    live_market, _, _ = load_inputs(DATA, UPDATE)
    pred_features = prediction_features(DATA, UPDATE, TEMPLATE).merge(
        retail_features(live_market, FINMIND), on=KEYS, how="left", validate="one_to_one")
    ids, dates = load_submission_template(TEMPLATE, target_ids)
    keys = pd.MultiIndex.from_product([ids, pd.to_datetime(dates)], names=KEYS).to_frame(index=False)
    p1 = join_features(keys, pred_features, KEYS)
    p1_train = join_features(market.loc[market["date"].between("2020-01-01", "2025-12-31")], features,
                             KEYS + ["etl:adj_open", "etl:adj_close"])
    return target_ids, market, features, p1, p1_train


def main(specs: list[str]) -> None:
    (OUTPUT / "cv").mkdir(parents=True, exist_ok=True)
    (OUTPUT / "phase1").mkdir(parents=True, exist_ok=True)
    todo = [s for s in specs if not ((OUTPUT / "cv" / f"{s}.csv.gz").exists()
                                     and (OUTPUT / "phase1" / f"{s}.csv.gz").exists())]
    print("to run:", todo, flush=True)
    if not todo:
        return
    target_ids, market, features, p1, p1_train = load_all()
    folds = []
    for fold in FOLDS:
        tr, va = split_market(market, target_ids, fold)
        folds.append((fold.name, join_features(tr, features, KEYS + ["etl:adj_open", "etl:adj_close"]),
                      join_features(va, features, KEYS)))
    for spec in todo:
        cv, ph = [], []
        for seed in E1_SEEDS:
            for name, train, valid in folds:
                t0 = time.perf_counter()
                cv.append(valid[KEYS].assign(fold=name, seed=seed, score=fit_predict(spec, train, valid, seed)))
                print(f"{spec:11s} {name} seed {seed:3d} {time.perf_counter() - t0:6.1f}s", flush=True)
            t0 = time.perf_counter()
            ph.append(p1[KEYS].assign(seed=seed, score=fit_predict(spec, p1_train, p1, seed)))
            print(f"{spec:11s} phase1 seed {seed:3d} {time.perf_counter() - t0:6.1f}s", flush=True)
        pd.concat(cv).to_csv(OUTPUT / "cv" / f"{spec}.csv.gz", index=False)
        pd.concat(ph).to_csv(OUTPUT / "phase1" / f"{spec}.csv.gz", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--specs", nargs="+", default=list(SPECS), choices=list(SPECS))
    main(parser.parse_args().specs)
