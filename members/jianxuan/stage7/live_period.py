"""Stage 7: every model and experiment trained on data through 2026-08-31, scored on the live period.

    uv run python -m members.jianxuan.stage7.live_period --update-dir data_11_13     # ~45 min -> results/jianxuan_stage7_v1/

Question (from the user): if each model / experiment had been trained on all data through August
and then used every day since 2026-09-01, which would have the best average score so far?

Setup, identical for every row of the table:
  training rows : all 100 stocks, 2020-01-02 .. 2026-08-31 (labels from the original supplied data)
  scored rows   : the 50 target stocks, every session from 2026-09-01 to the last session in the update
  features      : built once from original + updated inputs with the same code as Stages 1-6
  seeds         : 42, 64, 128, 256, 512 (deterministic models repeat); the table averages the seeds
  rules         : natural (predicted return > 0; classifier p > 0.5) and top_half (25 ones per day)
This is a REPORT, not a selection step: the protocol forbids tuning from Phase 2 feedback, and the
live period is short (about 50 sessions; one day's score has a std of about 0.004). Training through
August includes the Jan-May 2026 holdout rows, so nothing here is a holdout evaluation either.
Not included: 2-1 (permutation pruning; needs its own inner importance run) and 鄭振慈's LSTM
(needs torch, not a project dependency). TSFM can be added with --with-tsfm under
`uv run --with chronos-forecasting`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from dataclasses import replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor

from members.jianxuan.final.cv import join_features
from members.jianxuan.final.features import add_alpha_features, clean_update
from members.jianxuan.final.model import CONFIGS, RF_PARAMS, FinalPreprocessor, intraday_returns, top_half_by_day, training_target
from members.jianxuan.stage1.s1_1_vol_target import vol_target
from members.jianxuan.stage2.s2_1_permutation_prune import fit_scores
from members.jianxuan.stage2.s2_2_collinearity_prune import collinear_fields
from members.jianxuan.stage3.s3_1_institutional_5d import NEW_FIELDS as INST5, institutional_5d
from members.jianxuan.stage3.s3_2_risk_profile import NEW_FIELDS as RISK, risk_profile
from members.jianxuan.stage3.s3_3_dealer_flows import NEW_FIELDS as DEALER, dealer_flows
from members.jianxuan.stage3.s3_4_futures_kospi import NEW_FIELDS as FUTK, futures_kospi
from members.jianxuan.stage4.s4_4_mlp_blend import MLP_PARAMS, TARGET_SCALE
from members.jianxuan.stage5.s5_d_institutional_t1 import features_with_lag
from members.zhenci.e1.train_e1 import NUM_BOOST_ROUND, PARAMS as XGB_PARAMS
from shared.data_loader import KEYS, load_global, load_market, load_metadata
from shared.features import build_f0_dataset
from shared.preprocessing import F0_FEATURES, BaselinePreprocessor
from shared.splits import E1_SEEDS
from shared.updated_features import combine_feature_history, load_updated_market

TRAIN_END = pd.Timestamp("2026-08-31")
E3_RULE = {"negative": 0.525, "nonnegative": 0.475, "missing": 0.5}   # 鄭振慈's CV-selected E3 rule (verified
#                                                                       to reproduce the saved e3 column exactly)
INSTITUTIONAL_PREFIXES = ("foreign_investors_shareholding", "institutional_investors_trading_summary")


def load_inputs(data_dir: Path, update_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Original + update market/global, with update placeholders (-1) treated as missing."""
    target_ids, stock_ids = load_metadata(data_dir)
    up_market, up_global = clean_update(load_updated_market(update_dir, stock_ids), load_global(update_dir))
    inst = [c for c in up_market.columns if c.startswith(INSTITUTIONAL_PREFIXES)]
    up_market[inst] = up_market[inst].mask(up_market[inst].eq(-1))    # not yet published (latest session only)
    up_global["TX_OI"] = up_global["TX_OI"].mask(up_global["TX_OI"].eq(-1))
    market, global_data = combine_feature_history(load_market(data_dir), up_market, load_global(data_dir), up_global)
    return market.sort_values(["date", "stock_id"]).reset_index(drop=True), global_data, target_ids


def split(market: pd.DataFrame, features: pd.DataFrame, target_ids: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    prices = KEYS + ["etl:adj_open", "etl:adj_close"]
    train = join_features(market.loc[market["date"] <= TRAIN_END], features, prices)
    test = join_features(market.loc[(market["date"] > TRAIN_END) & market["stock_id"].isin(target_ids)], features, prices)
    return train, test


def forest(config_id: str, extra: tuple[str, ...] = ()):
    config = replace(CONFIGS[config_id], extra=CONFIGS[config_id].extra + extra)
    return lambda train, test, seed: fit_scores(train, test, seed, config)(test)


def collinear(config_id: str):
    cache = {}

    def run(train, test, seed):
        if "drop" not in cache:
            cache["drop"], _ = collinear_fields(train, CONFIGS[config_id])
        return fit_scores(train, test, seed, CONFIGS[config_id], cache["drop"])(test)
    return run


def ridge(config_id: str):
    cache = {}

    def run(train, test, seed):                                       # deterministic: fit once
        if "s" not in cache:
            config = CONFIGS[config_id]
            target, _ = training_target(train, config)
            pre = FinalPreprocessor(config.extra, config.drop).fit(train)
            cache["s"] = Ridge(alpha=1.0).fit(pre.transform(train).to_numpy(), target).predict(pre.transform(test).to_numpy())
        return cache["s"]
    return run


def mlp(config_id: str):
    def run(train, test, seed):
        config = CONFIGS[config_id]
        target, _ = training_target(train, config)
        pre = FinalPreprocessor(config.extra, config.drop).fit(train)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            model = MLPRegressor(**MLP_PARAMS, random_state=seed).fit(pre.transform(train).to_numpy(), target * TARGET_SCALE)
        return model.predict(pre.transform(test).to_numpy()) / TARGET_SCALE
    return run


def xgboost_p_up(train, test, seed):
    pre = BaselinePreprocessor()
    x = pre.fit_transform(train.loc[:, list(F0_FEATURES)])
    y = (train["etl:adj_close"] > train["etl:adj_open"]).astype(int).to_numpy()
    booster = xgb.train({**XGB_PARAMS, "seed": seed}, xgb.DMatrix(x, label=y), num_boost_round=NUM_BOOST_ROUND)
    return booster.predict(xgb.DMatrix(pre.transform(test.loc[:, list(F0_FEATURES)])))


def e3_predictions(p_up: np.ndarray, taiex: np.ndarray) -> np.ndarray:
    threshold = np.where(np.isnan(taiex), E3_RULE["missing"], np.where(taiex < 0, E3_RULE["negative"], E3_RULE["nonnegative"]))
    return (p_up > threshold).astype(int)


def tsfm_scores(market: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    from members.jianxuan.stage4.s4_6_tsfm_scores import BATCH, CONTEXT, MODEL_ID
    import torch
    from chronos import BaseChronosPipeline
    windows = []
    for stock_id, date in test[KEYS].itertuples(index=False):
        s = market.loc[(market["stock_id"] == stock_id) & (market["date"] < date)].sort_values("date").tail(CONTEXT)
        windows.append((s["etl:adj_close"] / s["etl:adj_open"] - 1).to_numpy(dtype=float))
    x = np.vstack(windows)
    pipeline = BaseChronosPipeline.from_pretrained(MODEL_ID, device_map="cpu")
    out = []
    for i in range(0, len(x), BATCH):
        q, _ = pipeline.predict_quantiles(torch.tensor(x[i:i + BATCH] * 100, dtype=torch.float32),
                                          prediction_length=1, quantile_levels=[0.5])
        out.append(q[:, 0, 0].numpy() / 100)
    return np.concatenate(out)


def rank_mean(frame: pd.DataFrame, columns: list[str]) -> np.ndarray:
    return sum(frame.groupby("date")[c].rank(method="average") for c in columns).to_numpy() / len(columns)


def summarize(preds: pd.DataFrame) -> pd.DataFrame:
    """preds: KEYS + r + name/rule/seed/predicted_y. One row per (name, rule), seeds averaged."""
    preds = preds.assign(c=(2 * preds["predicted_y"] - 1) * preds["r"])
    daily = preds.groupby(["name", "rule", "seed", "date"], sort=False)["c"].mean().groupby(["name", "rule", "date"], sort=False).mean()
    ratio = preds.groupby(["name", "rule"], sort=False)["predicted_y"].mean()
    rows = []
    for (name, rule), d in daily.groupby(level=["name", "rule"], sort=False):
        d = d.droplevel(["name", "rule"])
        month = d.groupby(d.index.month).mean()
        rows.append({"模型/實驗": name, "規則": rule, "9月": month.get(9, np.nan), "10月": month.get(10, np.nan),
                     "11月": month.get(11, np.nan), "總分": d.sum(), "平均": d.mean(), "標準誤": d.std(ddof=1) / np.sqrt(len(d)),
                     "天數": len(d), "填1比例": ratio[(name, rule)]})
    return pd.DataFrame(rows)


def main(data_dir: Path, update_dir: Path, output: Path, with_tsfm: bool) -> None:
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    market, global_data, target_ids = load_inputs(data_dir, update_dir)
    features = add_alpha_features(build_f0_dataset(market, global_data), market)
    for build in (institutional_5d, risk_profile, dealer_flows):
        features = features.merge(build(market), on=KEYS, how="left", validate="one_to_one")
    features = features.merge(futures_kospi(market, global_data), on=KEYS, how="left", validate="one_to_one")
    features = features.sort_values(["date", "stock_id"]).reset_index(drop=True)
    t1 = features_with_lag(market, global_data, 1)

    train, test = split(market, features, target_ids)
    train_t1, test_t1 = split(market, t1, target_ids)
    print(f"train {len(train)} rows to {train['date'].max().date()}; test {len(test)} rows, "
          f"{test['date'].nunique()} sessions {test['date'].min().date()} .. {test['date'].max().date()}", flush=True)
    r = intraday_returns(test)

    # name -> (fn(train, test, seed) -> scores, threshold for the natural rule or None, use t-1 features)
    variants = {
        "RF 迴歸 (F0)": (forest("regressor__top_half"), 0.0, False),
        "RF α": (forest("alpha__top_half"), 0.0, False),
        "Ridge (F0)": (ridge("regressor__top_half"), 0.0, False),
        "MLP (F0)": (mlp("regressor__top_half"), 0.0, False),
        "Ridge α": (ridge("alpha__top_half"), 0.0, False),
        "MLP α": (mlp("alpha__top_half"), 0.0, False),
        "XGBoost E1 (振慈)": (xgboost_p_up, 0.5, False),
        "1-1 目標除以波動 [迴歸]": (lambda tr, te, s: vol_target(tr, te, s)["x_atr"], 0.0, False),
        "2-2 砍重複特徵 [迴歸]": (collinear("regressor__top_half"), 0.0, False),
        "2-2 砍重複特徵 [α]": (collinear("alpha__top_half"), 0.0, False),
    }
    for label, fields in (("3-1 法人 5 日累計", INST5), ("3-2 風險描述", RISK), ("3-3 自營商", DEALER), ("3-4 期貨部位+韓股", FUTK)):
        variants[f"{label} [迴歸]"] = (forest("regressor__top_half", fields), 0.0, False)
        variants[f"{label} [α]"] = (forest("alpha__top_half", fields), 0.0, False)
    variants["5-D 法人 t-1 (不符協議) [迴歸]"] = (forest("regressor__top_half"), 0.0, True)
    variants["5-D 法人 t-1 (不符協議) [α]"] = (forest("alpha__top_half"), 0.0, True)

    keys = test[KEYS].assign(r=r)
    scores, preds = [], []

    def add(name: str, rule: str, seed: int, predicted: np.ndarray) -> None:
        preds.append(keys.assign(name=name, rule=rule, seed=seed, predicted_y=np.asarray(predicted, dtype=int)))

    for name, (fn, threshold, lag1) in variants.items():
        for seed in E1_SEEDS:
            start = time.perf_counter()
            s = np.asarray(fn(train_t1, test_t1, seed) if lag1 else fn(train, test, seed), dtype=float)
            if not np.isfinite(s).all():
                raise ValueError(f"Non-finite scores: {name} seed {seed}")
            scores.append(test[KEYS].assign(name=name, seed=seed, score=s))
            add(name, "自然", seed, s > threshold)
            add(name, "切一半", seed, top_half_by_day(test["date"], s))
            print(f"{name:32s} seed {seed:3d}: natural {np.mean((2 * (s > threshold) - 1) * r):+.6f}  "
                  f"top_half {np.mean((2 * top_half_by_day(test['date'], s) - 1) * r):+.6f}  ({time.perf_counter() - start:.0f}s)", flush=True)
            if name == "XGBoost E1 (振慈)":
                add("XGBoost E3 大盤規則 (振慈)", "自然", seed, e3_predictions(s, test["taiex_return"].to_numpy(float)))

    wide = pd.concat(scores, ignore_index=True).pivot_table(index=KEYS + ["seed"], columns="name", values="score").reset_index()
    wide = wide.sort_values(["seed", "date", "stock_id"]).reset_index(drop=True)
    for name, cols in (("4-1 混合 RF α + RF 迴歸", ["RF α", "RF 迴歸 (F0)"]), ("4-4 混合 RF α + MLP α", ["RF α", "MLP α"])):
        for seed, part in wide.groupby("seed", sort=False):
            blended = part[KEYS].assign(b=rank_mean(part, cols))
            m = keys.merge(blended, on=KEYS, how="left")
            add(name, "切一半", seed, top_half_by_day(m["date"], m["b"]))
    if with_tsfm:
        t = tsfm_scores(market, test)
        for seed in E1_SEEDS:
            add("TSFM Chronos-Bolt 零樣本", "自然", seed, t > 0)
            add("TSFM Chronos-Bolt 零樣本", "切一半", seed, top_half_by_day(test["date"], t))
    for seed in E1_SEEDS:
        add("全填 0", "固定", seed, np.zeros(len(test)))
        add("全填 1", "固定", seed, np.ones(len(test)))

    preds = pd.concat(preds, ignore_index=True)
    table = summarize(preds).sort_values("平均", ascending=False).reset_index(drop=True)
    output.mkdir(parents=True)
    pd.concat(scores, ignore_index=True).to_csv(output / "scores.csv.gz", index=False)
    preds.drop(columns="r").to_csv(output / "predictions.csv.gz", index=False)
    table.to_csv(output / "live_period_table.csv", index=False)
    (output / "summary.json").write_text(json.dumps({
        "train_end": str(TRAIN_END.date()), "test_start": str(test["date"].min().date()), "test_end": str(test["date"].max().date()),
        "sessions": int(test["date"].nunique()), "update_dir": str(update_dir), "rf_params": RF_PARAMS, "mlp_params": MLP_PARAMS,
        "xgb_params": XGB_PARAMS, "e3_rule": E3_RULE, "with_tsfm": with_tsfm}, indent=2, default=str) + "\n")
    shown = table.copy()
    for c in ("9月", "10月", "11月", "總分", "平均", "標準誤"):
        shown[c] = shown[c].map(lambda v: f"{v:+.6f}")
    shown["填1比例"] = shown["填1比例"].map(lambda v: f"{v:.3f}")
    print("\n" + shown.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--update-dir", type=Path, default=PROJECT_ROOT / "data_11_13")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results/jianxuan_stage7_v1")
    parser.add_argument("--with-tsfm", action="store_true", help="needs: uv run --with chronos-forecasting")
    args = parser.parse_args()
    main(args.data_dir, args.update_dir, args.output, args.with_tsfm)
