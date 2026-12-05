"""Random Forest E3: ensembles, new candlestick/VSA and choppiness features, target clipping,
tempered return weights, and a two-stage market-beta + stock-alpha model.

Run from the repository root:
    uv run python -m members.jianxuan.e3.train_e3                      # all families, ~40-60 min
    uv run python -m members.jianxuan.e3.train_e3 --families ensemble beta_alpha --output-dir results/x

Same three expanding folds, five seeds, 100-stock training, 50-stock evaluation keys and shared
official scorer as E1/E2. Every fitted statistic (scalers, medians, clip bounds, thresholds,
ensemble scales, daily market means) comes from the fold's training rows only. The Jan-May
2026 holdout and Phase 1 feedback are never read. Output directories are never overwritten.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import Ridge

from members.jianxuan.e2.features_e2 import E2Preprocessor, build_e2_features
from members.jianxuan.e2.train_e2 import E1_PARAMS, join_rows
from members.jianxuan.e3.features_e3 import (
    CHOPPY_FEATURES, GLOBAL_F0, RELATIVE_FEATURES, VSA_KLINE_FEATURES,
    DailyScaler, daily_market_features, daily_mean_return, stock_features_e3,
)
from shared.data_loader import KEYS, load_market, load_metadata
from shared.evaluation import METRIC_FIELDS, e1_seed_summary, evaluate_predictions
from shared.features import load_f0_dataset
from shared.splits import E1_SEEDS, FOLDS, split_market

MEMBER, MODEL = "龔建瑄", "RandomForest"
OPEN, CLOSE = "etl:adj_open", "etl:adj_close"
REFERENCE = "regressor__r_gt_0"          # E2 champion, rerun here as the paired reference
E1_CV, E2_REGRESSOR_CV = 0.00032870, 0.000583
BLEND_WEIGHTS = (0.0, 0.3, 0.5, 0.7, 1.0)
ALPHA_CLIP = 0.04
BETA_RF_PARAMS = {"n_estimators": 300, "min_samples_leaf": 20, "n_jobs": -1}
FAMILIES = ("ensemble", "regressor_vsa_kline", "regressor_choppy", "regressor_winsorized",
            "clf_soft_weight", "beta_alpha")


def intraday_returns(frame: pd.DataFrame) -> np.ndarray:
    return ((frame[CLOSE] - frame[OPEN]) / frame[OPEN]).to_numpy()


def fit_regressor(x_train, target, x_valid, seed, oob=False):
    model = RandomForestRegressor(**E1_PARAMS, random_state=seed, oob_score=oob)
    model.fit(x_train, target)
    return model, model.predict(x_valid)


def fit_classifier(x_train, y, weight, x_valid, seed, oob=False):
    model = RandomForestClassifier(**E1_PARAMS, random_state=seed, oob_score=oob)
    model.fit(x_train, y, sample_weight=weight)
    up = list(model.classes_).index(1)
    return model, up, model.predict_proba(x_valid)[:, up]


def clip_quantiles(r: np.ndarray, q: float) -> np.ndarray:
    low, high = np.quantile(r, [q, 1 - q])          # training-fold quantiles only
    return np.clip(r, low, high)


def daily_rank_blend(dates: pd.Series, *scores: np.ndarray) -> np.ndarray:
    """Mean within-day percentile rank. Uses only same-day predictions, but forces ~50% up per day."""
    frame = pd.DataFrame({"date": dates.to_numpy(), **{f"s{i}": s for i, s in enumerate(scores)}})
    ranks = frame.groupby("date")[[f"s{i}" for i in range(len(scores))]].rank(pct=True)
    return ranks.mean(axis=1).to_numpy()


# ---------------------------------------------------------------- families
# Each returns ({config_id: binary predictions}, {raw_name: continuous score}, info).

def family_ensemble(ctx, seed):
    x_tr, x_va = ctx.matrix(())
    r = ctx.returns
    reg, r_hat = fit_regressor(x_tr, clip_quantiles(r, 0.01), x_va, seed, oob=True)
    w = np.abs(r) / np.abs(r).mean()
    clf, up, p_hat = fit_classifier(x_tr, ctx.train["y"].to_numpy(), w, x_va, seed, oob=True)
    sd_r = float(np.nanstd(reg.oob_prediction_))                  # out-of-bag predictions on training rows
    sd_p = float(np.nanstd(clf.oob_decision_function_[:, up]))
    z = r_hat / sd_r + (p_hat - 0.5) / sd_p
    rank = daily_rank_blend(ctx.valid["date"], r_hat, p_hat)
    return ({REFERENCE: r_hat > 0, "abs_return_weight__t050": p_hat > 0.5,
             "ensemble_z_blend": z > 0, "ensemble_daily_rank_diag": rank > 0.5},
            {"r_hat": r_hat, "p_abs": p_hat}, {"oob_sd_r": sd_r, "oob_sd_p": sd_p})


def _feature_regressor(name, extra):
    def family(ctx, seed):
        x_tr, x_va = ctx.matrix(extra)
        _, r_hat = fit_regressor(x_tr, clip_quantiles(ctx.returns, 0.01), x_va, seed)
        return {f"{name}__r_gt_0": r_hat > 0}, {"r_hat": r_hat}, {"n_columns": x_tr.shape[1]}
    return family


def family_winsorized(ctx, seed):
    x_tr, x_va = ctx.matrix(())
    r = ctx.returns
    _, a = fit_regressor(x_tr, clip_quantiles(r, 0.05), x_va, seed)
    _, b = fit_regressor(x_tr, np.clip(r, -ALPHA_CLIP, ALPHA_CLIP), x_va, seed)
    low, high = np.quantile(r, [0.05, 0.95])
    return ({"regressor_clip_p05_p95__r_gt_0": a > 0, "regressor_clip_004__r_gt_0": b > 0},
            {"r_hat_p05": a, "r_hat_004": b}, {"clip_p05": float(low), "clip_p95": float(high)})


def soft_weights(train: pd.DataFrame, r: np.ndarray) -> dict[str, np.ndarray]:
    day_vol = pd.Series(np.abs(r)).groupby(train["date"].to_numpy()).transform("mean").to_numpy()
    raw = {
        "clf_sqrt_weight": np.sqrt(np.abs(r)),
        "clf_clipped_weight": np.clip(np.abs(r), 0.001, 0.035),
        "clf_sqrt_dayvol_weight": np.sqrt(np.abs(r)) * day_vol,     # training days only
    }
    return {k: v / v.mean() for k, v in raw.items()}


def family_soft_weight(ctx, seed):
    x_tr, x_va = ctx.matrix(())
    y = ctx.train["y"].to_numpy()
    decisions, raw, info = {}, {}, {}
    for name, w in soft_weights(ctx.train, ctx.returns).items():
        _, _, p = fit_classifier(x_tr, y, w, x_va, seed)
        wbase = float(np.sum(w * y) / np.sum(w))      # weighted training share of y=1
        decisions[f"{name}__t050"] = p > 0.5
        decisions[f"{name}__t_wbase"] = p > wbase
        raw[name], info[f"{name}_wbase"] = p, wbase
    return decisions, raw, info


def beta_alpha_scores(train, valid, x_alpha_train, x_alpha_valid, daily, seed):
    """Two-stage model. `valid` is only used for its dates; its prices/labels are never read.

    Returns per-validation-row alpha_hat, beta_hat_ridge and beta_hat_rf.
    """
    rbar = daily_mean_return(train)                                   # training dates only
    r = intraday_returns(train)
    alpha_target = np.clip(r - train["date"].map(rbar).to_numpy(), -ALPHA_CLIP, ALPHA_CLIP)
    _, alpha_hat = fit_regressor(x_alpha_train, alpha_target, x_alpha_valid, seed)

    d = daily.set_index("date")
    d_train = d.loc[rbar.index].reset_index()
    valid_dates = pd.Index(sorted(valid["date"].unique()))
    d_valid = d.loc[valid_dates].reset_index()
    scaler = DailyScaler().fit(d_train)
    x_dtr, x_dva = scaler.transform(d_train), scaler.transform(d_valid)
    target = rbar.to_numpy()
    ridge = Ridge(alpha=10.0).fit(x_dtr, target)
    forest = RandomForestRegressor(**BETA_RF_PARAMS, random_state=seed).fit(x_dtr, target)
    out = {"alpha_hat": alpha_hat}
    for name, model in (("beta_hat_ridge", ridge), ("beta_hat_rf", forest)):
        out[name] = valid["date"].map(pd.Series(model.predict(x_dva), index=valid_dates)).to_numpy()
    return out


def family_beta_alpha(ctx, seed):
    extra = VSA_KLINE_FEATURES + RELATIVE_FEATURES
    drop = GLOBAL_F0 + ("day_of_week",)
    x_tr, x_va = ctx.matrix(extra, drop=drop)
    s = beta_alpha_scores(ctx.train, ctx.valid, x_tr, x_va, ctx.daily, seed)
    decisions = {"alpha_only__w0.0": s["alpha_hat"] > 0}
    for kind in ("ridge", "rf"):
        for w in BLEND_WEIGHTS[1:]:
            decisions[f"beta_{kind}_alpha__w{w:.1f}"] = w * s[f"beta_hat_{kind}"] + (1 - w) * s["alpha_hat"] > 0
    return decisions, s, {"n_columns": x_tr.shape[1]}


FAMILY_FUNCS = {
    "ensemble": family_ensemble,
    "regressor_vsa_kline": _feature_regressor("regressor_vsa_kline", VSA_KLINE_FEATURES),
    "regressor_choppy": _feature_regressor("regressor_choppy", CHOPPY_FEATURES),
    "regressor_winsorized": family_winsorized,
    "clf_soft_weight": family_soft_weight,
    "beta_alpha": family_beta_alpha,
}


class FoldContext:
    def __init__(self, train, valid, daily):
        self.train, self.valid, self.daily = train, valid, daily
        self.returns = intraday_returns(train)
        self._cache = {}

    def matrix(self, extra, drop=()):
        key = (tuple(extra), tuple(drop))
        if key not in self._cache:
            prep = E2Preprocessor(tuple(extra), "onehot")
            x_tr, x_va = prep.fit_transform(self.train), prep.transform(self.valid)
            keep = [c for c in x_tr.columns if c not in drop and not any(c.startswith(f"{d}=") for d in drop)]
            if not x_tr.columns.equals(x_va.columns):
                raise ValueError("Training and validation columns differ")
            self._cache[key] = (x_tr[keep].to_numpy(), x_va[keep].to_numpy())
        return self._cache[key]


def build_features(data_dir: Path, f0_path: Path, market: pd.DataFrame):
    f0 = load_f0_dataset(f0_path)
    features = build_e2_features(f0, data_dir / "global/global_data.csv")
    features = features.merge(stock_features_e3(market, f0), on=KEYS, how="left", validate="one_to_one")
    daily = daily_market_features(features, pd.read_csv(data_dir / "global/global_data.csv", parse_dates=["date"]))
    return features, daily


def run(data_dir: Path, f0_path: Path, output_dir: Path, families: list[str]) -> None:
    if output_dir.exists():
        raise FileExistsError(f"Choose a new output directory: {output_dir}")
    unknown = set(families) - set(FAMILIES)
    if unknown:
        raise ValueError(f"Unknown families: {unknown}")
    target_ids, _ = load_metadata(data_dir)
    market = load_market(data_dir)
    features, daily = build_features(data_dir, f0_path, market)
    output_dir.mkdir(parents=True)

    metric_rows, extra_rows, raw_frames = [], [], {f: [] for f in families}
    scores: dict[str, dict[int, dict[str, float]]] = {}
    for fold in FOLDS:
        train_rows, valid_rows = split_market(market, target_ids, fold)
        ctx = FoldContext(join_rows(train_rows, features, include_label=True),
                          join_rows(valid_rows, features, include_label=False), daily)
        for family in families:
            for seed in E1_SEEDS:
                start = time.perf_counter()
                decisions, raw, info = FAMILY_FUNCS[family](ctx, seed)
                seconds = time.perf_counter() - start
                frame = ctx.valid[KEYS].copy()
                frame["fold"], frame["seed"] = fold.name, seed
                for name, values in raw.items():
                    if len(values) != len(frame) or not np.isfinite(values).all():
                        raise ValueError(f"Bad output {name} for {family} {fold.name} {seed}")
                    frame[name] = values
                raw_frames[family].append(frame)
                for config_id, predicted in decisions.items():
                    p = ctx.valid[KEYS].copy()
                    p["predicted_y"] = np.asarray(predicted, dtype=int)
                    result = evaluate_predictions(valid_rows, p)
                    scores.setdefault(config_id, {}).setdefault(seed, {})[fold.name] = result["official_score"]
                    metric_rows.append({"member": MEMBER, "model": MODEL, "experiment": "E3", "config_id": config_id,
                                        "fold": fold.name, "seed": seed, **result,
                                        "train_seconds": seconds, "predict_seconds": float("nan")})
                    extra_rows.append({"config_id": config_id, "family": family, "fold": fold.name, "seed": seed,
                                       "pred_pos_rate": float(p["predicted_y"].mean()), **info})
                print(f"{fold.name} {family:22s} seed {seed:3d} ({seconds:4.0f}s): "
                      + ", ".join(f"{c}={scores[c][seed][fold.name]:+.6f}" for c in decisions), flush=True)
    for family, frames in raw_frames.items():
        pd.concat(frames).to_csv(output_dir / f"scores_{family}.csv.gz", index=False)

    metrics = pd.DataFrame(metric_rows, columns=METRIC_FIELDS)
    extra = pd.DataFrame(extra_rows)
    metrics.merge(extra, on=["config_id", "fold", "seed"]).to_csv(output_dir / "fold_metrics.csv", index=False)

    ref = scores.get(REFERENCE)
    table = []
    for config_id, by_seed in scores.items():
        s = e1_seed_summary(by_seed)
        rows = extra[extra.config_id == config_id]
        row = {"config_id": config_id, "family": rows["family"].iloc[0],
               "mean_cv": s["mean_cv_official_score"], "std_cv": s["std_cv_official_score"],
               **{f"score_{f.name}": float(np.mean([by_seed[sd][f.name] for sd in E1_SEEDS])) for f in FOLDS},
               "pred_pos_rate": float(rows["pred_pos_rate"].mean()),
               "mean_accuracy": float(metrics.loc[metrics.config_id == config_id, "accuracy"].mean()),
               "delta_vs_e1": s["mean_cv_official_score"] - E1_CV}
        if ref is not None:
            row["delta_vs_regressor"] = s["mean_cv_official_score"] - e1_seed_summary(ref)["mean_cv_official_score"]
            row["wins_vs_regressor_of_15"] = int(sum(by_seed[sd][f.name] > ref[sd][f.name]
                                                     for sd in E1_SEEDS for f in FOLDS))
        table.append(row)
    table = pd.DataFrame(table).sort_values("mean_cv", ascending=False)
    table.to_csv(output_dir / "comparison.csv", index=False)

    summary = {
        "member": MEMBER, "model": MODEL, "experiment": "E3", "version": output_dir.name,
        "families": families, "base_params": E1_PARAMS, "beta_rf_params": BETA_RF_PARAMS,
        "alpha_clip": ALPHA_CLIP, "blend_weights": BLEND_WEIGHTS,
        "features": {"vsa_kline": VSA_KLINE_FEATURES, "choppy": CHOPPY_FEATURES, "relative": RELATIVE_FEATURES},
        "reference": {"e1_cv": E1_CV, "e2_regressor_cv": E2_REGRESSOR_CV, "paired_reference_config": REFERENCE},
        "comparison": table.to_dict(orient="records"),
        "selection_note": "Exploratory comparison on reused CV years; differences below ~0.0001 are not treated as real.",
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scikit-learn": sklearn.__version__},
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2, default=str)
        file.write("\n")
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(table.to_string(index=False, float_format=lambda v: f"{v:+.6f}"))
    print(f"Results written to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--f0-path", type=Path, default=PROJECT_ROOT / "data/processed/f0.csv")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results/jianxuan_rf_e3_v1")
    parser.add_argument("--families", nargs="+", default=list(FAMILIES))
    args = parser.parse_args()
    run(args.data_dir, args.f0_path, args.output_dir, args.families)
